"""Tk viewer for Genesis recordings. All interaction is read-only."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .map import Viewport, render
from .recording import Frame, Recording

LAYERS = {
    "Ресурс": "resource",
    "Высота": "elevation",
    "Температура": "temperature",
    "Влажность": "humidity",
    "Свет": "light",
}
BG = "#101922"
PANEL = "#172532"
TEXT = "#e7f1f1"
SUBTLE = "#a9bec4"
ACCENT = "#8ee2bb"


class Viewer:
    def __init__(self, root: tk.Tk, recording: Recording):
        self.root = root
        self.recording = recording
        self.frame: Frame | None = None
        self.index = -1
        self.identity: int | None = None
        self.cell: tuple[int, int] | None = None
        self.cell_agents: list[int] = []
        self.view: Viewport | None = None
        self.image: tk.PhotoImage | None = None
        self.play_job: str | None = None
        self.render_job: str | None = None
        self.scrub_job: str | None = None
        self.layer = tk.StringVar(value="Ресурс")
        self.search = tk.StringVar()
        self.position = tk.StringVar()
        self.legend = tk.StringVar()
        self.title = tk.StringVar()
        self.details = tk.StringVar()
        self.parents = tk.StringVar()
        self.lineage_ids: list[int] = []

        root.title("Genesis — просмотр эксперимента")
        root.geometry("1160x790")
        root.minsize(910, 640)
        root.configure(background=BG)
        self._layout()
        self.open_recording(recording)

    def _layout(self) -> None:
        root = self.root
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", background="#284254", foreground=TEXT, padding=(9, 5))
        style.map(
            "TButton",
            background=[("active", "#35576b")],
            foreground=[("disabled", "#81959d")],
        )
        style.configure("TEntry", fieldbackground="#e1ecec", foreground="#172532")
        style.configure("TCombobox", fieldbackground="#e1ecec", foreground="#172532")
        style.map("TCombobox", fieldbackground=[("readonly", "#e1ecec")])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT)
        style.configure("Treeview.Heading", background="#284254", foreground=TEXT)

        header = tk.Frame(root, bg=BG, padx=18, pady=11)
        header.pack(fill="x")
        tk.Label(header, text="Genesis", font=("Segoe UI", 21, "bold"), bg=BG, fg=ACCENT).pack(
            side="left"
        )
        tk.Label(header, textvariable=self.title, bg=BG, fg=TEXT, anchor="w").pack(
            side="left", fill="x", expand=True, padx=16
        )
        ttk.Button(header, text="Открыть эксперимент…", command=self.choose_directory).pack(
            side="right"
        )

        main = tk.Frame(root, bg=BG, padx=18)
        main.pack(fill="both", expand=True)
        left = tk.Frame(main, bg=PANEL)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))
        right = tk.Frame(main, bg=PANEL, width=318, padx=12, pady=9)
        self.agent_panel = right
        self.chemistry_panel = tk.Frame(main, bg=PANEL, width=318, padx=12, pady=9)
        self.chemistry_panel.pack_propagate(False)
        self._label(self.chemistry_panel, "Цифровой реактор")
        self.chemistry_details = tk.StringVar()
        tk.Label(
            self.chemistry_panel,
            textvariable=self.chemistry_details,
            bg=PANEL,
            fg=TEXT,
            justify="left",
            anchor="nw",
            wraplength=286,
            pady=6,
        ).pack(fill="both", expand=True)
        right.pack_propagate(False)

        layers = tk.Frame(left, bg=PANEL, padx=10, pady=8)
        layers.pack(fill="x")
        tk.Label(layers, text="Слой карты", bg=PANEL, fg=TEXT).pack(side="left", padx=(0, 8))
        self.layer_picker = ttk.Combobox(
            layers, textvariable=self.layer, values=tuple(LAYERS), state="readonly"
        )
        self.layer_picker.pack(side="left")
        self.layer_picker.bind("<<ComboboxSelected>>", self.change_layer)
        tk.Label(layers, textvariable=self.legend, bg=PANEL, fg=SUBTLE).pack(side="right")
        self.canvas = tk.Canvas(left, bg="#0b141e", highlightthickness=0, takefocus=True)
        self.canvas.pack(expand=True, fill="both")
        self.canvas.bind("<Configure>", self.schedule_render)
        self.canvas.bind("<Button-1>", self.pick_cell)
        self.canvas.bind("<Left>", lambda _: self.show(self.index - 1))
        self.canvas.bind("<Right>", lambda _: self.show(self.index + 1))
        self.canvas.bind("<space>", lambda _: self.toggle_play())

        toolbar = tk.Frame(left, bg=PANEL, padx=10, pady=8)
        toolbar.pack(fill="x")
        self.previous = ttk.Button(
            toolbar, text="←", width=4, command=lambda: self.show(self.index - 1)
        )
        self.previous.pack(side="left")
        self.play = ttk.Button(toolbar, text="▶", width=4, command=self.toggle_play)
        self.play.pack(side="left", padx=4)
        self.next = ttk.Button(
            toolbar, text="→", width=4, command=lambda: self.show(self.index + 1)
        )
        self.next.pack(side="left")
        self.slider = ttk.Scale(toolbar, from_=0, to=1, command=self.scrub)
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        tk.Label(left, textvariable=self.position, bg=PANEL, fg=SUBTLE, pady=4).pack(fill="x")

        self._label(right, "Инспектор агента")
        searchbar = tk.Frame(right, bg=PANEL)
        searchbar.pack(fill="x", pady=(5, 6))
        self.entry = ttk.Entry(searchbar, textvariable=self.search, width=14)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda _: self.find_agent())
        ttk.Button(searchbar, text="Найти по ID", command=self.find_agent).pack(
            side="right", padx=(6, 0)
        )
        self.cell_picker = ttk.Combobox(right, state="disabled", width=24)
        self.cell_picker.pack(fill="x")
        self.cell_picker.bind("<<ComboboxSelected>>", self.select_in_cell)
        tk.Label(
            right,
            textvariable=self.details,
            bg=PANEL,
            fg=TEXT,
            justify="left",
            anchor="nw",
            wraplength=286,
            pady=6,
        ).pack(fill="x")
        self._label(right, "Гены в снимке")
        self.genes = ttk.Treeview(right, columns=("gene", "value"), show="headings", height=8)
        self.genes.heading("gene", text="Ген")
        self.genes.heading("value", text="Значение")
        self.genes.column("gene", width=170)
        self.genes.column("value", width=65, anchor="e")
        self.genes.pack(fill="x", pady=(3, 5))
        self._label(right, "Родословная")
        tk.Label(
            right,
            textvariable=self.parents,
            bg=PANEL,
            fg=SUBTLE,
            anchor="w",
            wraplength=280,
        ).pack(fill="x", pady=(2, 4))
        relatives = tk.Frame(right, bg=PANEL)
        relatives.pack(fill="both", expand=True)
        self.lineage = tk.Listbox(
            relatives,
            bg=PANEL,
            fg=TEXT,
            selectbackground="#35576b",
            height=4,
            highlightthickness=1,
            highlightbackground="#35576b",
            exportselection=False,
        )
        scroll = ttk.Scrollbar(relatives, orient="vertical", command=self.lineage.yview)
        self.lineage.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.lineage.pack(side="left", fill="both", expand=True)
        self.lineage.bind("<Double-Button-1>", self.open_relative)
        self.lineage.bind("<Return>", self.open_relative)
        ttk.Button(right, text="Открыть выбранного родственника", command=self.open_relative).pack(
            fill="x", pady=(4, 0)
        )
        tk.Label(
            root,
            text="Genesis читает сохранённые снимки. Цвет слоя нормируется по текущему кадру.",
            bg=BG,
            fg=SUBTLE,
            pady=6,
        ).pack(fill="x")

    @staticmethod
    def _label(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=PANEL,
            fg=ACCENT,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill="x")

    def choose_directory(self) -> None:
        directory = filedialog.askdirectory(
            parent=self.root,
            initialdir=self.recording.directory.parent,
            title="Выберите каталог с manifest.json",
        )
        if directory:
            try:
                self.open_recording(Recording(Path(directory)))
            except (OSError, ValueError) as exc:
                messagebox.showerror("Не удалось открыть эксперимент", str(exc), parent=self.root)

    def open_recording(self, recording: Recording) -> None:
        frame = recording.load_frame(0)
        self.stop()
        if self.scrub_job is not None:
            self.root.after_cancel(self.scrub_job)
            self.scrub_job = None
        self.recording = recording
        self.agent_panel.pack_forget()
        self.chemistry_panel.pack_forget()
        panel = self.chemistry_panel if recording.chemistry else self.agent_panel
        panel.pack(side="right", fill="y")
        self.layers = {name: name for name in frame.layers} if recording.chemistry else LAYERS
        self.layer_picker.configure(values=tuple(self.layers))
        self.layer.set(next(iter(self.layers)))
        self.identity = None
        self.search.set("")
        self.cell = None
        self.title.set(
            f"{recording.directory.name}   •   seed {recording.seed}   •   {recording.status}"
        )
        self.slider.configure(to=max(1, len(recording.snapshots) - 1))
        self._present(0, frame)

    def show(self, index: int) -> None:
        if index == self.index or not 0 <= index < len(self.recording.snapshots):
            return
        try:
            frame = self.recording.load_frame(index)
        except (OSError, ValueError) as exc:
            self.stop()
            self.slider.set(self.index)
            messagebox.showerror("Не удалось прочитать снимок", str(exc), parent=self.root)
            return
        self.cell = None
        self._present(index, frame)

    def _present(self, index: int, frame: Frame) -> None:
        self.index, self.frame = index, frame
        count = len(self.recording.snapshots)
        self.slider.state(["!disabled"] if count > 1 else ["disabled"])
        self.slider.set(index)
        self.previous.state(["!disabled"] if index > 0 else ["disabled"])
        self.next.state(["!disabled"] if index + 1 < count else ["disabled"])
        self.play.state(["!disabled"] if count > 1 else ["disabled"])
        self.position.set(
            f"Тик {frame.tick}   •   снимок {index + 1} из {count}"
            + ("" if self.recording.chemistry else f"   •   агентов {frame.ids.size}")
            + ("   •   сохранён только один снимок" if count == 1 else "")
        )
        self.inspect()
        self.schedule_render()

    def scrub(self, value: str) -> None:
        if self.scrub_job is not None:
            self.root.after_cancel(self.scrub_job)
            self.scrub_job = None
        index = round(float(value))
        if index != self.index:
            self.stop()
            self.scrub_job = self.root.after(70, self._finish_scrub, index)

    def _finish_scrub(self, index: int) -> None:
        self.scrub_job = None
        self.show(index)

    def toggle_play(self) -> None:
        if self.play_job is not None:
            self.stop()
            return
        if len(self.recording.snapshots) < 2:
            return
        if self.index == len(self.recording.snapshots) - 1:
            self.show(0)
            if self.index != 0:
                return
        self.play.configure(text="Ⅱ")
        self.play_job = self.root.after(550, self._play_next)

    def _play_next(self) -> None:
        target = self.index + 1
        self.show(target)
        if self.play_job is not None and self.index == target < len(self.recording.snapshots) - 1:
            self.play_job = self.root.after(550, self._play_next)
        else:
            self.stop()

    def stop(self) -> None:
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None
        self.play.configure(text="▶")

    def schedule_render(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        if self.render_job is not None:
            self.root.after_cancel(self.render_job)
        self.render_job = self.root.after_idle(self.draw)

    def change_layer(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        self.inspect()
        self.schedule_render()

    def draw(self) -> None:
        self.render_job = None
        if self.frame is None:
            return
        rows, columns = self.frame.land.shape
        self.view = Viewport.fit(
            self.canvas.winfo_width(), self.canvas.winfo_height(), columns, rows
        )
        ppm, low, high = render(self.frame, self.layers[self.layer.get()], self.view)
        self.image = tk.PhotoImage(master=self.root, data=ppm, format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(self.view.left, self.view.top, image=self.image, anchor="nw")
        self.legend.set(
            f"Мин. {low:.3g}    Макс. {high:.3g}"
            + ("" if self.recording.chemistry else "    ● Агенты")
        )
        if self.cell is not None:
            x, y = self.view.center(*self.cell)
            self.canvas.create_rectangle(x - 5, y - 5, x + 5, y + 5, outline=ACCENT, width=2)
        index = self.frame.agent_index(self.identity) if self.identity is not None else None
        if index is not None:
            x, y = self.view.center(int(self.frame.x[index]), int(self.frame.y[index]))
            self.canvas.create_oval(x - 7, y - 7, x + 7, y + 7, outline="#fff7d1", width=2)

    def pick_cell(self, event: tk.Event[tk.Canvas]) -> None:
        self.canvas.focus_set()
        if self.view is None or self.frame is None:
            return
        cell = self.view.cell(event.x, event.y)
        if cell is None:
            return
        self.cell = cell
        x, y = cell
        occupants = self.frame.ids[(self.frame.x == x) & (self.frame.y == y)].tolist()
        self.select(occupants[0] if occupants else None)

    def select_in_cell(self, _event: tk.Event[tk.Misc]) -> None:
        index = self.cell_picker.current()
        if 0 <= index < len(self.cell_agents):
            self.select(self.cell_agents[index])

    def find_agent(self) -> None:
        try:
            identity = int(self.search.get())
            if not 0 <= identity <= np.iinfo(np.int64).max:
                raise ValueError
        except ValueError:
            messagebox.showinfo("Поиск агента", "Введите неотрицательный ID.", parent=self.root)
            return
        self.cell = None
        self.select(identity)

    def open_relative(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        selection = self.lineage.curselection()  # type: ignore[no-untyped-call]
        if selection:
            self.cell = None
            self.select(self.lineage_ids[selection[0]])

    def select(self, identity: int | None) -> None:
        self.identity = identity
        self.search.set("" if identity is None else str(identity))
        self.inspect()
        self.schedule_render()

    def inspect(self) -> None:
        frame, identity = self.frame, self.identity
        if frame is None:
            return
        if self.recording.chemistry:
            title = "Суммы по решётке"
            if self.cell is not None:
                x, y = self.cell
                title = f"Клетка ({x}, {y})"
                values = [f"{name}: {field[y, x]:.5g}" for name, field in frame.layers.items()]
            else:
                values = [f"{name}: {field.sum():.5g}" for name, field in frame.layers.items()]
            self.chemistry_details.set("\n\n".join([title, "\n".join(values)]))
            return
        self.genes.delete(*self.genes.get_children())
        self.lineage.delete(0, "end")
        self.lineage_ids = []
        self.parents.set("")
        self.cell_agents = []
        if self.cell is not None:
            x, y = self.cell
            self.cell_agents = frame.ids[(frame.x == x) & (frame.y == y)].tolist()
        self.cell_picker.configure(values=[f"Агент #{item}" for item in self.cell_agents])
        self.cell_picker.configure(state="readonly" if self.cell_agents else "disabled")
        if identity in self.cell_agents:
            self.cell_picker.current(self.cell_agents.index(identity))
        else:
            self.cell_picker.set("")
        if identity is None:
            if self.cell is None:
                self.details.set("Выберите клетку на карте или введите ID агента.")
            else:
                x, y = self.cell
                layer = frame.layers[self.layers[self.layer.get()]]
                self.details.set(f"Клетка ({x}, {y})   •   {self.layer.get()} {layer[y, x]:.4g}")
            return
        index = frame.agent_index(identity)
        if index is None:
            self.details.set(f"Агент #{identity}\nВ этом снимке его нет.")
        else:
            self.details.set(
                f"Агент #{identity}   •   клетка ({frame.x[index]}, {frame.y[index]})\n"
                f"Энергия {frame.energy[index]:.4g}   •   возраст {frame.age[index]} тиков"
            )
            if frame.genome is not None:
                for name, value in zip(frame.gene_names, frame.genome[index], strict=True):
                    self.genes.insert("", "end", values=(name, f"{value:.4f}"))
        life = self.recording.lives.get(identity)
        born = life.born if life and life.born is not None and life.born <= frame.tick else None
        died = life.died if life and life.died is not None and life.died <= frame.tick else None
        self.parents.set(
            (
                f"Рождение: {born if born is not None else '—'}"
                f"   •   смерть: {died if died is not None else '—'}"
            )
            + ("\nДоступны события только этого сегмента." if self.recording.resumed else "")
            + ("\nВ записи нет журнала событий." if not self.recording.has_events else "")
        )
        ancestor = self.recording.parent_of(frame, identity)
        seen = {identity}
        depth = 1
        while ancestor is not None and ancestor not in seen and depth <= 50:
            self.lineage_ids.append(ancestor)
            self.lineage.insert("end", f"Предок −{depth}   #{ancestor}")
            seen.add(ancestor)
            ancestor = self.recording.parent_of(frame, ancestor)
            depth += 1
        for child in self.recording.children_at(frame, identity):
            self.lineage_ids.append(child)
            self.lineage.insert("end", f"Потомок   #{child}")


def launch(directory: Path) -> None:
    recording = Recording(directory)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"Viewer требует графическую сессию Tk: {exc}") from exc
    try:
        Viewer(root, recording)
        root.mainloop()
    except tk.TclError as exc:
        raise RuntimeError(f"Ошибка окна Viewer: {exc}") from exc
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass
