"""A shared timeline and legend for two saved reactor runs."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from genesis.chemistry.display import ENERGY_LAYER

from .comparison import Comparison
from .map import Viewport, colorbar, render
from .window import ACCENT, BG, PANEL, SUBTLE, TEXT


class CompareViewer:
    def __init__(self, root: tk.Tk | tk.Toplevel, comparison: Comparison):
        self.root = root
        self.comparison = comparison
        self.frames = comparison.first
        self.index = 0
        self.cell: tuple[int, int] | None = None
        self.views: dict[int, Viewport] = {}
        self.images: dict[int, tk.PhotoImage] = {}
        self.ramp: tk.PhotoImage | None = None
        self.scale_job: str | None = None
        self.draw_job: str | None = None
        self.play_job: str | None = None
        self.scrub_job: str | None = None
        self.ready = False
        self.scan = comparison.prepare_ranges()

        self.layer_keys = tuple(comparison.layers)
        labels = []
        for key, display in comparison.layers.items():
            code = key.removeprefix("Компонент ")
            labels.append(f"{code} · {display.label}" if display.label else key)
        self.position = tk.StringVar(master=root)
        self.scale = tk.StringVar(master=root, value="Подготовка общей шкалы…")
        self.description = tk.StringVar(master=root)
        self.canvases: list[tk.Canvas] = []
        self.values: list[tk.StringVar] = []

        root.title("Genesis — сравнение прогонов")
        root.geometry("1160x740")
        root.minsize(890, 560)
        root.configure(background=BG)
        root.bind("<Destroy>", self._destroy, add="+")

        header = tk.Frame(root, bg=BG, padx=16, pady=9)
        header.pack(fill="x")
        tk.Label(header, text="Слой карты", fg=TEXT, bg=BG).pack(side="left", padx=(0, 8))
        self.layer_picker = ttk.Combobox(header, values=labels, state="readonly", width=34)
        self.layer_picker.pack(side="left")
        self.layer_picker.current(
            1 if len(labels) > 1 and self.layer_keys[0] == ENERGY_LAYER else 0
        )
        self.layer_picker.bind("<<ComboboxSelected>>", self.schedule_draw)
        tk.Label(header, textvariable=self.position, fg=TEXT, bg=BG).pack(side="right")

        legend = tk.Frame(root, bg=BG, padx=16)
        legend.pack(fill="x")
        self.swatch = tk.Label(legend, bg=BG)
        self.swatch.pack(side="left", padx=(0, 8))
        tk.Label(legend, textvariable=self.scale, fg=SUBTLE, bg=BG).pack(side="left")
        tk.Label(
            root,
            textvariable=self.description,
            fg=SUBTLE,
            bg=BG,
            anchor="w",
            padx=16,
            wraplength=850,
            justify="left",
        ).pack(fill="x")
        if comparison.incompatible:
            skipped = ", ".join(comparison.incompatible)
            tk.Label(
                root,
                text=f"Разные единицы, скрыты: {skipped}",
                fg=SUBTLE,
                bg=BG,
                wraplength=850,
                justify="left",
            ).pack()

        maps = tk.Frame(root, bg=BG, padx=16, pady=8)
        maps.pack(fill="both", expand=True)
        maps.grid_rowconfigure(0, weight=1)
        for side, (run, title) in enumerate(
            zip(comparison.recordings, ("Основной прогон", "Контроль"), strict=True)
        ):
            maps.grid_columnconfigure(side, weight=1, uniform="map")
            panel = tk.Frame(maps, bg=PANEL)
            panel.grid(row=0, column=side, sticky="nsew", padx=(0, 5) if side == 0 else (5, 0))
            tk.Label(panel, text=title, bg=PANEL, fg=ACCENT, font=("Segoe UI", 13, "bold")).pack()
            name = run.directory
            tk.Label(
                panel,
                text=f"{name.parent.name}/{name.name}  ·  seed {run.seed}  ·  {run.status}",
                bg=PANEL,
                fg=SUBTLE,
                wraplength=390,
            ).pack(fill="x")
            canvas = tk.Canvas(panel, bg="#0b141e", highlightthickness=0, takefocus=True)
            canvas.pack(fill="both", expand=True, padx=6, pady=6)
            canvas.bind("<Configure>", self.schedule_draw)
            canvas.bind("<Button-1>", self.pick_cell)
            canvas.bind("<Left>", lambda _: self.seek(-1))
            canvas.bind("<Right>", lambda _: self.seek(1))
            canvas.bind("<space>", lambda _: self.toggle_play())
            self.canvases.append(canvas)
            value = tk.StringVar(master=root)
            tk.Label(panel, textvariable=value, bg=PANEL, fg=TEXT, pady=4).pack(fill="x")
            self.values.append(value)

        toolbar = tk.Frame(root, bg=BG, padx=16, pady=6)
        toolbar.pack(fill="x")
        self.previous = ttk.Button(toolbar, text="←", width=4, command=lambda: self.seek(-1))
        self.previous.pack(side="left")
        self.play = ttk.Button(toolbar, text="▶", width=4, command=self.toggle_play)
        self.play.pack(side="left", padx=4)
        self.next = ttk.Button(toolbar, text="→", width=4, command=lambda: self.seek(1))
        self.next.pack(side="left")
        self.slider = ttk.Scale(
            toolbar, from_=0, to=max(1, len(comparison.ticks) - 1), command=self.scrub
        )
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        count = len(comparison.ticks)
        if any(len(run.snapshots) != count for run in comparison.recordings):
            tk.Label(toolbar, text="Только общие тики", bg=BG, fg=SUBTLE).pack(side="right")
        self._position()
        self.scale_job = root.after_idle(self._prepare_scale)

    def _prepare_scale(self) -> None:
        self.scale_job = None
        try:
            side, count, total = next(self.scan)
        except StopIteration:
            self.ready = True
            self._position()
            self.schedule_draw()
        except (OSError, ValueError) as exc:
            self.scale.set("Общая шкала недоступна")
            messagebox.showerror("Не удалось вычислить шкалу", str(exc), parent=self.root)
        else:
            name = ("основной прогон", "контроль")[side]
            self.scale.set(f"Вычисление шкалы · {name} · {count} / {total}")
            self.scale_job = self.root.after(1, self._prepare_scale)

    def _position(self) -> None:
        count = len(self.comparison.ticks)
        self.position.set(
            f"Тик {self.comparison.ticks[self.index]}  ·  пара {self.index + 1} из {count}"
        )
        self.previous.state(["!disabled"] if self.ready and self.index else ["disabled"])
        self.next.state(["!disabled"] if self.ready and self.index + 1 < count else ["disabled"])
        for control in (self.play, self.slider):
            control.state(["!disabled"] if self.ready and count > 1 else ["disabled"])

    def show(self, index: int) -> None:
        if not self.ready or index == self.index or not 0 <= index < len(self.comparison.ticks):
            return
        try:
            pair = self.comparison.load(index)
        except (OSError, ValueError) as exc:
            self.stop()
            self.slider.set(self.index)
            messagebox.showerror("Не удалось открыть пару снимков", str(exc), parent=self.root)
            return
        self.index, self.frames = index, pair
        self.slider.set(index)
        self._position()
        self.schedule_draw()

    def scrub(self, value: str) -> None:
        self._cancel_scrub()
        index = round(float(value))
        if index != self.index:
            self.stop()
            self.scrub_job = self.root.after(65, self._finish_scrub, index)

    def _cancel_scrub(self) -> None:
        if self.scrub_job is not None:
            self.root.after_cancel(self.scrub_job)
            self.scrub_job = None

    def _finish_scrub(self, index: int) -> None:
        self.scrub_job = None
        self.show(index)

    def seek(self, offset: int) -> None:
        self.stop()
        self._cancel_scrub()
        self.show(self.index + offset)

    def toggle_play(self) -> None:
        self._cancel_scrub()
        if self.play_job is not None:
            self.stop()
        elif self.ready and len(self.comparison.ticks) > 1:
            if self.index == len(self.comparison.ticks) - 1:
                self.show(0)
                if self.index != 0:
                    return
            self.play.configure(text="Ⅱ")
            self.play_job = self.root.after(550, self._advance)

    def _advance(self) -> None:
        target = self.index + 1
        self.show(target)
        if self.play_job is not None and self.index == target < len(self.comparison.ticks) - 1:
            self.play_job = self.root.after(550, self._advance)
        else:
            self.stop()

    def stop(self) -> None:
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None
        self.play.configure(text="▶")

    def schedule_draw(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        if self.draw_job is None and self.ready:
            self.draw_job = self.root.after_idle(self.draw)

    def draw(self) -> None:
        self.draw_job = None
        key = self.layer_keys[self.layer_picker.current()]
        display = self.comparison.layers[key]
        unit = f" {display.unit}" if display.unit else ""
        limits = self.comparison.limits(key)
        low, high = limits
        self.ramp = tk.PhotoImage(master=self.root, data=colorbar(140, 10, limits), format="PPM")
        self.swatch.configure(image=self.ramp)
        self.scale.set(f"Общая шкала  ·  {low:.5g} … {high:.5g}{unit}")
        self.description.set(display.description)
        rows, columns = self.comparison.shape
        width = min(canvas.winfo_width() for canvas in self.canvases)
        height = min(canvas.winfo_height() for canvas in self.canvases)
        view = Viewport.fit(width, height, columns, rows)
        for side, (canvas, frame, readout) in enumerate(
            zip(self.canvases, self.frames, self.values, strict=True)
        ):
            self.views[side] = view
            ppm, _, _ = render(frame, key, view, limits=limits)
            image = tk.PhotoImage(master=self.root, data=ppm, format="PPM")
            self.images[side] = image
            canvas.delete("all")
            canvas.create_image(view.left, view.top, image=image, anchor="nw")
            if self.cell is None:
                readout.set(f"Сумма по решётке  ·  {frame.layers[key].sum():.5g}{unit}")
                continue
            x, y = self.cell
            cx, cy = view.center(x, y)
            canvas.create_rectangle(cx - 5, cy - 5, cx + 5, cy + 5, outline=ACCENT, width=2)
            readout.set(f"Клетка ({x}, {y})  ·  {frame.layers[key][y, x]:.5g}{unit}")

    def pick_cell(self, event: tk.Event[tk.Canvas]) -> None:
        side = self.canvases.index(event.widget)
        event.widget.focus_set()
        if side in self.views:
            self.cell = self.views[side].cell(event.x, event.y)
            self.schedule_draw()

    def _destroy(self, event: tk.Event[tk.Misc]) -> None:
        if event.widget is self.root:
            for job in (self.scale_job, self.draw_job, self.scrub_job, self.play_job):
                if job is not None:
                    self.root.after_cancel(job)
            self.scan.close()
