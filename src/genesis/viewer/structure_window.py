"""Browse structure events and jump to their source snapshots."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Iterator
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .recording import Recording
from .structures import Event, Kind, Region, StructureHistory

EVENT_NAMES: dict[Kind, str] = {
    "initial": "На первом кадре",
    "appearance": "Появление",
    "split": "Разделение",
    "merge": "Слияние",
    "disappearance": "Исчезновение",
    "ambiguous": "Неоднозначная связь",
}


class StructureWindow:
    def __init__(
        self,
        root: tk.Toplevel,
        recording: Recording,
        layers: dict[str, str],
        selected: str,
        navigate: Callable[[int, str, tuple[Region, ...]], None],
    ):
        self.root, self.recording, self.layers, self.navigate = root, recording, layers, navigate
        self.history: StructureHistory | None = None
        self.scan: Iterator[int] | None = None
        self.job: str | None = None
        root.title("Genesis — история структур")
        root.geometry("660x440")
        root.minsize(540, 340)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Destroy>", self._destroy, add="+")

        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")
        self.layer = ttk.Combobox(controls, values=list(layers), state="readonly", width=25)
        self.layer.set(selected)
        self.layer.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Label(controls, text="Слой").grid(row=0, column=0, sticky="w")
        self.threshold = self._entry(controls, 1, "Порог", "0.2")
        self.minimum = self._entry(controls, 2, "Мин. клеток", "12")
        self.start = ttk.Button(controls, text="Анализировать", command=self.analyze)
        self.start.grid(row=1, column=3, padx=(8, 0))
        controls.columnconfigure(0, weight=1)

        table = ttk.Frame(root, padding=(8, 0))
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(
            table, columns=("tick", "event", "regions"), show="headings", selectmode="browse"
        )
        for key, label, width in (
            ("tick", "Тик", 70),
            ("event", "Событие", 155),
            ("regions", "Области до → после", 225),
        ):
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, stretch=key == "regions")
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda _: self._show_selected())
        self.tree.bind("<Return>", lambda _: self.jump())

        footer = ttk.Frame(root, padding=8)
        footer.pack(fill="x")
        self.before = ttk.Button(footer, text="Кадр до", command=lambda: self.jump(before=True))
        self.after = ttk.Button(footer, text="Кадр события", command=self.jump)
        self.save = ttk.Button(footer, text="Сохранить JSON…", command=self.export)
        for button in (self.before, self.after, self.save):
            button.pack(side="left", padx=(0, 6))
            button.state(["disabled"])
        self.status = tk.StringVar(master=root)
        ttk.Label(root, textvariable=self.status, padding=(8, 0, 8, 8)).pack(fill="x")

    @staticmethod
    def _entry(parent: ttk.Frame, column: int, title: str, initial: str) -> ttk.Entry:
        ttk.Label(parent, text=title).grid(row=0, column=column, sticky="w", padx=4)
        entry = ttk.Entry(parent, width=9)
        entry.insert(0, initial)
        entry.grid(row=1, column=column, padx=4)
        return entry

    def analyze(self) -> None:
        if self.job is not None:
            return
        try:
            history = StructureHistory(
                self.recording,
                self.layers[self.layer.get()],
                float(self.threshold.get().replace(",", ".")),
                int(self.minimum.get()),
            )
        except ValueError as exc:
            messagebox.showerror("Параметры анализа", str(exc), parent=self.root)
            return
        self.history, self.scan = history, history.scan()
        self.tree.delete(*self.tree.get_children())
        for button in (self.before, self.after, self.save, self.start):
            button.state(["disabled"])
        self.status.set("Чтение снимков…")
        self.job = self.root.after_idle(self._advance)

    def _advance(self) -> None:
        self.job = None
        if self.scan is None or self.history is None:
            return
        try:
            count = next(self.scan)
        except StopIteration:
            self.scan = None
            for index, event in enumerate(self.history.events):
                old = ", ".join(f"#{region.id}" for region in event.before) or "—"
                new = ", ".join(f"#{region.id}" for region in event.after) or "—"
                self.tree.insert(
                    "",
                    "end",
                    iid=str(index),
                    values=(event.tick, EVENT_NAMES[event.kind], f"{old} → {new}"),
                )
            self.start.state(["!disabled"])
            self.save.state(["!disabled"])
            self.status.set(f"Событий: {len(self.history.events)}")
        except (ValueError, OSError) as exc:
            self.history = self.scan = None
            self.start.state(["!disabled"])
            self.status.set("Анализ прерван")
            messagebox.showerror("Не удалось прочитать запись", str(exc), parent=self.root)
        else:
            self.status.set(f"Снимки {count} / {len(self.recording.snapshots)}")
            self.job = self.root.after(1, self._advance)

    def _show_selected(self) -> None:
        event = self.selected()
        self.before.state(["!disabled"] if event and event.before else ["disabled"])
        self.after.state(["!disabled"] if event else ["disabled"])
        if event:
            self.jump(before=not event.after)

    def selected(self) -> Event | None:
        selection = self.tree.selection()
        return self.history.events[int(selection[0])] if selection and self.history else None

    def jump(self, *, before: bool = False) -> None:
        event = self.selected()
        if event is not None and self.history is not None:
            tick = event.previous_tick if before else event.tick
            if tick is not None:
                regions = event.before if before else event.after
                self.navigate(tick, self.history.layer, regions)

    def export(self) -> None:
        if self.history is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".json",
            initialfile="structure-history.json",
        )
        if path:
            try:
                self.history.save(Path(path))
            except (OSError, ValueError) as exc:
                messagebox.showerror("Не удалось сохранить историю", str(exc), parent=self.root)

    def close(self) -> None:
        self.root.destroy()

    def _destroy(self, event: tk.Event[tk.Misc]) -> None:
        if event.widget is not self.root:
            return
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        self.scan = None
