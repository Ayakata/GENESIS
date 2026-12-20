"""Pair reactor snapshots by exact tick and share their field ranges."""

from __future__ import annotations

from collections.abc import Generator

from genesis.chemistry.display import LayerDisplay, Scale

from .recording import Frame, Recording


class Comparison:
    def __init__(self, primary: Recording, control: Recording):
        if not primary.chemistry or not control.chemistry:
            raise ValueError("Для сравнения нужны две записи цифрового реактора.")
        self.recordings = primary, control
        indices = [{ref.tick: i for i, ref in enumerate(run.snapshots)} for run in self.recordings]
        self.ticks = tuple(sorted(indices[0].keys() & indices[1].keys()))
        if not self.ticks:
            raise ValueError("В записях нет снимков с одинаковыми тиками.")
        self.indices = tuple((indices[0][tick], indices[1][tick]) for tick in self.ticks)
        first = primary.load_frame(self.indices[0][0])
        second = control.load_frame(self.indices[0][1])
        self.shape = first.land.shape
        if second.land.shape != self.shape:
            raise ValueError("Для сравнения размеры решёток должны совпадать.")
        self.layers: dict[str, LayerDisplay] = {}
        self.incompatible: list[str] = []
        for key in first.layers:
            if key not in second.layers:
                continue
            left = primary.layer_display.get(key, LayerDisplay())
            right = control.layer_display.get(key, LayerDisplay())
            if left.unit and right.unit and left.unit != right.unit:
                self.incompatible.append(key)
                continue
            self.layers[key] = LayerDisplay(
                left.label or right.label,
                left.unit or right.unit,
                left.description or right.description,
            )
        if not self.layers:
            raise ValueError("В записях нет общих слоёв с сопоставимыми единицами.")
        self.first = first, second

    def load(self, index: int) -> tuple[Frame, Frame]:
        i, j = self.indices[index]
        primary, control = self.recordings
        pair = primary.load_frame(i), control.load_frame(j)
        for frame in pair:
            if frame.land.shape != self.shape or not self.layers.keys() <= frame.layers.keys():
                raise ValueError(f"Размер или состав слоёв изменился на тике {frame.tick}.")
        return pair

    def prepare_ranges(self) -> Generator[tuple[int, int, int], None, None]:
        """Yield progress while resolving missing ranges from archived snapshots."""
        for side, run in enumerate(self.recordings):
            if not self.layers.keys() <= run.layer_ranges.keys():
                for count in run.scan_layer_ranges():
                    yield side, count, len(run.snapshots)
                if not self.layers.keys() <= run.layer_ranges.keys():
                    raise ValueError("Не удалось вычислить диапазоны общих слоёв.")

    def limits(self, layer: str) -> Scale:
        primary, control = self.recordings
        low_a, high_a = primary.layer_ranges[layer]
        low_b, high_b = control.layer_ranges[layer]
        return min(low_a, low_b), max(high_a, high_b)
