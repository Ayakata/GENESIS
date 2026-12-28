"""Describe changes in thresholded structures between recorded snapshots."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .recording import Recording

Cell = tuple[int, int]
Kind = Literal["initial", "appearance", "split", "merge", "disappearance", "ambiguous"]
Bounds = tuple[int, int, int, int]
Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Region:
    id: int
    area: int
    anchor: Cell
    bounds: Bounds


@dataclass(frozen=True)
class Event:
    kind: Kind
    tick: int
    previous_tick: int | None
    before: tuple[Region, ...]
    after: tuple[Region, ...]


def segment(
    mask: NDArray[np.bool_], minimum: int, *, periodic: bool
) -> tuple[Labels, tuple[Region, ...]]:
    """Label four-neighbour regions in row-major seed order."""
    height, width = mask.shape
    pending = mask.ravel().copy()
    labels = np.zeros(pending.shape, dtype=np.int64)
    regions: list[Region] = []
    for start in np.flatnonzero(pending).tolist():
        if not pending[start]:
            continue
        pending[start] = False
        cells = [start]
        for offset in cells:
            y, x = divmod(offset, width)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if periodic:
                    ny, nx = ny % height, nx % width
                elif not (0 <= ny < height and 0 <= nx < width):
                    continue
                adjacent = ny * width + nx
                if pending[adjacent]:
                    pending[adjacent] = False
                    cells.append(adjacent)
        if len(cells) >= minimum:
            label = len(regions) + 1
            labels[cells] = label
            y_array, x_array = np.divmod(cells, width)
            y, x = divmod(start, width)
            regions.append(
                Region(
                    label,
                    len(cells),
                    (x, y),
                    (
                        int(x_array.min()),
                        int(y_array.min()),
                        int(x_array.max()),
                        int(y_array.max()),
                    ),
                )
            )
    return labels.reshape(mask.shape), tuple(regions)


class StructureHistory:
    def __init__(self, recording: Recording, layer: str, threshold: float, minimum: int):
        if not recording.chemistry:
            raise ValueError("Для истории структур нужна запись цифрового реактора.")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("Порог должен быть конечным положительным числом.")
        if minimum < 1:
            raise ValueError("Минимальная площадь должна быть не меньше одной клетки.")
        self.recording = recording
        self.layer = layer
        self.threshold = threshold
        self.minimum = minimum
        self.events: list[Event] = []
        self.processed = 0

    def scan(self) -> Iterator[int]:
        if self.processed:
            raise ValueError("Для нового анализа создайте новую историю.")
        tracker = _Tracker()
        for index in range(len(self.recording.snapshots)):
            frame = self.recording.load_frame(index)
            field = frame.layers.get(self.layer)
            if field is None:
                raise ValueError(f"Слой «{self.layer}» отсутствует на тике {frame.tick}.")
            labels, regions = segment(
                field >= self.threshold,
                self.minimum,
                periodic=self.recording.boundary == "periodic",
            )
            self.events.extend(tracker.update(frame.tick, labels, regions))
            self.processed = index + 1
            yield self.processed

    def report(self) -> dict[str, object]:
        if self.processed != len(self.recording.snapshots):
            raise ValueError("Дождитесь окончания анализа.")
        return {
            "structure_history_version": 1,
            "seed": self.recording.seed,
            "layer": self.layer,
            "threshold": self.threshold,
            "minimum_cells": self.minimum,
            "boundary": self.recording.boundary,
            "snapshots": [(ref.tick, ref.sha256) for ref in self.recording.snapshots],
            "events": [asdict(event) for event in self.events],
        }

    def save(self, output: Path) -> None:
        payload = json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")


class _Tracker:
    """Resolve each connected group of the consecutive-frame overlap graph."""

    def __init__(self) -> None:
        self.previous: Labels | None = None
        self.regions: tuple[Region, ...] = ()
        self.tick: int | None = None
        self.next_id = 1

    def update(self, tick: int, labels: Labels, regions: tuple[Region, ...]) -> list[Event]:
        previous = self.previous
        old_count = len(self.regions)
        size = old_count + len(regions)
        links: list[list[int]] = [[] for _ in range(size)]
        weak: set[int] = set()
        if previous is not None:
            if previous.shape != labels.shape:
                raise ValueError(f"Размер сетки изменился на тике {tick}.")
            overlap = (previous != 0) & (labels != 0)
            stride = len(regions) + 1
            pairs, counts = np.unique(
                previous[overlap] * stride + labels[overlap], return_counts=True
            )
            for code, count in zip(pairs.tolist(), counts.tolist(), strict=True):
                old, new = divmod(code, stride)
                a, b = old - 1, old_count + new - 1
                links[a].append(b)
                links[b].append(a)
                if 2 * count < min(self.regions[a].area, regions[new - 1].area):
                    weak.update((a, b))

        stamped = list(regions)
        events = []
        seen: set[int] = set()
        for start in range(size):
            if start in seen:
                continue
            group = [start]
            seen.add(start)
            for node in group:
                for neighbor in links[node]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        group.append(neighbor)
            old_indices = sorted(node for node in group if node < old_count)
            new_indices = sorted(node - old_count for node in group if node >= old_count)
            before = tuple(self.regions[i] for i in old_indices)
            uncertain = not weak.isdisjoint(group) or (len(before) > 1 and len(new_indices) > 1)
            if not uncertain and len(before) == len(new_indices) == 1:
                i = new_indices[0]
                stamped[i] = replace(stamped[i], id=before[0].id)
                continue
            for i in new_indices:
                stamped[i] = replace(stamped[i], id=self.next_id)
                self.next_id += 1
            after = tuple(stamped[i] for i in new_indices)
            kind: Kind
            if uncertain:
                kind = "ambiguous"
            elif not before:
                kind = "initial" if self.tick is None else "appearance"
            elif not after:
                kind = "disappearance"
            else:
                kind = "split" if len(after) > 1 else "merge"
            events.append(Event(kind, tick, self.tick, before, after))
        self.previous, self.regions, self.tick = labels, tuple(stamped), tick
        return events
