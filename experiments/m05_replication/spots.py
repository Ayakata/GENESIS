"""Read-only lineage detection for thresholded fields on a closed lattice."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Cell = tuple[int, int]
Cells = frozenset[Cell]


def components(mask: NDArray[np.bool_], minimum: int) -> list[Cells]:
    unseen = {(int(y), int(x)) for y, x in zip(*np.nonzero(mask), strict=True)}
    found = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        queue = [start]
        for y, x in queue:
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    queue.append(neighbor)
        if len(queue) >= minimum:
            found.append(frozenset(queue))
    return found


def _centered(cells: Cells) -> Cells:
    center_y = round(sum(y for y, _ in cells) / len(cells))
    center_x = round(sum(x for _, x in cells) / len(cells))
    return frozenset((y - center_y, x - center_x) for y, x in cells)


def shape_similarity(left: Cells, right: Cells) -> float:
    """Best IoU under lattice symmetries and a one-cell centering tolerance."""
    reference = _centered(left)
    sample = _centered(right)
    best = 0.0
    for swap in (False, True):
        axes = [(x, y) if swap else (y, x) for y, x in sample]
        for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            oriented = [(sy * y, sx * x) for y, x in axes]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    aligned = {(y + dy, x + dx) for y, x in oriented}
                    best = max(best, len(reference & aligned) / len(reference | aligned))
    return best


@dataclass(frozen=True)
class Spot:
    cells: Cells
    u_mean: float
    v_mean: float


@dataclass(frozen=True)
class Split:
    tick: int
    parent: int
    children: tuple[int, ...]


class Lineage:
    """Track only unambiguous overlap. Mergers start unrelated tracks."""

    def __init__(self) -> None:
        self.tracks: dict[int, dict[int, Spot]] = {}
        self.previous: dict[int, Spot] = {}
        self.splits: list[Split] = []

    def add(self, tick: int, spots: list[Spot]) -> None:
        matches = [
            [
                identity
                for identity, prior in self.previous.items()
                if len(spot.cells & prior.cells) >= 0.5 * len(spot.cells)
            ]
            for spot in spots
        ]
        # A merge may have less than half its area in each prior mask.
        clean = [
            linked
            if sum(bool(spot.cells & prior.cells) for prior in self.previous.values()) == 1
            else []
            for spot, linked in zip(spots, matches, strict=True)
        ]
        children: dict[int, list[int]] = {}
        current = {}
        for index, spot in enumerate(spots):
            parents = clean[index]
            if parents and clean.count(parents) == 1:
                identity = parents[0]
            else:
                identity = len(self.tracks)
                self.tracks[identity] = {}
                if parents:
                    children.setdefault(parents[0], []).append(identity)
            self.tracks[identity][tick] = spot
            current[identity] = spot
        self.previous = current
        self.splits.extend(
            Split(tick, parent, tuple(ids)) for parent, ids in sorted(children.items())
        )
