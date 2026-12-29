"""Measure closed interiors and their lineages from saved fields."""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from genesis.core.topology import FloatField, Mask
from genesis.viewer.recording import Recording
from genesis.viewer.structures import Event, Labels, Region, _Tracker, segment

INTERVAL = 20
STEPS = 3600
FOLLOWUP = 200
SETTLE = 100
THRESHOLDS = (0.16, 0.165, 0.17)
WALL_THRESHOLD = THRESHOLDS[0]
SPOT_THRESHOLD = 1.6


@dataclass(frozen=True)
class Interior:
    area: int
    spots: tuple[int, ...]
    marker: float
    resource: float
    diffusive_influx: float


def interiors(
    wall: FloatField, spot_labels: Labels, threshold: float
) -> tuple[Labels, tuple[Region, ...], dict[int, tuple[int, ...]]]:
    """Keep sealed regions and associate each spot to its largest interior overlap."""
    labels, regions = segment(wall < threshold, 12, periodic=False)
    spots_by_region: dict[int, list[int]] = {}
    for spot in range(1, int(spot_labels.max()) + 1):
        hits = np.bincount(labels[spot_labels == spot], minlength=len(regions) + 1)
        hits[0] = 0
        if hits.max() > 0:
            label = int(hits.argmax())
            spots_by_region.setdefault(label, []).append(spot)
    mapping = np.zeros(len(regions) + 1, dtype=np.int64)
    selected = []
    assignments = {}
    height, width = wall.shape
    for label in sorted(spots_by_region):
        region = regions[label - 1]
        x0, y0, x1, y1 = region.bounds
        if x0 == 0 or y0 == 0 or x1 == width - 1 or y1 == height - 1:
            continue
        index = len(selected) + 1
        mapping[label] = index
        selected.append(replace(region, id=index))
        assignments[index] = tuple(spots_by_region[label])
    return mapping[labels], tuple(selected), assignments


def inward_flux(field: FloatField, interior: Mask, rate: float) -> float:
    """Net amount entering the fixed mask during the next closed diffusion step."""
    flux = 0.0
    for axis in (0, 1):
        values = np.moveaxis(field, axis, 0)
        mask = np.moveaxis(interior, axis, 0)
        change = mask[1:].astype(np.int8) - mask[:-1]
        flux += float(((values[:-1] - values[1:]) * change).sum())
    return rate * flux


def descendants(events: list[Event], parent: int, start: int, end: int) -> set[int]:
    """Follow explicit splits through a short sequence of separations."""
    lineage = {parent}
    for event in events:
        if not start <= event.tick <= end:
            continue
        touched = lineage.intersection(region.id for region in event.before)
        if not touched:
            continue
        if event.kind != "split":
            return set()
        lineage.difference_update(touched)
        lineage.update(region.id for region in event.after)
    return lineage


def observe(recording: Recording, threshold: float) -> dict[str, Any]:
    if recording.boundary != "closed":
        raise ValueError("Enclosure measurements require a closed lattice")
    tracker = _Tracker()
    events: list[Event] = []
    measurements: dict[int, dict[int, Interior]] = {}
    samples = []
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        m, p, u, v = (frame.layers[f"Компонент {name}"] for name in "MPUV")
        spot_labels, spots = segment(v >= SPOT_THRESHOLD, 12, periodic=False)
        labels, regions, assignments = interiors(m, spot_labels, threshold)
        events.extend(tracker.update(frame.tick, labels, regions))
        current = {}
        for label, region in enumerate(tracker.regions, 1):
            mask = labels == label
            current[region.id] = Interior(
                region.area,
                assignments[label],
                float(p[mask].sum()),
                float(u[mask].sum()),
                inward_flux(u, mask, 0.04),
            )
        measurements[frame.tick] = current
        samples.append(
            {
                "tick": frame.tick,
                "wall_max": float(m.max()),
                "spots": len(spots),
                "interiors": len(current),
                "single_spot_interiors": sum(len(row.spots) == 1 for row in current.values()),
                "probe_mass": float(p.sum()),
                "probe_inside": sum(row.marker for row in current.values()),
            }
        )

    qualified = []
    rejected = []
    depth: dict[int, int] = {}
    for event in events:
        prior = event.previous_tick
        if event.kind != "split" or prior is None:
            continue
        parent = event.before[0].id
        tick = event.tick
        before = measurements[prior][parent]
        if before.marker <= 0 or any(
            parent not in measurements.get(t, {}) for t in range(tick - 100, tick, INTERVAL)
        ):
            rejected.append({"tick": tick, "parent": parent, "reason": "parent persistence"})
            continue
        settled = tick + SETTLE
        children = sorted(descendants(events, parent, tick, settled))
        if len(children) < 2:
            rejected.append({"tick": tick, "parent": parent, "reason": "unresolved separation"})
            continue
        rows = [measurements.get(t, {}) for t in range(settled, settled + FOLLOWUP + 1, INTERVAL)]
        if any(child not in row for child in children for row in rows):
            rejected.append({"tick": tick, "parent": parent, "reason": "child persistence"})
            continue
        if any(len(row[child].spots) != 1 for row in rows for child in children):
            rejected.append({"tick": tick, "parent": parent, "reason": "single spot per child"})
            continue
        children_data = []
        for child in children:
            start, end = rows[0][child], rows[-1][child]
            children_data.append(
                {
                    "id": child,
                    "settled_marker_fraction_of_parent": start.marker / before.marker,
                    "minimum_marker_retention": min(row[child].marker for row in rows)
                    / start.marker
                    if start.marker
                    else 0,
                    "min_influx": min(row[child].diffusive_influx for row in rows),
                    "final_resource": end.resource,
                }
            )
        if any(
            row["settled_marker_fraction_of_parent"] < 0.08
            or row["minimum_marker_retention"] < 0.45
            or row["min_influx"] <= 0
            for row in children_data
        ):
            rejected.append({"tick": tick, "parent": parent, "reason": "marker or influx"})
            continue
        generation = depth.get(parent, 0) + 1
        depth.update((child, generation) for child in children)
        qualified.append(
            {
                "tick": tick,
                "settled_tick": settled,
                "parent": parent,
                "generation": generation,
                "parent_marker": before.marker,
                "children": children_data,
            }
        )
    return {"samples": samples, "qualified_splits": qualified, "rejected_splits": rejected}
