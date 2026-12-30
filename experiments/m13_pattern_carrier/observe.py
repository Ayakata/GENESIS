"""Read a carrier contrast in descendants linked by enclosure overlap."""

from typing import Any

import numpy as np

from genesis.viewer.recording import Recording
from genesis.viewer.structures import _Tracker, segment

from ..m12_dividing_enclosures.observe import SPOT_THRESHOLD, WALL_THRESHOLD, interiors
from .model import INTERVAL, STEPS


def observe(recording: Recording) -> dict[str, Any]:
    ticks = list(range(0, STEPS + 1, INTERVAL))
    if recording.boundary != "closed" or [ref.tick for ref in recording.snapshots] != ticks:
        raise ValueError("Carrier measurement requires all closed-lattice snapshots")
    tracker = _Tracker()
    founder = None
    split_tick = None
    children: tuple[int, ...] = ()
    rows = []
    for index in range(len(ticks)):
        frame = recording.load_frame(index)
        m, v, f, s, x = (frame.layers[f"Компонент {name}"] for name in "MVFSX")
        spots, _ = segment(v >= SPOT_THRESHOLD, 12, periodic=False)
        labels, regions, assignments = interiors(m, spots, WALL_THRESHOLD)
        events = tracker.update(frame.tick, labels, regions)
        if index == 0:
            if len(regions) != 1:
                raise ValueError("Expected one founder compartment")
            founder = tracker.regions[0].id
        region_rows = {}
        for label, region in enumerate(tracker.regions, 1):
            mask = labels == label
            ys, xs = np.where(mask)
            bound = float(x[mask].sum())
            total = bound + float(f[mask].sum())
            region_rows[region.id] = {
                "area": region.area,
                "axis": float((xs - ys).mean()),
                "bound_fraction": bound / total if total else 0,
                "spots": len(assignments[label]),
                "carrier_mass_f": total,
            }
        for event in events:
            if event.kind == "split" and event.before[0].id == founder and len(event.after) == 2:
                split_tick = frame.tick
                children = tuple(
                    sorted(
                        (region.id for region in event.after),
                        key=lambda key: region_rows[key]["axis"],
                    )
                )
        contrast = None
        if children and all(key in region_rows for key in children):
            left, right = (region_rows[key] for key in children)
            contrast = right["bound_fraction"] - left["bound_fraction"]
        rows.append(
            {
                "tick": frame.tick,
                "f_total": float((f + x).sum()),
                "s_total": float((s + x).sum()),
                "contrast": contrast,
                "regions": region_rows,
            }
        )
    return {"founder": founder, "split_tick": split_tick, "children": children, "samples": rows}
