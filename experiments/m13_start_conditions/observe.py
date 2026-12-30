"""Measure persistent spots and closed occupied interiors in recorded runs."""

from typing import Any

from genesis.viewer.recording import Recording
from genesis.viewer.structures import _Tracker, segment

from ..m12_dividing_enclosures.observe import SPOT_THRESHOLD, WALL_THRESHOLD, interiors
from .model import INTERVAL, MASS, STEPS

PERSISTENCE = 200
EXTINCTION = MASS * 0.001


def observe(recording: Recording) -> dict[str, Any]:
    expected = list(range(0, STEPS + 1, INTERVAL))
    if recording.boundary != "closed" or [ref.tick for ref in recording.snapshots] != expected:
        raise ValueError("M13-1 requires a complete recording on the closed lattice")
    spot_tracker, enclosure_tracker = _Tracker(), _Tracker()
    born: dict[str, dict[int, int]] = {"spot": {}, "enclosure": {}}
    confirmed: dict[str, int | None] = {"spot": None, "enclosure": None}
    birth: dict[str, int | None] = confirmed.copy()
    rows = []
    for index in range(len(expected)):
        frame = recording.load_frame(index)
        m, v = (frame.layers[f"Компонент {name}"] for name in "MV")
        spot_labels, spots = segment(v >= SPOT_THRESHOLD, 12, periodic=False)
        enclosure_labels, enclosures, _ = interiors(m, spot_labels, WALL_THRESHOLD)
        for name, tracker, labels, regions in (
            ("spot", spot_tracker, spot_labels, spots),
            ("enclosure", enclosure_tracker, enclosure_labels, enclosures),
        ):
            tracker.update(frame.tick, labels, regions)
            for region in tracker.regions:
                since = born[name].setdefault(region.id, frame.tick)
                if confirmed[name] is None and frame.tick - since >= PERSISTENCE:
                    birth[name] = since
                    confirmed[name] = frame.tick
        rows.append(
            {
                "tick": frame.tick,
                "spots": len(spots),
                "enclosures": len(enclosures),
                "v_mass": float(v.sum()),
                "max_wall": float(m.max()),
            }
        )
    return {
        "first_persistent_tick": birth,
        "confirmation_tick": confirmed,
        "extinct_at_horizon": all(
            row["v_mass"] < EXTINCTION for row in rows if row["tick"] >= STEPS - PERSISTENCE
        ),
        "samples": rows,
    }
