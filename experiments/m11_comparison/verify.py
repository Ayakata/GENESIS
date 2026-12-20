"""Verify the comparison model on M08 and M10 archive pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.comparison import Comparison
from genesis.viewer.recording import Frame, Recording

ROOT = Path(__file__).resolve().parents[2]


def report_pair(main: str, control: str, layer: str) -> tuple[Comparison, dict[str, object]]:
    pair = Comparison(Recording(ROOT / main), Recording(ROOT / control))
    expected = []
    for run in pair.recordings:
        rows = [run.load_frame(i).layers[layer] for i in range(len(run.snapshots))]
        expected.append(
            (min(float(row.min()) for row in rows), max(float(row.max()) for row in rows))
        )
    list(pair.prepare_ranges())
    low, high = pair.limits(layer)
    if (low, high) != (min(row[0] for row in expected), max(row[1] for row in expected)):
        raise ValueError(f"{main}: shared range disagrees with archive extrema")
    for index, tick in enumerate(pair.ticks):
        if any(frame.tick != tick for frame in pair.load(index)):
            raise ValueError(f"{main}: mismatched pair at {tick}")
    return pair, {
        "common_snapshots": len(pair.ticks),
        "last_tick": pair.ticks[-1],
        "shared_limits": [low, high],
        "main": main,
        "control": control,
    }


def contrast(frame: Frame) -> float:
    a, b = (frame.layers[f"Компонент {name}"] for name in "AB")
    mid = b.shape[1] // 2
    mass = a + b
    return float(b[:, mid:].sum() / mass[:, mid:].sum() - b[:, :mid].sum() / mass[:, :mid].sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    m08, result08 = report_pair(
        "runs/m08-check/88101-sealed", "runs/m08-check/88101-gap", "Компонент P"
    )
    a, b = (frame.layers["Компонент P"] for frame in m08.load(len(m08.ticks) - 1))
    y, x = np.indices(a.shape)
    exterior = (y - 24) ** 2 + (x - 24) ** 2 >= 16**2
    outer = [float(field[exterior].sum() / field.sum()) for field in (a, b)]
    result08["exterior_probe_fraction"] = outer
    m10, result10 = report_pair(
        "runs/m10-check/runs/strong-opposed-off/seed-90201",
        "runs/m10-check/runs/uniform-opposed-off/seed-90201",
        "Компонент B",
    )
    early = [contrast(frame) for frame in m10.load(m10.ticks.index(60))]
    late = [contrast(frame) for frame in m10.load(len(m10.ticks) - 1)]
    result10.update(contrast_tick_60=early, contrast_last_tick=late)
    passed = outer[0] < 0.0001 and outer[1] > 0.035 and max(early) < -0.5
    passed = passed and late[0] > 0.90 and abs(late[1]) < 0.01
    report = {"provenance": provenance(), "passed": passed, "m08": result08, "m10": result10}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
