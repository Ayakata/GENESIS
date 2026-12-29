"""Verify the bounded-spots reactor against matched controls."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording
from genesis.viewer.structures import StructureHistory, segment

from ..m05_replication.reproduce import exact_repeat
from ..m08_compartments.model import enclosed_center
from ..m08_compartments.reproduce import same_layers

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "bounded_spots.yaml"
SEEDS = (91201, 91202, 91203)
MODES = ("active", "transparent", "blocked")
TICKS = tuple(range(0, 3601, 20))
THRESHOLDS = (0.35, 0.50, 0.75)
TOLERANCE = 1e-8
LAYER = "Компонент V"


def configuration(seed: int, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown M12-1 mode: {mode}")
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["seed"] = seed
    if mode == "transparent":
        for field in ("P", "V"):
            raw["components"][field]["diffusion_barrier"]["strength"] = 0
    elif mode == "blocked":
        raw["reactions"]["convert"]["rate"] = 0
    return raw


def execute(output: Path, seed: int, mode: str, *, repeat: bool = False) -> Recording:
    name = f"{seed}-{mode}" + ("-repeat" if repeat else "")
    config = output / "configs" / f"{name}.yaml"
    config.write_text(
        yaml.safe_dump(configuration(seed, mode), allow_unicode=True), encoding="utf-8"
    )
    run = output / name
    subprocess.run(
        [sys.executable, "-m", "genesis", "reactor", "--config", str(config), "--output", str(run)],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": "7" if repeat else "2"},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=240,
    )
    return Recording(run)


def observe(recording: Recording, output: Path) -> dict[str, Any]:
    samples = []
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        m, p, v = (frame.layers[f"Компонент {name}"] for name in "MPV")
        center = tuple((length - 1) // 2 for length in m.shape)
        interiors = [enclosed_center(m >= threshold, center) for threshold in THRESHOLDS]
        interior = interiors[1]
        labels, regions = segment(v >= 0.20, 12, periodic=False)
        samples.append(
            {
                "tick": frame.tick,
                "max_wall": float(m.max()),
                "interior_area": [int(mask.sum()) for mask in interiors],
                "spots": len(regions),
                "spot_cells_outside": int(((labels > 0) & ~interior).sum()),
                "probe_mass": float(p.sum()),
                "probe_inside_fraction": float(p[interior].sum() / p.sum()),
            }
        )
    history = StructureHistory(recording, LAYER, 0.20, 12)
    for _ in history.scan():
        pass
    history.save(output / f"{recording.directory.name}.json")
    return {
        "samples": samples,
        "split_ticks": [event.tick for event in history.events if event.kind == "split"],
        "summary": json.loads((recording.directory / "summary.json").read_text(encoding="utf-8")),
    }


def validate(mode: str, result: dict[str, Any]) -> list[str]:
    rows = result["samples"]
    if tuple(row["tick"] for row in rows) != TICKS:
        return ["incomplete snapshots"]
    checks = {
        "no prebuilt wall or split": rows[0]["max_wall"] == 0 and rows[0]["spots"] == 1,
        "stable common enclosure": all(min(row["interior_area"]) > 0 for row in rows[3:]),
        "probe conservation": all(abs(row["probe_mass"] - 16) < TOLERANCE for row in rows),
        "balance": all(
            result["summary"][key] < TOLERANCE
            for key in ("max_abs_matter_error", "max_abs_energy_error")
        ),
    }
    if mode == "active":
        ticks = result["split_ticks"]
        checks["successive spot divisions"] = (
            rows[60]["spots"] == 4
            and rows[-1]["spots"] == 8
            and any(tick <= 1200 for tick in ticks)
            and any(tick > 1200 for tick in ticks)
        )
        checks["spots stay inside"] = all(row["spot_cells_outside"] == 0 for row in rows[3:])
        checks["probe stays inside"] = all(
            row["probe_inside_fraction"] >= 0.99 for row in rows[60:]
        )
    elif mode == "transparent":
        checks["probe escapes a transparent boundary"] = rows[-1]["probe_inside_fraction"] <= 0.50
    else:
        checks["no spots after blocking growth"] = not result["split_ticks"] and all(
            row["spots"] == 0 for row in rows[60:]
        )
    return [label for label, passed in checks.items() if not passed]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        parser.error("--jobs must be in [1, 6]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("configs", "history"):
        (output / folder).mkdir()
    evidence = provenance()
    cases = [(seed, "active") for seed in SEEDS] + [(SEEDS[0], mode) for mode in MODES[1:]]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {case: executor.submit(execute, output, *case) for case in cases}
        repeat = executor.submit(execute, output, SEEDS[0], "active", repeat=True)
        recordings = {case: item.result() for case, item in futures.items()}
        active = recordings[SEEDS[0], "active"]
        exact = exact_repeat(active, repeat.result())
    problems = []
    results = {}
    for (seed, mode), recording in recordings.items():
        name = f"{seed}-{mode}"
        row = observe(recording, output / "history")
        results[name] = row
        problems.extend(f"{name}: {label}" for label in validate(mode, row))
    same_wall = {
        mode: same_layers(active, recordings[SEEDS[0], mode], ("Компонент M",))
        for mode in MODES[1:]
    }
    if not all(same_wall.values()):
        problems.append("wall field changed in a matched control")
    if not exact:
        problems.append("independent repeat differs")
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "thresholds": THRESHOLDS,
            "exact_repeat": exact,
            "same_wall": same_wall,
            "problems": problems,
            "results": results,
        },
    )
    print(f"{len(recordings)} runs, one independent repeat, {len(problems)} failures")
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
