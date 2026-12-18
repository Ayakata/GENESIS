"""Verify an energy-fed autocatalytic patch against three controls."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import yaml

from genesis.chemistry.config import parse_reactor_config
from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

REPOSITORY = Path(__file__).resolve().parents[2]
SEEDS = (84001, 84002, 84003)
CUTOFF = 1500
LATE = 1800
THRESHOLD = 0.25
MODES = ("active", "power_off", "blocked", "unseeded")


def execute(output: Path, seed: int, mode: str, *, repeat: bool = False) -> Path:
    config = yaml.safe_load(
        (REPOSITORY / "configs" / "autocatalytic_patch.yaml").read_text(encoding="utf-8")
    )
    config["seed"] = seed
    if mode == "power_off":
        config["energy"]["source_until"] = CUTOFF
    elif mode == "blocked":
        config["reactions"]["activate"]["rate"] = 0
    elif mode == "unseeded":
        config["components"]["X"]["initial"] = [0, 0]
    name = f"{seed}-{mode}"
    if repeat:
        name += "-repeat"
    path = output / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    run = output / name
    subprocess.run(
        [sys.executable, "-m", "genesis", "reactor", "--config", str(path), "--output", str(run)],
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONHASHSEED": "7" if repeat else "2"},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=120,
    )
    return run


def inspect(run: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = parse_reactor_config((run / "config.yaml").read_text(encoding="utf-8"))
    assert cfg.energy_source_region is not None
    timeline = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    late = timeline[LATE:]
    recording = Recording(run)
    samples = []
    reference = None
    for index, ref in enumerate(recording.snapshots):
        frame = recording.load_frame(index)
        field = frame.layers["Компонент X"]
        total = float(field.sum())
        mask = field >= THRESHOLD
        if reference is None and ref.tick >= LATE:
            reference = mask
        overlap = None
        if reference is not None:
            union = int((reference | mask).sum())
            overlap = int((reference & mask).sum()) / union if union else None
        samples.append(
            {
                "tick": ref.tick,
                "total_x": total,
                "in_source_fraction": float(field[cfg.energy_source_region.slices].sum()) / total
                if total
                else None,
                "area_x": int(mask.sum()),
                "iou": overlap,
            }
        )
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rules = ("activate", "release", "turnover")
    return {
        "state_digest": summary["state_digest"],
        "max_abs_matter_error": summary["max_abs_matter_error"],
        "max_abs_energy_error": summary["max_abs_energy_error"],
        "source_total": timeline[-1]["source_total"],
        "sink_total": timeline[-1]["sink_total"],
        "late_mean_extents": {
            rule: mean(row["reaction_extents"][rule] for row in late) for rule in rules
        },
        "late_min_extents": {
            rule: min(row["reaction_extents"][rule] for row in late) for rule in rules
        },
        "samples": samples,
    }, timeline


def validate(results: dict[str, Any], timelines: dict[str, Any]) -> list[str]:
    problems = []
    for seed in SEEDS:
        active = results[f"{seed}-active"]
        samples = [row for row in active["samples"] if row["tick"] >= LATE]
        totals = [row["total_x"] for row in samples]
        if not (
            min(totals) > 50
            and max(totals) / min(totals) <= 1.10
            and all(row["in_source_fraction"] >= 0.85 and row["iou"] >= 0.9 for row in samples)
        ):
            problems.append(f"{seed}: spatial stability threshold failed")
        means = active["late_mean_extents"]
        if min(active["late_min_extents"].values()) <= 1 or any(
            abs(means[rule] / means["activate"] - 1) > 0.05 for rule in ("release", "turnover")
        ):
            problems.append(f"{seed}: sustained turnover threshold failed")
        powered, off = timelines[f"{seed}-active"], timelines[f"{seed}-power_off"]
        if powered[: CUTOFF + 1] != off[: CUTOFF + 1] or any(
            row["source"] != 0 for row in off[CUTOFF + 1 :]
        ):
            problems.append(
                f"{seed}: power-off trajectory differs before cutoff or receives energy"
            )
        for mode in ("power_off", "blocked"):
            if results[f"{seed}-{mode}"]["samples"][-1]["total_x"] >= 0.01 * totals[-1]:
                problems.append(f"{seed}: patch retained in {mode}")
        if any(
            row["component_totals"]["X"] != 0 or row["component_totals"]["I"] != 0
            for row in timelines[f"{seed}-unseeded"]
        ):
            problems.append(f"{seed}: X or I appeared without a seed")
    for name, result in results.items():
        if max(result["max_abs_matter_error"], result["max_abs_energy_error"]) >= 1e-8:
            problems.append(f"{name}: budget error")
    return problems


def exact_repeat(left: Path, right: Path) -> bool:
    for name in ("metrics.jsonl", "summary.json"):
        if (left / name).read_bytes() != (right / name).read_bytes():
            return False
    first, second = Recording(left), Recording(right)
    if [ref.tick for ref in first.snapshots] != [ref.tick for ref in second.snapshots]:
        return False
    for index in range(len(first.snapshots)):
        a, b = first.load_frame(index), second.load_frame(index)
        if a.layers.keys() != b.layers.keys() or any(
            not np.array_equal(field, b.layers[name]) for name, field in a.layers.items()
        ):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results, timelines = {}, {}
    for seed in SEEDS:
        for mode in MODES:
            name = f"{seed}-{mode}"
            results[name], timelines[name] = inspect(execute(output, seed, mode))
    repeated = execute(output, SEEDS[0], "active", repeat=True)
    repeat_ok = exact_repeat(output / f"{SEEDS[0]}-active", repeated)
    problems = validate(results, timelines)
    if not repeat_ok:
        problems.append("independent repeat differs")
    report = {
        "status": "inconclusive" if problems else "passed",
        "provenance": provenance(),
        "design": {
            "seeds": SEEDS,
            "modes": MODES,
            "source_cutoff": CUTOFF,
            "late_window_start": LATE,
            "mask_threshold": THRESHOLD,
        },
        "independent_exact_repeat": repeat_ok,
        "problems": problems,
        "runs": results,
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
