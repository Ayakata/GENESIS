"""Reproduce the M08 compartment assay through the public Genesis CLI."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

from ..m05_replication.reproduce import exact_repeat
from .model import (
    CENTER,
    INTERVAL,
    LATE,
    MODES,
    SEEDS,
    STEPS,
    THRESHOLDS,
    configuration,
    enclosed_center,
)

ROOT = Path(__file__).resolve().parents[2]
BALANCE_LIMIT = 1e-8


def execute(output: Path, seed: int, mode: str, *, repeat: bool = False) -> Recording:
    name = f"{seed}-{mode}" + ("-repeat" if repeat else "")
    config = output / "configs" / f"{name}.yaml"
    config.write_text(yaml.safe_dump(configuration(seed, mode), sort_keys=False), encoding="utf-8")
    run = output / name
    subprocess.run(
        [sys.executable, "-m", "genesis", "reactor", "--config", str(config), "--output", str(run)],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": "7" if repeat else "2"},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=120,
    )
    return Recording(run)


def observe(recording: Recording) -> dict[str, Any]:
    samples = []
    reference = {}
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        m, p = (frame.layers[f"Компонент {name}"] for name in ("M", "P"))
        y, x = np.indices(m.shape)
        radius_squared = (y - CENTER[0]) ** 2 + (x - CENTER[1]) ** 2
        regions = [enclosed_center(m >= threshold, CENTER) for threshold in THRESHOLDS]
        if frame.tick == LATE:
            reference = dict(zip(THRESHOLDS, regions, strict=True))
        overlap = []
        if reference:
            for threshold, current in zip(THRESHOLDS, regions, strict=True):
                initial = reference[threshold]
                union = int((initial | current).sum())
                overlap.append(float((initial & current).sum()) / union if union else 0.0)
        total = float(p.sum())
        samples.append(
            {
                "tick": frame.tick,
                "wall_total": float(m.sum()),
                "centre_wall": float(m[CENTER]),
                "core_fraction": float(p[radius_squared <= 9**2].sum()) / total,
                "exterior_fraction": float(p[radius_squared >= 16**2].sum()) / total,
                "interior_cells": [int(region.sum()) for region in regions],
                "interior_jaccard": overlap,
            }
        )
    late_flux: list[dict[str, float]] = []
    with (recording.directory / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["tick"] >= LATE:
                late_flux.append(row["reaction_extents"])
    return {
        "samples": samples,
        "late_min_extent": {name: min(row[name] for row in late_flux) for name in late_flux[0]},
        "summary": json.loads((recording.directory / "summary.json").read_text(encoding="utf-8")),
    }


def same_layers(left: Recording, right: Recording, names: tuple[str, ...]) -> bool:
    ticks = [ref.tick for ref in left.snapshots]
    if ticks != [ref.tick for ref in right.snapshots]:
        return False
    for index in range(len(ticks)):
        a, b = left.load_frame(index).layers, right.load_frame(index).layers
        if any(not np.array_equal(a[name], b[name]) for name in names):
            return False
    return True


def validate_run(mode: str, result: dict[str, Any]) -> list[str]:
    samples, summary = result["samples"], result["summary"]
    if [row["tick"] for row in samples] != list(range(0, STEPS + 1, INTERVAL)):
        return ["incomplete snapshot series"]
    initial, final = samples[0], samples[-1]
    late = [row for row in samples if row["tick"] >= LATE]
    checks = {
        "no prebuilt wall": initial["wall_total"] == 0 and not any(initial["interior_cells"]),
        "matter balance": summary["max_abs_matter_error"] < BALANCE_LIMIT,
        "energy balance": summary["max_abs_energy_error"] < BALANCE_LIMIT,
        "probe conserved": abs(summary["metrics"]["component_totals"]["P"] - 9) < BALANCE_LIMIT,
    }
    if mode in ("sealed", "transparent"):
        checks["forms by tick 50"] = any(
            min(row["interior_cells"]) > 0 for row in samples if row["tick"] <= 50
        )
        checks["stable interior"] = all(
            all(280 <= area <= 400 for area in row["interior_cells"])
            and min(row["interior_jaccard"]) >= 0.90
            for row in late
        )
        checks["ongoing assembly and turnover"] = all(
            result["late_min_extent"][name] >= 15 for name in ("assemble", "turnover")
        )
    else:
        checks["no enclosed centre"] = all(not any(row["interior_cells"]) for row in samples)
    if mode == "sealed":
        checks["mobile centre and retained probe"] = all(
            row["centre_wall"] < 0.002
            and row["core_fraction"] >= 0.78
            and row["exterior_fraction"] <= 1e-4
            for row in late
        )
    elif mode == "gap":
        checks["wall with sustained local reopening"] = (
            final["wall_total"] > 400 and result["late_min_extent"]["open_gap"] > 1
        )
        checks["leak through gap"] = (
            final["exterior_fraction"] >= 0.035
            and final["exterior_fraction"] - late[0]["exterior_fraction"] >= 0.02
        )
    elif mode in ("transparent", "no_assembly"):
        checks["free diffusion"] = final["core_fraction"] <= 0.16 and (
            final["exterior_fraction"] >= 0.58
        )
        if mode == "no_assembly":
            checks["no wall production"] = all(row["wall_total"] == 0 for row in samples)
    else:
        checks["bulk slowing without a distinct interior"] = (
            final["centre_wall"] >= 2 and final["core_fraction"] >= 0.99
        )
    return [label for label, passed in checks.items() if not passed]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 8:
        parser.error("--jobs must be in [1, 8]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()

    evidence = provenance()
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {
            (seed, mode): executor.submit(execute, output, seed, mode)
            for seed in SEEDS
            for mode in MODES
        }
        repeat = executor.submit(execute, output, SEEDS[0], "sealed", repeat=True)
        runs = {key: future.result() for key, future in futures.items()}
        replay = exact_repeat(runs[SEEDS[0], "sealed"], repeat.result())

    results, problems = {}, []
    pairs = []
    for seed in SEEDS:
        modes = {}
        for mode in MODES:
            result = observe(runs[seed, mode])
            modes[mode] = result
            problems.extend(f"{seed}/{mode}: {issue}" for issue in validate_run(mode, result))
        results[str(seed)] = modes
        same_wall = same_layers(
            runs[seed, "sealed"],
            runs[seed, "transparent"],
            tuple(f"Компонент {name}" for name in ("A", "B", "G", "M")),
        )
        same_tracer = same_layers(
            runs[seed, "transparent"], runs[seed, "no_assembly"], ("Компонент P",)
        )
        final = {mode: result["samples"][-1] for mode, result in modes.items()}
        gap_loss = final["gap"]["exterior_fraction"] - final["sealed"]["exterior_fraction"]
        effect = final["sealed"]["core_fraction"] - final["transparent"]["core_fraction"]
        if not (same_wall and same_tracer and gap_loss >= 0.035 and effect >= 0.60):
            problems.append(f"{seed}: matched comparisons failed")
        pairs.append(
            {
                "seed": seed,
                "same_assembly_fields_when_transparent": same_wall,
                "same_probe_with_free_diffusion": same_tracer,
                "sealed_minus_transparent_core": effect,
                "gap_minus_sealed_exterior": gap_loss,
            }
        )
    if not replay:
        problems.append("independent exact repeat differs")
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "thresholds": THRESHOLDS,
            "late_window": [LATE, STEPS],
            "pairs": pairs,
            "independent_exact_repeat": replay,
            "problems": problems,
            "runs": results,
        },
    )
    print(f"{len(runs)} runs, one exact-repeat check, {len(problems)} failures")
    for problem in problems:
        print(problem, file=sys.stderr)
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())
