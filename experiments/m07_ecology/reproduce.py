"""Measure spatial specialization and coexistence in saved reactor runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

from ..m05_replication.reproduce import exact_repeat
from ..s01_selection.analysis import exact_sign_test
from .model import HEIGHT, MODES, SEEDS, STEPS, WIDTH, configuration

ROOT = Path(__file__).resolve().parents[2]
LATE = 800


def fraction(part: float, other: float) -> float:
    if part + other <= 0:
        raise ValueError("Both quantities are zero")
    return part / (part + other)


def spatial_gap(run: dict[str, Any]) -> float:
    last = run["samples"][-1]
    return float(last["share_a_left"] - last["share_a_right"])


def execute(output: Path, seed: int, mode: str, *, repeat: bool = False) -> Path:
    name = f"{seed}-{mode}" + ("-repeat" if repeat else "")
    config = output / f"{name}.yaml"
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
    return run


def observe(run: Path, seed: int, mode: str) -> dict[str, Any]:
    recording = Recording(run)
    samples = []
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        a, b = frame.layers["Компонент A"], frame.layers["Компонент B"]
        left_a, right_a = float(a[:, : WIDTH // 2].sum()), float(a[:, WIDTH // 2 :].sum())
        left_b, right_b = float(b[:, : WIDTH // 2].sum()), float(b[:, WIDTH // 2 :].sum())
        samples.append(
            {
                "tick": frame.tick,
                "share_a_left": fraction(left_a, left_b),
                "share_a_right": fraction(right_a, right_b),
                "global_a": fraction(left_a + right_a, left_b + right_b),
                "total_a": left_a + right_a,
                "total_b": left_b + right_b,
            }
        )
    late_flux: list[dict[str, float]] = []
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["tick"] >= LATE:
                late_flux.append(row["reaction_extents"])
    resource_a, resource_b = ("W", "U") if mode == "swapped" else ("U", "W")
    preferences = {}
    for variant, resource, other in (("A", resource_a, resource_b), ("B", resource_b, resource_a)):
        preferences[variant] = min(
            fraction(row[f"use_{resource}_{variant}"], row[f"use_{other}_{variant}"])
            for row in late_flux
        )
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    return {
        "seed": seed,
        "mode": mode,
        "samples": samples,
        "late_min_resource_share": preferences,
        "summary": summary,
    }


def validate(results: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    problems = []
    mosaic_gaps, swap_gaps = [], []
    for seed in SEEDS:
        for mode in MODES:
            name = f"{seed}-{mode}"
            row = results[name]
            samples = row["samples"]
            late = [sample for sample in samples if sample["tick"] >= LATE]
            start, end = samples[0], late[-1]
            if end["tick"] != STEPS or not all(
                abs(sample["global_a"] - 0.5) <= 0.10
                and min(sample["total_a"], sample["total_b"]) >= 0.1 * WIDTH * HEIGHT
                for sample in late
            ):
                problems.append(f"{name}: late coexistence criterion failed")
            for variant in ("a", "b"):
                totals = [sample[f"total_{variant}"] for sample in late]
                if max(totals) > 1.05 * min(totals):
                    problems.append(f"{name}: late quantity of {variant} not stable")
            if mode in ("uniform", "equal"):
                if any(
                    abs(sample["share_a_left"] - sample["share_a_right"]) > 0.05 for sample in late
                ):
                    problems.append(f"{name}: control shows spatial segregation")
            else:
                direction = -1 if mode == "swapped" else 1
                left, right = (
                    ("share_a_right", "share_a_left")
                    if direction < 0
                    else ("share_a_left", "share_a_right")
                )
                if not all(sample[left] >= 0.85 and sample[right] <= 0.15 for sample in late):
                    problems.append(f"{name}: spatial segregation criterion failed")
                if min(row["late_min_resource_share"].values()) < 0.80:
                    problems.append(f"{name}: resource specialization criterion failed")
            if mode.startswith("rare"):
                share = start["global_a"] if mode == "rare_a" else 1 - start["global_a"]
                if not 0 < share <= 0.012:
                    problems.append(f"{name}: incorrect initial rarity")
            summary = row["summary"]
            if max(summary["max_abs_matter_error"], summary["max_abs_energy_error"]) >= 1e-8:
                problems.append(f"{name}: budget error")

        mosaic = spatial_gap(results[f"{seed}-mosaic"])
        mosaic_gaps.append(mosaic - spatial_gap(results[f"{seed}-uniform"]))
        swap_gaps.append(mosaic - spatial_gap(results[f"{seed}-swapped"]))

    tests = {
        label: {**exact_sign_test(values), "median": median(values), "values": values}
        for label, values in (
            ("mosaic_minus_uniform", mosaic_gaps),
            ("mosaic_minus_swap", swap_gaps),
        )
    }
    if any(test["p_value"] >= 0.05 for test in tests.values()):
        problems.append("paired seed test failed")
    return tests, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = [(seed, mode) for seed in SEEDS for mode in MODES]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(execute, output, seed, mode) for seed, mode in cases]
        results = {}
        for (seed, mode), future in zip(cases, futures, strict=True):
            run = future.result()
            results[run.name] = observe(run, seed, mode)
    tests, problems = validate(results)
    repeat = execute(output, SEEDS[0], "mosaic", repeat=True)
    replay = exact_repeat(Recording(output / f"{SEEDS[0]}-mosaic"), Recording(repeat))
    if not replay:
        problems.append("independent repeat differs")
    report = {
        "status": "inconclusive" if problems else "passed",
        "provenance": provenance(),
        "seeds": SEEDS,
        "late_window_start": LATE,
        "independent_exact_repeat": replay,
        "statistics": tests,
        "problems": problems,
        "runs": results,
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
