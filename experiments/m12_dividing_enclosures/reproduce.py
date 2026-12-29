"""Verify successive enclosure divisions on held-out digital reactor runs."""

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

from ..m05_replication.reproduce import exact_repeat
from ..m08_compartments.reproduce import same_layers
from .observe import INTERVAL, STEPS, THRESHOLDS, observe

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "dividing_enclosures.yaml"
SEEDS = (92201, 92202, 92203)
MODES = ("active", "transparent", "no_wall")


def configuration(seed: int, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown M12-2 mode: {mode}")
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["seed"] = seed
    if mode == "transparent":
        raw["components"]["P"]["diffusion_barrier"]["strength"] = 0
    elif mode == "no_wall":
        raw["reactions"]["assemble"]["rate"] = 0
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


def validate(mode: str, row: dict[str, Any]) -> list[str]:
    problems = []
    for threshold, result in row["thresholds"].items():
        samples = result["samples"]
        divisions = result["qualified_splits"]
        checks = {
            "snapshot coverage": [s["tick"] for s in samples]
            == list(range(0, STEPS + 1, INTERVAL)),
            "zero preassembled wall": samples[0]["wall_max"] == 0,
            "probe budget": all(abs(s["probe_mass"] - 100) < 1e-8 for s in samples),
        }
        if mode == "active":
            checks["two linked generations"] = any(event["generation"] >= 2 for event in divisions)
            checks["eight final interiors"] = samples[-1]["single_spot_interiors"] == 8
        elif mode == "no_wall":
            checks["spots alone do not count as enclosures"] = samples[-1][
                "spots"
            ] == 8 and not any(s["interiors"] for s in samples)
        problems.extend(f"{threshold}: {label}" for label, valid in checks.items() if not valid)
    if max(row["summary"][key] for key in ("max_abs_matter_error", "max_abs_energy_error")) >= 1e-8:
        problems.append("matter or energy balance")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        parser.error("--jobs must be in [1, 6]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    evidence = provenance()
    cases = [(seed, "active") for seed in SEEDS] + [(SEEDS[0], mode) for mode in MODES[1:]]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {case: executor.submit(execute, output, *case) for case in cases}
        repeat = executor.submit(execute, output, SEEDS[0], "active", repeat=True)
        recordings = {case: result.result() for case, result in futures.items()}
        exact = exact_repeat(recordings[SEEDS[0], "active"], repeat.result())
    results = {}
    problems = []
    for (seed, mode), recording in recordings.items():
        name = f"{seed}-{mode}"
        row = {
            "thresholds": {str(q): observe(recording, q) for q in THRESHOLDS},
            "summary": json.loads(
                (recording.directory / "summary.json").read_text(encoding="utf-8")
            ),
        }
        results[name] = row
        problems.extend(f"{name}: {label}" for label in validate(mode, row))
    # Catalyst proposals share a reactant budget with growth. Test the
    # transparent intervention alone for matching M and V dynamics.
    matched = same_layers(
        recordings[SEEDS[0], "active"],
        recordings[SEEDS[0], "transparent"],
        ("Компонент M", "Компонент V"),
    )
    if not matched:
        problems.append("transparent control changes wall or spots")
    if not exact:
        problems.append("independent repeat differs")
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "exact_repeat": exact,
            "matched_transparent": matched,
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
