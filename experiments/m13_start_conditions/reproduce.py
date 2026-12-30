"""Run the matched M13-1 factorial on the public reactor entry point."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

from ..m05_replication.reproduce import exact_repeat
from ..m12_enclosure_transfer.transfer import save_initial
from .model import GEOMETRIES, MASS, ROOT, SEEDS, SIZE, STARTS, configuration, initial_fields
from .observe import observe


def execute(
    output: Path, seed: int, start: str, geometry: str, *, repeat: bool = False
) -> Recording:
    name = f"{seed}-{start}-{geometry}" + ("-repeat" if repeat else "")
    config = output / "configs" / f"{seed}-{geometry}.yaml"
    fields = output / "starts" / f"{seed}-{start}.npz"
    run = output / name
    subprocess.run(
        [
            sys.executable,
            "-m",
            "genesis",
            "reactor",
            "--config",
            str(config),
            "--initial-state",
            str(fields),
            "--output",
            str(run),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": "7" if repeat else "2"},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=240,
    )
    return Recording(run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 8:
        parser.error("--jobs must be in [1, 8]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("configs", "starts"):
        (output / folder).mkdir()
    evidence = provenance()
    for seed in SEEDS:
        for geometry in GEOMETRIES:
            config = output / "configs" / f"{seed}-{geometry}.yaml"
            config.write_text(
                yaml.safe_dump(configuration(seed, geometry), allow_unicode=True), encoding="utf-8"
            )
        for start in STARTS:
            save_initial(output / "starts" / f"{seed}-{start}.npz", initial_fields(seed, start))
    cases = [
        (seed, start, geometry) for seed in SEEDS for start in STARTS for geometry in GEOMETRIES
    ]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pending = {case: executor.submit(execute, output, *case) for case in cases}
        key = SEEDS[0], "fluctuations", "uniform"
        repeated = executor.submit(execute, output, *key, repeat=True)
        runs = {case: future.result() for case, future in pending.items()}
        exact = exact_repeat(runs[key], repeated.result())
    problems = [] if exact else ["independent repeat differs"]
    results = {}
    for (seed, start, geometry), run in runs.items():
        name = run.directory.name
        obs = observe(run)
        initial = obs["samples"][0]
        summary = json.loads((run.directory / "summary.json").read_text(encoding="utf-8"))
        first_frame = run.load_frame(0)
        initial_q = float(
            (first_frame.layers["Компонент U"] + first_frame.layers["Компонент V"]).sum()
        )
        initial_mass = 0 if start == "absent" else MASS
        checks = {
            "initial budgets": abs(initial_q - 8 * SIZE**2) < 1e-8
            and abs(initial["v_mass"] - initial_mass) < 1e-8,
            "no preassembled walls": initial["max_wall"] == 0,
            "starting structures": initial["spots"] == (1 if start == "seeded" else 0),
            "balance": max(summary[key] for key in ("max_abs_matter_error", "max_abs_energy_error"))
            < 1e-8,
            "V-free invariant": start != "absent"
            or all(row["v_mass"] == row["max_wall"] == 0 for row in obs["samples"]),
            "positive control": (start, geometry) != ("seeded", "uniform")
            or obs["first_persistent_tick"]["enclosure"] is not None,
        }
        reference = runs[seed, start, "uniform"].load_frame(0)
        checks["matched starting fields across geometries"] = all(
            np.array_equal(field, reference.layers[key])
            for key, field in first_frame.layers.items()
        )
        problems.extend(f"{name}: {label}" for label, valid in checks.items() if not valid)
        results[name] = {
            "start": start,
            "geometry": geometry,
            "initial_q": initial_q,
            "metrics": summary,
            **obs,
        }
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "exact_repeat": exact,
            "problems": problems,
            "results": results,
        },
    )
    print(f"{len(runs)} runs, one exact-repeat check, {len(problems)} failures")
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
