"""Compare opposite carrier states with mass-matched spatial permutations."""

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

from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

from ..m05_replication.reproduce import exact_repeat
from ..m08_compartments.reproduce import same_layers
from ..m12_enclosure_transfer.transfer import save_initial
from .model import DONOR_TICK, ROOT, configuration, patterned, transfer
from .observe import observe

DONORS = (92201, 92204, 92205, 92206)
PERMUTATIONS = (1, 2, 3, 4)
LATE = 300


def donor_runs(output: Path, pilot_archive: Path, jobs: int) -> dict[int, Recording]:
    archive = output / "donors"
    archive.mkdir()
    pilot = Recording(pilot_archive / "92201-active")
    base = yaml.safe_load(
        (ROOT / "configs" / "dividing_enclosures.yaml").read_text(encoding="utf-8")
    )
    pending = {}
    with ThreadPoolExecutor(max_workers=min(jobs, 3)) as executor:
        for seed in DONORS[1:]:
            base["seed"] = seed
            base["run"]["steps"] = DONOR_TICK
            config = archive / f"{seed}.yaml"
            config.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
            pending[seed] = executor.submit(run, config, archive / str(seed))
    return {DONORS[0]: pilot, **{seed: task.result() for seed, task in pending.items()}}


def run(config: Path, output: Path, initial: Path | None = None, hash_seed: str = "2") -> Recording:
    command = [
        sys.executable,
        "-m",
        "genesis",
        "reactor",
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    if initial is not None:
        command.extend(("--initial-state", str(initial)))
    subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=300,
    )
    return Recording(output)


def quantify(rows: dict[str, Any], worlds: dict[str, Recording]) -> dict[str, Any]:
    reference = worlds["plus"]
    # Geometry is causally isolated from the readout in the registered scenario.
    matched = all(
        same_layers(reference, recording, tuple(f"Компонент {name}" for name in "AMUV"))
        for name, recording in worlds.items()
        if name != "plus"
    )
    condition = {}
    for name, row in rows.items():
        late = [sample["contrast"] for sample in row["samples"] if sample["tick"] >= LATE]
        condition[name] = {
            "median_late_contrast": float(np.median(late)) if None not in late else None,
            "min_child_mass": min(
                (
                    item["carrier_mass_f"]
                    for sample in row["samples"]
                    if sample["tick"] >= LATE
                    for item in sample["regions"].values()
                ),
                default=0,
            ),
        }
    return {"matched_geometry": matched, "conditions": condition}


def validate(row: dict[str, Any]) -> list[str]:
    problems = []
    values = row["comparison"]["conditions"]
    if not row["comparison"]["matched_geometry"]:
        problems.append("intervention changed geometry fields")
    if not row["matched_initial_material"]:
        problems.append("initial component amounts or per-cell budgets differ")
    for name, run_data in row["runs"].items():
        start = run_data["samples"][0]
        if any(
            abs(sample[key] - start[key]) >= 1e-8
            for sample in run_data["samples"]
            for key in ("f_total", "s_total")
        ):
            problems.append(f"{name}: carrier basis balance")
        if (
            max(
                run_data["summary"][key] for key in ("max_abs_matter_error", "max_abs_energy_error")
            )
            >= 1e-8
        ):
            problems.append(f"{name}: reactor balance")
        if run_data["split_tick"] is None or run_data["split_tick"] > 160:
            problems.append(f"{name}: no traced founder division by tick 160")
        if values[name]["median_late_contrast"] is None or values[name]["min_child_mass"] < 5:
            problems.append(f"{name}: lost daughters or carrier during readout")
    return problems


def test_pattern(results: dict[int, Any]) -> dict[str, Any]:
    heldout = []
    for seed in DONORS[1:]:
        values = results[seed]["comparison"]["conditions"]
        plus = values["plus"]["median_late_contrast"]
        minus = values["minus"]["median_late_contrast"]
        shuffled = [values[f"shuffle-{p}"]["median_late_contrast"] for p in PERMUTATIONS]
        defined = plus is not None and minus is not None and None not in shuffled
        retained = defined and plus >= 0.30 and minus <= -0.30
        erased = defined and all(abs(value) <= 0.22 for value in shuffled)
        heldout.append(
            {
                "seed": seed,
                "plus": plus,
                "minus": minus,
                "shuffled": shuffled,
                "pattern_predictive": retained,
                "shuffled_below_threshold": erased,
            }
        )
    return {
        "supported": all(
            r["pattern_predictive"] and r["shuffled_below_threshold"] for r in heldout
        ),
        "heldout": heldout,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "runs" / "m12-dividing-enclosures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 8:
        parser.error("--jobs must be in [1, 8]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "starts").mkdir()
    evidence = provenance()
    donors = donor_runs(output, args.archive, args.jobs)
    config = output / "recipient.yaml"
    config.write_text(yaml.safe_dump(configuration(), allow_unicode=True), encoding="utf-8")
    cfg = parse_reactor_config(config.read_text(encoding="utf-8"))
    cases = {}
    sources = {}
    initial_matches = {}
    for seed, donor in donors.items():
        frame_index = next(i for i, ref in enumerate(donor.snapshots) if ref.tick == DONOR_TICK)
        parent = transfer(donor.load_frame(frame_index), Reactor(cfg))
        sources[seed] = {
            "tick": DONOR_TICK,
            "snapshot_sha256": donor.snapshots[frame_index].sha256,
            "crop": parent.bounds,
            "interior_area": int(parent.interior.sum()),
        }
        designs = {"plus": patterned(parent, 1), "minus": patterned(parent, -1)}
        for perm in PERMUTATIONS:
            # The same null state serves both orientations independently of their label.
            designs[f"shuffle-{perm}"] = patterned(parent, 1, seed * 10 + perm)
        initial = designs["plus"]
        f, s, x = (initial.component_names.index(name) for name in "FSX")
        initial_matches[seed] = all(
            np.array_equal(
                np.sort(fields.quantities[x].ravel()), np.sort(initial.quantities[x].ravel())
            )
            and all(
                np.array_equal(
                    fields.quantities[i] + fields.quantities[x],
                    initial.quantities[i] + initial.quantities[x],
                )
                for i in (f, s)
            )
            and all(
                np.array_equal(fields.quantities[i], initial.quantities[i])
                for i in range(len(initial.component_names))
                if i not in (f, s, x)
            )
            for fields in designs.values()
        )
        for name, fields in designs.items():
            path = output / "starts" / f"{seed}-{name}.npz"
            save_initial(path, fields)
            cases[seed, name] = path
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pending = {
            key: executor.submit(run, config, output / f"{key[0]}-{key[1]}", start)
            for key, start in cases.items()
        }
        key = DONORS[0], "plus"
        repeat = executor.submit(run, config, output / "repeat", cases[key], "7")
        runs = {case: task.result() for case, task in pending.items()}
        exact = exact_repeat(runs[key], repeat.result())
    problems = [] if exact else ["independent repeat differs"]
    results = {}
    for seed in DONORS:
        worlds = {name: recording for (donor, name), recording in runs.items() if donor == seed}
        data = {}
        for name, recording in worlds.items():
            summary = json.loads((recording.directory / "summary.json").read_text(encoding="utf-8"))
            data[name] = {**observe(recording), "summary": summary}
        row = {
            "source": sources[seed],
            "runs": data,
            "comparison": quantify(data, worlds),
            "matched_initial_material": initial_matches[seed],
        }
        results[seed] = row
        problems.extend(f"{seed}: {problem}" for problem in validate(row))
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "exact_repeat": exact,
            "hypothesis": test_pattern(results),
            "results": results,
            "problems": problems,
        },
    )
    print(f"{len(runs)} recipient runs, one exact repeat, {len(problems)} failures")
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
