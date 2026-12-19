"""Measure local memory and receiver response in saved Genesis reactor runs."""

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
    BALANCE,
    DISTANCES,
    INTERVAL,
    LATE,
    MODES,
    RECEIVERS,
    RESPONSE,
    ROOT,
    SEEDS,
    SENDER,
    STEPS,
    TRIGGER_CLEAR,
    configuration,
)

FIELD_ATOL = 1e-12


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
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        a, x, t, s, r, o = (frame.layers[f"Компонент {name}"] for name in "AXTSRO")
        outside = np.ones(a.shape, dtype=np.bool_)
        outside[SENDER] = False
        memory = x[SENDER] / (a[SENDER] + x[SENDER])
        samples.append(
            {
                "tick": frame.tick,
                "memory": float(memory.mean()),
                "min_local_memory": float(memory.min()),
                "trigger_max": float(t.max()),
                "immobile_outside_max": float(
                    max(a[outside].max(), x[outside].max(), t[outside].max())
                ),
                "signal_max": float(s.max()),
                "response_max": float(o.max()),
                "signal_sender": float(s[SENDER].mean()),
                "signal_receivers": [float(s[region].mean()) for region in RECEIVERS],
                "responses": [
                    float((o[region] / (r[region] + o[region])).mean()) for region in RECEIVERS
                ],
            }
        )
    with (recording.directory / "metrics.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    late_fluxes = [row["reaction_extents"] for row in rows if row["tick"] >= LATE]
    return {
        "samples": samples,
        "first_response_ticks": [
            next((row["tick"] for row in samples if row["responses"][i] >= RESPONSE), None)
            for i in range(len(RECEIVERS))
        ],
        "late_min_extent": {name: min(row[name] for row in late_fluxes) for name in late_fluxes[0]},
        "late_max_turnover_error": max(abs(row["feedback"] - row["forget"]) for row in late_fluxes),
        "late_max_write": max(row["write"] for row in late_fluxes),
        "final_trigger_import": rows[-1]["matter_import"]["t"],
        "initial_matter": rows[0]["matter"],
        "summary": json.loads((recording.directory / "summary.json").read_text(encoding="utf-8")),
    }


def validate_run(mode: str, result: dict[str, Any]) -> list[str]:
    samples, summary = result["samples"], result["summary"]
    if [row["tick"] for row in samples] != list(range(0, STEPS + 1, INTERVAL)):
        return ["incomplete snapshot series"]
    first, final = samples[0], samples[-1]
    late = [row for row in samples if row["tick"] >= LATE]
    checks = {
        "no prebuilt memory, message or response": (
            first["memory"] == first["signal_max"] == first["response_max"] == 0
        ),
        "trigger and memory confined to sender": all(
            row["immobile_outside_max"] == 0 for row in samples
        ),
        "trigger cleared by tick 60 without import": (
            result["final_trigger_import"] == 0
            and all(row["trigger_max"] < TRIGGER_CLEAR for row in samples if row["tick"] >= 60)
        ),
        "matter balance": summary["max_abs_matter_error"] < BALANCE,
        "energy balance": summary["max_abs_energy_error"] < BALANCE,
    }
    if mode in ("no_pulse", "weak_pulse", "no_feedback"):
        checks["no persistent state or late response"] = all(
            row["memory"] <= 1e-6 and max(row["responses"]) <= 0.02 for row in late
        )
        if mode == "no_feedback":
            checks["write succeeded before forgetting"] = (
                max(row["memory"] for row in samples) >= 0.20
            )
        elif mode == "weak_pulse":
            checks["weak pulse produces a transient mark"] = (
                max(row["memory"] for row in samples) >= 0.02
            )
        else:
            checks["no spontaneous writing"] = all(row["memory"] == 0 for row in samples)
    else:
        checks["each sender cell retains the written state"] = all(
            row["min_local_memory"] >= 0.80 for row in late
        )
        flux = result["late_min_extent"]
        checks["ongoing feedback despite ongoing decay"] = (
            min(flux["feedback"], flux["forget"]) >= 3
            and result["late_max_turnover_error"] <= 1e-9
            and result["late_max_write"] <= 1e-20
        )
    if mode == "active":
        arrivals = result["first_response_ticks"]
        checks["ordered response after trigger clearance"] = (
            all(tick is not None for tick in arrivals)
            and 60 < arrivals[0] < arrivals[1] < arrivals[2] <= 750
        )
        checks["sustained remote response"] = all(
            all(
                value >= limit
                for value, limit in zip(row["responses"], (0.85, 0.50, 0.18), strict=True)
            )
            for row in late
        )
    elif mode in ("no_emission", "no_transport", "no_sensor"):
        checks["no receiver response"] = all(not any(row["responses"]) for row in samples)
        if mode == "no_sensor":
            checks["signal still reaches all observation regions"] = (
                min(final["signal_receivers"]) >= 0.01
            )
        elif mode == "no_transport":
            checks["signal remains at sender"] = final["signal_sender"] > 1 and all(
                not any(row["signal_receivers"]) for row in samples
            )
        else:
            checks["no emitted signal"] = all(row["signal_sender"] == 0 for row in samples)
    return [label for label, passed in checks.items() if not passed]


def matched_checks(recordings: dict[str, Recording], results: dict[str, Any]) -> dict[str, bool]:
    active = recordings["active"]
    matter = results["active"]["initial_matter"]
    return {
        "same_initial_matter": all(
            all(
                abs(value - row["initial_matter"][name]) < BALANCE for name, value in matter.items()
            )
            for row in results.values()
        ),
        "same_written_fields_with_broken_channel": all(
            close_layers(active, recordings[mode], ("A", "X", "T"))
            for mode in ("no_emission", "no_transport", "no_sensor")
        ),
        "same_signal_without_sensing": close_layers(active, recordings["no_sensor"], ("S",)),
    }


def close_layers(left: Recording, right: Recording, names: tuple[str, ...]) -> bool:
    ticks = [ref.tick for ref in left.snapshots]
    if ticks != [ref.tick for ref in right.snapshots]:
        return False
    for index in range(len(ticks)):
        a, b = left.load_frame(index).layers, right.load_frame(index).layers
        for component in names:
            name = f"Компонент {component}"
            if not np.allclose(a[name], b[name], atol=FIELD_ATOL, rtol=0):
                return False
    return True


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
        repeat = executor.submit(execute, output, SEEDS[0], "active", repeat=True)
        replay = exact_repeat(futures[SEEDS[0], "active"].result(), repeat.result())

    results, matched, problems = {}, {}, []
    for seed in SEEDS:
        recordings = {mode: futures[seed, mode].result() for mode in MODES}
        modes = {mode: observe(recording) for mode, recording in recordings.items()}
        for mode, result in modes.items():
            problems.extend(f"{seed}/{mode}: {issue}" for issue in validate_run(mode, result))
        comparisons = matched_checks(recordings, modes)
        problems.extend(f"{seed}: {label}" for label, passed in comparisons.items() if not passed)
        results[str(seed)] = modes
        matched[str(seed)] = comparisons
    if not replay:
        problems.append("independent exact repeat differs")
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "late_window": [LATE, STEPS],
            "distances": DISTANCES,
            "response_threshold": RESPONSE,
            "matched": matched,
            "independent_exact_repeat": replay,
            "problems": problems,
            "runs": results,
        },
    )
    print(f"{len(futures)} runs, one exact-repeat check, {len(problems)} failures")
    for problem in problems:
        print(problem, file=sys.stderr)
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())
