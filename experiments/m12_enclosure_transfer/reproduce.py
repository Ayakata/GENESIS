"""Transfer observed daughter compartments and run paired interventions."""

import argparse
import json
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
from genesis.viewer.structures import segment

from ..m08_compartments.reproduce import same_layers
from ..m12_dividing_enclosures.observe import SPOT_THRESHOLD, WALL_THRESHOLD, interiors
from .transfer import Inoculum, save_initial, transplant

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "dividing_enclosures.yaml"
DONORS = (92201, 92202, 92203)
MODES = ("active", "transparent", "no_wall", "no_growth")
STEPS, INTERVAL = 1200, 20
LATE = 600


def configuration(mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown M12-3 mode: {mode}")
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["seed"] = 92301
    raw["world"].update(width=48, height=48)
    raw["run"].update(steps=STEPS, snapshot_interval=INTERVAL)
    for name in ("U", "V", "P"):
        row = raw["components"][name]
        del row["initial_region"]
        row.pop("outside", None)
        row["initial"] = [8, 8] if name == "U" else [0, 0]
    if mode == "transparent":
        raw["components"]["P"]["diffusion_barrier"]["strength"] = 0
    elif mode == "no_wall":
        raw["reactions"]["assemble"]["rate"] = 0
    elif mode == "no_growth":
        raw["reactions"]["convert"]["rate"] = 0
    return raw


def execute(output: Path, seed: int, mode: str) -> Recording:
    config = output / "configs" / f"{mode}.yaml"
    initial = output / "transplants" / f"{seed}.npz"
    path = output / f"{seed}-{mode}"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "genesis",
            "reactor",
            "--config",
            str(config),
            "--initial-state",
            str(initial),
            "--output",
            str(path),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=180,
    )
    return Recording(path)


def observe(recording: Recording, inoculum: Inoculum) -> dict[str, Any]:
    rows = []
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        m, p, v = (frame.layers[f"Компонент {name}"] for name in "MPV")
        labels_v, spots = segment(v >= SPOT_THRESHOLD, 12, periodic=False)
        labels_m, regions, _ = interiors(m, labels_v, WALL_THRESHOLD)
        marker = float(p.sum())
        rows.append(
            {
                "tick": frame.tick,
                "spots": len(spots),
                "compartments": len(regions),
                "marker_total": marker,
                "marker_in_compartments": float(p[labels_m > 0].sum() / marker),
                "marker_in_initial_mask": float(p[inoculum.interior].sum() / marker),
                "spot_mass": float(v.sum()),
                "max_wall": float(m.max()),
            }
        )
    summary = json.loads((recording.directory / "summary.json").read_text(encoding="utf-8"))
    occupancy = next((row["tick"] for row in rows if row["compartments"] == 0), None)
    reclosed = next(
        (
            row["tick"]
            for row in rows
            if occupancy is not None and row["tick"] > occupancy and row["compartments"] > 0
        ),
        None,
    )
    late = [row for row in rows if row["tick"] >= LATE]
    return {
        "samples": rows,
        "summary": summary,
        "first_open_tick": occupancy,
        "first_reclosed_tick": reclosed,
        "late_closed_fraction": sum(bool(row["compartments"]) for row in late) / len(late),
    }


def assess(results: dict[str, Any], matched: bool, initial_mass: float) -> list[str]:
    problems = []
    for mode, data in results.items():
        rows = data["samples"]
        if [row["tick"] for row in rows] != list(range(0, STEPS + 1, INTERVAL)):
            problems.append(f"{mode}: missing frames")
        if rows[0]["compartments"] != 1 or abs(rows[0]["marker_in_initial_mask"] - 1) > 1e-12:
            problems.append(f"{mode}: incorrect starting compartment")
        if any(abs(row["marker_total"] - initial_mass) >= 1e-8 for row in rows):
            problems.append(f"{mode}: marker balance")
        for key in ("max_abs_matter_error", "max_abs_energy_error"):
            if data["summary"][key] >= 1e-8:
                problems.append(f"{mode}: {key}")
    if not matched:
        problems.append("transparent control changed M or V")
    active, transparent, no_wall, no_growth = (results[mode] for mode in MODES)
    if any(row["spots"] == 0 for row in active["samples"]):
        problems.append("transferred spot disappeared")
    if (
        active["late_closed_fraction"] < 0.6
        or active["samples"][-1]["compartments"] < 1
        or (active["first_open_tick"] is not None and active["first_reclosed_tick"] is None)
    ):
        problems.append("insufficient recovery of enclosure")
    if max(row["compartments"] for row in no_wall["samples"] if row["tick"] >= LATE):
        problems.append("enclosure persisted without assembly")
    if not no_wall["samples"][-1]["spots"]:
        problems.append("control without assembly lost its spots")
    if any(row["spots"] for row in no_growth["samples"] if row["tick"] >= LATE):
        problems.append("spot detected without growth")
    edge = active["samples"][-1]["marker_in_initial_mask"]
    free = transparent["samples"][-1]["marker_in_initial_mask"]
    if edge < 2 * free or edge - free < 0.08:
        problems.append("insufficient transport effect in the fixed comparison area")
    return problems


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
    for folder in ("configs", "transplants"):
        (output / folder).mkdir()
    evidence = provenance()
    for mode in MODES:
        (output / "configs" / f"{mode}.yaml").write_text(
            yaml.safe_dump(configuration(mode), allow_unicode=True), encoding="utf-8"
        )
    cfg = (output / "configs" / "active.yaml").read_text(encoding="utf-8")
    recipient = Reactor(parse_reactor_config(cfg))
    inocula = {}
    for seed in DONORS:
        donor = Recording(args.archive / f"{seed}-active")
        frame = donor.load_frame(len(donor.snapshots) - 1)
        if frame.tick != 3600:
            raise ValueError(f"Expected donor tick 3600 for {seed}")
        inoculum = transplant(frame, recipient)
        inoculum.source["snapshot_sha256"] = donor.snapshots[-1].sha256
        inocula[seed] = inoculum
        save_initial(output / "transplants" / f"{seed}.npz", inoculum.fields)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        tasks = {(s, m): executor.submit(execute, output, s, m) for s in DONORS for m in MODES}
        recordings = {key: task.result() for key, task in tasks.items()}

    evidence_rows = {}
    problems = []
    for seed, inoculum in inocula.items():
        runs = {mode: recordings[seed, mode] for mode in MODES}
        active = runs["active"]
        for mode, control in runs.items():
            if any(
                not np.array_equal(a, b)
                for a, b in zip(
                    active.load_frame(0).layers.values(),
                    control.load_frame(0).layers.values(),
                    strict=True,
                )
            ):
                problems.append(f"{seed}/{mode}: starting fields differ")
        matched = same_layers(active, runs["transparent"], ("Компонент M", "Компонент V"))
        results = {mode: observe(run, inoculum) for mode, run in runs.items()}
        baseline = inoculum.source["transferred_mass"]["P"]
        problems.extend(f"{seed}: {problem}" for problem in assess(results, matched, baseline))
        evidence_rows[seed] = {
            "source": inoculum.source,
            "matched_transparent": matched,
            "runs": results,
        }
    write_json(
        output / "report.json",
        {
            "provenance": evidence,
            "problems": problems,
            "results": evidence_rows,
        },
    )
    print(f"{len(recordings)} transfers, {len(problems)} failures")
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
