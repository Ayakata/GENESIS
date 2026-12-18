"""Verify spatial reproduction from local reaction and diffusion."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

from .spots import Lineage, Spot, components, shape_similarity

REPOSITORY = Path(__file__).resolve().parents[2]
SEEDS = (85101, 85102, 85103)
THRESHOLDS = (0.18, 0.20, 0.22)
FOLLOWUP = 200
SIMILARITY = 0.70


def analyze(recording: Recording) -> dict[str, Any]:
    lineages = {threshold: Lineage() for threshold in THRESHOLDS}
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        u, v = frame.layers["Компонент U"], frame.layers["Компонент V"]
        for threshold, lineage in lineages.items():
            spots = []
            for cells in components(v >= threshold, 12):
                y, x = zip(*cells, strict=True)
                spots.append(Spot(cells, float(u[y, x].mean()), float(v[y, x].mean())))
            lineage.add(frame.tick, spots)
    measurements = {}
    for threshold, lineage in lineages.items():
        events = []
        templates = {}
        interval = recording.snapshots[1].tick - recording.snapshots[0].tick
        splits = {split.parent: split for split in lineage.splits}
        founder = splits.get(0)
        if founder is not None:
            leaves = list(founder.children)
            end = founder.tick + 60
            pending = list(leaves)
            while pending:
                identity = pending.pop()
                branch = splits.get(identity)
                if branch is not None and branch.tick <= end:
                    leaves.remove(identity)
                    leaves.extend(branch.children)
                    pending.extend(branch.children)
            verified = end + FOLLOWUP
            if all(
                all(t in lineage.tracks[identity] for t in range(end, verified + 1, interval))
                for identity in leaves
            ):
                initial = [lineage.tracks[identity][verified] for identity in leaves]
                if (
                    min(shape_similarity(initial[0].cells, spot.cells) for spot in initial)
                    >= SIMILARITY
                ):
                    templates = dict(zip(leaves, initial, strict=True))
        for split in lineage.splits:
            if split.parent not in templates:
                continue
            reference = templates[split.parent]
            tick = split.tick + FOLLOWUP
            follow = range(split.tick, tick + 1, interval)
            children = [
                lineage.tracks[child][tick]
                for child in split.children
                if all(t in lineage.tracks[child] for t in follow)
            ]
            if len(children) != len(split.children):
                continue
            scores = [shape_similarity(reference.cells, child.cells) for child in children]
            contrast = [abs(reference.u_mean - child.u_mean) for child in children]
            peak = [abs(reference.v_mean - child.v_mean) for child in children]
            if min(scores) < SIMILARITY or max(contrast + peak) > 0.05:
                continue
            events.append(
                {
                    "split_tick": split.tick,
                    "verification_tick": tick,
                    "parent": split.parent,
                    "children": split.children,
                    "min_shape_iou": min(scores),
                    "max_u_mean_difference": max(contrast),
                    "max_v_mean_difference": max(peak),
                    "areas": [len(child.cells) for child in children],
                }
            )
            templates.update(zip(split.children, children, strict=True))
        measurements[str(threshold)] = {
            "initial_spots": sum(0 in track for track in lineage.tracks.values()),
            "final_spots": len(lineage.previous),
            "verified_splits": events,
            "founder_split_tick": founder.tick if founder is not None else None,
            "descendant_split": bool(events),
        }
    return measurements


def execute(output: Path, seed: int, mode: str, *, repeat: bool = False) -> Path:
    config = yaml.safe_load(
        (REPOSITORY / "configs" / "dividing_spots.yaml").read_text(encoding="utf-8")
    )
    config["seed"] = seed
    if mode == "blocked":
        config["reactions"]["convert"]["rate"] = 0
    elif mode == "unseeded":
        config["components"]["V"]["initial"] = [0, 0]
    name = f"{seed}-{mode}" + ("-repeat" if repeat else "")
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


def exact_repeat(left: Recording, right: Recording) -> bool:
    for name in ("metrics.jsonl", "summary.json"):
        if (left.directory / name).read_bytes() != (right.directory / name).read_bytes():
            return False
    if [ref.tick for ref in left.snapshots] != [ref.tick for ref in right.snapshots]:
        return False
    for index in range(len(left.snapshots)):
        a, b = left.load_frame(index), right.load_frame(index)
        if any(not np.array_equal(field, b.layers[name]) for name, field in a.layers.items()):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results, problems = {}, []
    for seed in SEEDS:
        for mode in ("active", "blocked", "unseeded"):
            run = execute(output, seed, mode)
            observations = analyze(Recording(run))
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            name = run.name
            results[name] = {"summary": summary, "thresholds": observations}
            if max(summary["max_abs_matter_error"], summary["max_abs_energy_error"]) >= 1e-8:
                problems.append(f"{name}: budget error")
            for threshold, row in observations.items():
                if mode == "active":
                    valid = row["initial_spots"] == 1 and row["descendant_split"]
                else:
                    valid = not row["verified_splits"] and row["final_spots"] == 0
                if not valid:
                    problems.append(f"{name}/{threshold}: lineage criterion failed")
    repeated = execute(output, SEEDS[0], "active", repeat=True)
    replay = exact_repeat(Recording(output / f"{SEEDS[0]}-active"), Recording(repeated))
    if not replay:
        problems.append("independent repeat differs")
    report = {
        "status": "inconclusive" if problems else "passed",
        "provenance": provenance(),
        "seeds": SEEDS,
        "thresholds": THRESHOLDS,
        "min_shape_iou": SIMILARITY,
        "persistence_ticks": FOLLOWUP,
        "independent_exact_repeat": replay,
        "problems": problems,
        "runs": results,
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
