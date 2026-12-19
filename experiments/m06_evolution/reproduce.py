"""Verify inheritance and selection in an abstract two-variant reactor."""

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
from ..m05_replication.spots import Lineage, Spot, components
from ..s01_selection.analysis import exact_sign_test
from .model import FAST, ROOT, SLOW, configuration

SEEDS = tuple(range(86101, 86107))
CASES = {
    "b_fast": ((SLOW, FAST), 0.0, "mixed"),
    "a_fast": ((FAST, SLOW), 0.0, "mixed"),
    "equal_mixed": ((SLOW, SLOW), 0.0, "mixed"),
    "mutation_selection": ((SLOW, FAST), 0.002, "A"),
    "mutation_equal": ((SLOW, SLOW), 0.002, "A"),
    "no_mutation": ((SLOW, FAST), 0.0, "A"),
}
FOLLOWUP = 120


def execute(output: Path, seed: int, mode: str, *, repeat: bool = False) -> Path:
    config = configuration(seed, *CASES[mode])
    name = f"{seed}-{mode}" + ("-repeat" if repeat else "")
    path = output / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    run = output / name
    subprocess.run(
        [sys.executable, "-m", "genesis", "reactor", "--config", str(path), "--output", str(run)],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": "7" if repeat else "2"},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=240,
    )
    return run


def b_fraction(a: float, b: float) -> float:
    if a + b <= 0:
        raise ValueError("variant population is absent")
    return b / (a + b)


def spatial_inheritance(run: Path) -> list[dict[str, Any]]:
    recording = Recording(run)
    lineage = Lineage()
    ticks = [ref.tick for ref in recording.snapshots]
    for index, tick in enumerate(ticks):
        frame = recording.load_frame(index)
        a = frame.layers["Компонент A"]
        b = frame.layers["Компонент B"]
        spots = []
        for cells in components(a + b >= 0.2, 12):
            y, x = zip(*cells, strict=True)
            # Store the continuous marker fraction on the observed patch.
            share = b_fraction(float(a[y, x].sum()), float(b[y, x].sum()))
            spots.append(Spot(cells, 0.0, share))
        lineage.add(tick, spots)
    events = []
    for split in lineage.splits:
        prior = lineage.tracks[split.parent]
        parent = prior[max(prior)].v_mean
        window = [tick for tick in ticks if split.tick <= tick <= split.tick + FOLLOWUP]
        if not window or window[-1] != split.tick + FOLLOWUP:
            continue
        children = [lineage.tracks[identity] for identity in split.children]
        if any(not all(tick in child for tick in window) for child in children):
            continue
        values = [child[window[-1]].v_mean for child in children]
        events.append(
            {
                "tick": split.tick,
                "parent": split.parent,
                "children": split.children,
                "parent_b": parent,
                "children_b": values,
                "max_b_difference": max(abs(value - parent) for value in values),
            }
        )
    return events


def observe(run: Path, seed: int, mode: str) -> dict[str, Any]:
    totals = []
    produced = {"A": 0.0, "B": 0.0}
    copied_as_other = {"A": 0.0, "B": 0.0}
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            tick = row["tick"]
            values = row["component_totals"]
            share = b_fraction(values["A"], values["B"])
            if tick % 60 == 0:
                totals.append({"tick": tick, "a": values["A"], "b": values["B"], "share_b": share})
            for name, value in row["reaction_extents"].items():
                _, cross, child = name.split("_")
                produced[cross[0]] += value
                if cross[0] != child:
                    copied_as_other[child] += value
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rates, _, _ = CASES[mode]
    return {
        "seed": seed,
        "mode": mode,
        "state_digest": summary["state_digest"],
        "max_abs_matter_error": summary["max_abs_matter_error"],
        "max_abs_energy_error": summary["max_abs_energy_error"],
        "samples": totals,
        "births_by_parent_variant": produced,
        "variant_switch_births": copied_as_other,
        "mean_rate_start": rates[0] + (rates[1] - rates[0]) * totals[0]["share_b"],
        "mean_rate_end": rates[0] + (rates[1] - rates[0]) * totals[-1]["share_b"],
        "splits": spatial_inheritance(run) if mode in ("b_fast", "a_fast") else [],
    }


def validate(results: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    def row(seed: int, mode: str) -> dict[str, Any]:
        return results[f"{seed}-{mode}"]

    def end(seed: int, mode: str) -> float:
        return float(row(seed, mode)["samples"][-1]["share_b"])

    competition, mutation = [], []
    problems = []
    for seed in SEEDS:
        fastest_b, fastest_a, neutral = (
            end(seed, mode) for mode in ("b_fast", "a_fast", "equal_mixed")
        )
        competition.append(fastest_b - fastest_a)
        selected, equal = end(seed, "mutation_selection"), end(seed, "mutation_equal")
        mutation.append(selected - equal)
        neutral_start = row(seed, "equal_mixed")["samples"][0]["share_b"]
        if min(fastest_b, 1 - fastest_a) < 0.85 or abs(neutral - neutral_start) > 0.025:
            problems.append(f"{seed}: competition or label control failed")
        for mode, fast in (("b_fast", "B"), ("a_fast", "A")):
            case = row(seed, mode)
            slow = "A" if fast == "B" else "B"
            if case["births_by_parent_variant"][fast] <= 2 * case["births_by_parent_variant"][slow]:
                problems.append(f"{seed}/{mode}: reproductive output did not separate")
            sign = 1 if fast == "B" else -1
            if not any(
                (event["parent_b"] - 0.5) * sign >= 0.25
                and all((child - 0.5) * sign >= 0.25 for child in event["children_b"])
                and event["max_b_difference"] <= 0.10
                for event in case["splits"]
            ):
                problems.append(f"{seed}/{mode}: no inherited dominance in spatial division")
        mutant = row(seed, "mutation_selection")
        absence = row(seed, "no_mutation")
        if (
            mutant["samples"][0]["b"] != 0
            or mutant["variant_switch_births"]["B"] <= 0
            or selected - equal < 0.25
            or selected <= 0.45
            or mutant["mean_rate_end"] - mutant["mean_rate_start"] < 0.0045
            or any(sample["b"] != 0 for sample in absence["samples"])
        ):
            problems.append(f"{seed}: mutation and enrichment controls failed")
    for name, case in results.items():
        if max(case["max_abs_matter_error"], case["max_abs_energy_error"]) >= 1e-8:
            problems.append(f"{name}: budget error")
    stats = {
        label: {**exact_sign_test(values), "median": median(values), "values": values}
        for label, values in (("swap_effect", competition), ("mutation_selection_effect", mutation))
    }
    if any(test["p_value"] >= 0.05 for test in stats.values()):
        problems.append("paired seed test failed")
    return stats, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = [(seed, mode) for seed in SEEDS for mode in CASES]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(execute, output, seed, mode) for seed, mode in cases]
        results = {}
        for (seed, mode), future in zip(cases, futures, strict=True):
            run = future.result()
            results[run.name] = observe(run, seed, mode)
    stats, problems = validate(results)
    repeat = execute(output, SEEDS[0], "mutation_selection", repeat=True)
    replay = exact_repeat(Recording(output / f"{SEEDS[0]}-mutation_selection"), Recording(repeat))
    if not replay:
        problems.append("independent repeat differs")
    report = {
        "status": "inconclusive" if problems else "passed",
        "provenance": provenance(),
        "seeds": SEEDS,
        "independent_exact_repeat": replay,
        "statistics": stats,
        "problems": problems,
        "runs": results,
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
