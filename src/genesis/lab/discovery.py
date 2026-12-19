"""Rank recorded reactor trajectories and test discoveries on held-out seeds."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from genesis.chemistry.config import parse_reactor_config
from genesis.config import parse_yaml_mapping
from genesis.history.artifacts import provenance, write_json
from genesis.lab.reactor import run_reactor
from genesis.viewer.recording import Recording

SCHEMA_VERSION = 1
EVENTS = ("rare_recovery", "spatial_sorting", "spatial_reversal")
FEATURES = (
    "early_min_contrast",
    "early_max_contrast",
    "late_mean_contrast",
    "peak_share",
    "recovery_time",
    "late_mean_share",
)
_NAME = re.compile(r"[a-z][a-z0-9_]{0,23}")


@dataclass(frozen=True)
class Axis:
    name: str
    paths: tuple[str, ...]
    levels: dict[str, tuple[float, ...]]
    reference: str


@dataclass(frozen=True)
class Plan:
    base: dict[str, Any]
    components: tuple[str, str]
    split: int
    search_seeds: tuple[int, ...]
    heldout_seeds: tuple[int, ...]
    top: int
    axes: tuple[Axis, ...]


@dataclass(frozen=True)
class Sample:
    tick: int
    total: float
    share: float
    contrast: float
    occupied: bool


@dataclass(frozen=True)
class Observation:
    samples: tuple[Sample, ...]
    descriptor: tuple[float, ...]
    events: dict[str, int]
    state_digest: str


def _integer(value: object, low: int, high: int, label: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return value


def _mapping(value: object, keys: str, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"{label} requires exactly: {keys}")
    return value


def _seeds(value: object, minimum: int, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not minimum <= len(value) <= 8:
        raise ValueError(f"{label} requires {minimum} to 8 seeds")
    seeds = tuple(_integer(seed, 0, 2**64 - 1, label) for seed in value)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{label} contains duplicate seeds")
    return seeds


def _slot(root: Any, path: str) -> tuple[Any, str | int]:
    parts = path.split(".")
    current = root
    for index, part in enumerate(parts):
        if isinstance(current, dict) and part in current:
            key: str | int = part
        elif isinstance(current, list) and part.isascii() and part.isdecimal():
            key = int(part)
            if key >= len(current):
                raise ValueError(f"Unknown parameter: {path}")
        else:
            raise ValueError(f"Unknown parameter: {path}")
        if index == len(parts) - 1:
            return current, key
        current = current[key]
    raise ValueError(f"Empty parameter path: {path}")


def _axis(row: object, base: dict[str, Any]) -> Axis:
    raw = _mapping(row, "name paths levels reference", "axis")
    name, paths, levels, reference = (raw[key] for key in ("name", "paths", "levels", "reference"))
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("axis name must be a short lowercase identifier")
    if not isinstance(paths, list) or not 1 <= len(paths) <= 16:
        raise ValueError(f"{name} requires 1 to 16 parameter paths")
    for path in paths:
        if not isinstance(path, str) or not path.startswith(("components.", "reactions.")):
            raise ValueError(f"{name} may only vary component and reaction parameters")
        parent, key = _slot(base, path)
        if type(parent[key]) not in (int, float):
            raise ValueError(f"{path} must point to a numeric parameter")
    if not isinstance(levels, dict) or not 2 <= len(levels) <= 8:
        raise ValueError(f"{name} requires 2 to 8 levels")
    values = {}
    for label, numbers in levels.items():
        if not isinstance(label, str) or not _NAME.fullmatch(label):
            raise ValueError(f"{name} level must be a short lowercase identifier")
        if not isinstance(numbers, list) or len(numbers) != len(paths):
            raise ValueError(f"{name}/{label} must assign every path")
        if any(type(number) not in (int, float) or not -1e6 <= number <= 1e6 for number in numbers):
            raise ValueError(f"{name}/{label} requires finite numbers in [-1e6, 1e6]")
        values[label] = tuple(numbers)
    if len(set(values.values())) != len(values):
        raise ValueError(f"{name} contains duplicate levels")
    if not isinstance(reference, str) or reference not in values:
        raise ValueError(f"{name} reference must name one of its levels")
    return Axis(name, tuple(paths), values, reference)


def load_plan(path: Path) -> Plan:
    raw = _mapping(
        parse_yaml_mapping(path.read_text(encoding="utf-8")),
        "version base components split search_seeds heldout_seeds top axes",
        "discovery plan",
    )
    _integer(raw["version"], SCHEMA_VERSION, SCHEMA_VERSION, "version")
    if not isinstance(raw["base"], str) or not raw["base"]:
        raise ValueError("base must name a reactor YAML file")
    base_text = (path.parent / raw["base"]).read_text(encoding="utf-8")
    base = parse_yaml_mapping(base_text)
    config = parse_reactor_config(base_text)
    if config.boundary != "closed":
        raise ValueError("spatial contrast requires a closed world")
    if (
        config.steps < 8
        or not 1 <= config.snapshot_interval <= config.steps // 8
        or config.steps % config.snapshot_interval
    ):
        raise ValueError("discovery requires at least eight uniformly spaced sampling intervals")
    components = raw["components"]
    names = {component.name for component in config.components}
    if (
        not isinstance(components, list)
        or len(components) != 2
        or any(not isinstance(name, str) or name not in names for name in components)
        or components[0] == components[1]
    ):
        raise ValueError("components must identify two distinct reactor fields")
    split = _integer(raw["split"], 1, config.width - 1, "split")
    search = _seeds(raw["search_seeds"], 2, "search_seeds")
    heldout = _seeds(raw["heldout_seeds"], 2, "heldout_seeds")
    if not set(search).isdisjoint(heldout):
        raise ValueError("held-out seeds must be different from search seeds")
    if not isinstance(raw["axes"], list) or not 1 <= len(raw["axes"]) <= 4:
        raise ValueError("discovery requires 1 to 4 axes")
    axes = tuple(_axis(row, base) for row in raw["axes"])
    # Check resolved slots to catch both repeated paths and YAML aliases.
    slots = set()
    for axis in axes:
        for param in axis.paths:
            parent, key = _slot(base, param)
            slots.add((id(parent), key))
    if len({axis.name for axis in axes}) != len(axes) or len(slots) != sum(
        len(axis.paths) for axis in axes
    ):
        raise ValueError("axis names and parameter slots must be distinct")
    worlds = math.prod(len(axis.levels) for axis in axes)
    top = _integer(raw["top"], 1, min(8, worlds - 1), "top")
    if worlds * len(search) + top * (len(axes) + 1) * len(heldout) > 160:
        raise ValueError("discovery plan exceeds the 160-run budget")
    return Plan(base, (components[0], components[1]), split, search, heldout, top, axes)


def _ratio(part: float, total: float) -> float:
    return part / total if total else 0.0


def describe(samples: tuple[Sample, ...]) -> tuple[tuple[float, ...], dict[str, int]]:
    """Measure trajectory features and annotate distinct, sustained events."""
    horizon = samples[-1].tick
    early = [row for row in samples if row.tick <= horizon // 2 and row.occupied]
    late = [row for row in samples if row.tick >= 3 * horizon / 4]
    living = [row for row in samples if row.occupied]
    events = {}
    if living and samples[0].occupied and samples[0].share <= 0.05:
        for before, after in itertools.pairwise(samples):
            if before.occupied and after.occupied and min(before.share, after.share) >= 0.25:
                events["rare_recovery"] = after.tick
                break
    if all(row.occupied for row in late) and (
        min(row.contrast for row in late) >= 0.25 or max(row.contrast for row in late) <= -0.25
    ):
        final_sign = 1 if late[-1].contrast > 0 else -1
        events["spatial_sorting"] = late[0].tick
        for before, after in itertools.pairwise(samples):
            if (
                after.tick <= horizon // 2
                and before.occupied
                and after.occupied
                and max(final_sign * before.contrast, final_sign * after.contrast) <= -0.25
            ):
                events["spatial_reversal"] = after.tick
                break
    descriptor = (
        (1 + min((row.contrast for row in early), default=0.0)) / 2,
        (1 + max((row.contrast for row in early), default=0.0)) / 2,
        (1 + mean(row.contrast if row.occupied else 0.0 for row in late)) / 2,
        max((row.share for row in living), default=0.0),
        events.get("rare_recovery", horizon) / horizon,
        mean(row.share if row.occupied else 0.0 for row in late),
    )
    return descriptor, events


def observe(recording: Recording, components: tuple[str, str], split: int) -> Observation:
    if not recording.chemistry or recording.status != "completed":
        raise ValueError("discovery requires a completed reactor recording")
    samples = []
    floor = 0.0
    for index in range(len(recording.snapshots)):
        frame = recording.load_frame(index)
        a, b = (frame.layers[f"Компонент {name}"] for name in components)
        left_b, right_b = float(b[:, :split].sum()), float(b[:, split:].sum())
        left = float(a[:, :split].sum()) + left_b
        right = float(a[:, split:].sum()) + right_b
        total = left + right
        if index == 0:
            floor = max(1e-12, 0.01 * total)
        samples.append(
            Sample(
                frame.tick,
                total,
                _ratio(left_b + right_b, total),
                _ratio(right_b, right) - _ratio(left_b, left),
                min(left, right) >= floor / 2,
            )
        )
    series = tuple(samples)
    descriptor, events = describe(series)
    summary = json.loads((recording.directory / "summary.json").read_text(encoding="utf-8"))
    return Observation(series, descriptor, events, str(summary["state_digest"]))


def rank(
    descriptors: dict[str, tuple[float, ...]], reference: str, top: int
) -> list[tuple[str, float]]:
    """Greedily add worlds far from their three nearest archive neighbours."""
    archive = [descriptors[reference]]
    remaining = set(descriptors) - {reference}
    selected = []
    for _ in range(top):
        scores = {
            name: mean(sorted(math.dist(descriptors[name], item) for item in archive)[:3])
            for name in remaining
        }
        name = min(scores, key=lambda key: (-scores[key], key))
        archive.append(descriptors[name])
        selected.append((name, scores[name]))
        remaining.remove(name)
    return selected


def _case_id(levels: Sequence[str]) -> str:
    return "-".join(levels)


def _run(output: Path, plan: Plan, case: tuple[str, ...], seed: int) -> Observation:
    name = _case_id(case)
    path = output / "runs" / name / f"seed-{seed}"
    config = output / "configs" / name / f"seed-{seed}.yaml"
    run_reactor(config, path)
    return observe(Recording(path), plan.components, plan.split)


def _grid(plan: Plan) -> dict[tuple[str, ...], str]:
    # JSON round-trip copies each YAML path independently of input aliases.
    base = json.dumps(plan.base, allow_nan=False)
    configs = {}
    for case in itertools.product(*(sorted(axis.levels) for axis in plan.axes)):
        raw = json.loads(base)
        for axis, level in zip(plan.axes, case, strict=True):
            for path, value in zip(axis.paths, axis.levels[level], strict=True):
                parent, key = _slot(raw, path)
                parent[key] = value
        resolved = yaml.safe_dump(raw, sort_keys=False)
        parse_reactor_config(resolved)
        configs[case] = resolved
    return configs


def _execute(
    output: Path,
    plan: Plan,
    configs: dict[tuple[str, ...], str],
    cases: Sequence[tuple[str, ...]],
    seeds: tuple[int, ...],
    pool: ThreadPoolExecutor,
) -> dict[tuple[str, ...], dict[int, Observation]]:
    pending = {}
    for case in cases:
        folder = output / "configs" / _case_id(case)
        folder.mkdir(parents=True, exist_ok=True)
        results = {}
        for seed in seeds:
            raw = parse_yaml_mapping(configs[case])
            raw["seed"] = seed
            config = folder / f"seed-{seed}.yaml"
            config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
            results[seed] = pool.submit(_run, output, plan, case, seed)
        pending[case] = results
    return {
        case: {seed: item.result() for seed, item in runs.items()} for case, runs in pending.items()
    }


def _ablate(plan: Plan, case: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    return {
        axis.name: (*case[:i], axis.reference, *case[i + 1 :])
        for i, axis in enumerate(plan.axes)
        if case[i] != axis.reference
    }


def _hypotheses(
    plan: Plan,
    selected: Sequence[tuple[str, ...]],
    search: dict[tuple[str, ...], dict[int, Observation]],
    heldout: dict[tuple[str, ...], dict[int, Observation]],
) -> list[dict[str, Any]]:
    hypotheses = []
    for case in selected:
        for event in EVENTS:
            if not all(event in observation.events for observation in search[case].values()):
                continue
            for axis, control in _ablate(plan, case).items():
                pairs = {
                    seed: [
                        heldout[case][seed].events.get(event),
                        heldout[control][seed].events.get(event),
                    ]
                    for seed in plan.heldout_seeds
                }
                supported = all(on is not None and off is None for on, off in pairs.values())
                hypotheses.append(
                    {
                        "world": _case_id(case),
                        "event": event,
                        "axis": axis,
                        "control": _case_id(control),
                        "prediction": "event persists on new seeds and is absent under ablation",
                        "heldout_ticks": pairs,
                        "supported": supported,
                    }
                )
    return hypotheses


def _event_coverage(
    search: dict[str, dict[int, Observation]], reference: str, selected: Sequence[str]
) -> list[dict[str, Any]]:
    replicated = {
        case: {event for event in EVENTS if all(event in run.events for run in runs.values())}
        for case, runs in search.items()
    }
    candidates = [events for case, events in replicated.items() if case != reference]
    covered = replicated[reference].copy()
    rows = []
    for budget, name in enumerate(selected, start=1):
        covered.update(replicated[name])
        expectation = float(len(replicated[reference]))
        for event in EVENTS:
            if event not in replicated[reference]:
                absent = sum(event not in events for events in candidates)
                expectation += 1 - math.comb(absent, budget) / math.comb(len(candidates), budget)
        rows.append(
            {
                "additional_worlds": budget,
                "event_types": sorted(covered),
                "expected_types_uniform": expectation,
            }
        )
    return rows


def discover(path: Path, output: Path, *, jobs: int = 1) -> dict[str, Any]:
    """Execute a bounded search followed by matched, out-of-sample ablations."""
    jobs = _integer(jobs, 1, 8, "jobs")
    plan = load_plan(path)
    configs = _grid(plan)
    reference = tuple(axis.reference for axis in plan.axes)
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.yaml").write_bytes(path.read_bytes())
    write_json(output / "base.json", plan.base)
    evidence = provenance()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        search = _execute(output, plan, configs, sorted(configs), plan.search_seeds, pool)
        descriptors = {
            _case_id(case): tuple(
                mean(values)
                for values in zip(*(run.descriptor for run in results.values()), strict=True)
            )
            for case, results in search.items()
        }
        ranking = rank(descriptors, _case_id(reference), plan.top)
        cases = {_case_id(case): case for case in configs}
        selected = tuple(cases[name] for name, _ in ranking)
        controls = {control for case in selected for control in _ablate(plan, case).values()}
        heldout = _execute(
            output, plan, configs, sorted(set(selected) | controls), plan.heldout_seeds, pool
        )
    hypotheses = _hypotheses(plan, selected, search, heldout)
    search_by_name = {_case_id(case): rows for case, rows in search.items()}
    report = {
        "discovery_schema_version": SCHEMA_VERSION,
        "provenance": evidence,
        "components": plan.components,
        "split": plan.split,
        "reference": _case_id(reference),
        "features": FEATURES,
        "axes": [asdict(axis) for axis in plan.axes],
        "descriptors": descriptors,
        "ranking": ranking,
        "event_coverage": _event_coverage(
            search_by_name, _case_id(reference), [name for name, _ in ranking]
        ),
        "hypotheses": hypotheses,
        "search": {
            _case_id(case): {seed: asdict(run) for seed, run in rows.items()}
            for case, rows in search.items()
        },
        "heldout": {
            _case_id(case): {seed: asdict(run) for seed, run in rows.items()}
            for case, rows in heldout.items()
        },
    }
    write_json(output / "report.json", report)
    return {
        "search_runs": sum(len(rows) for rows in search.values()),
        "heldout_runs": sum(len(rows) for rows in heldout.values()),
        "novel_worlds": [name for name, _ in ranking],
        "hypotheses": len(hypotheses),
        "supported_hypotheses": sum(row["supported"] for row in hypotheses),
    }
