"""Strict, self-contained configuration for the abstract lattice reactor."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from genesis.config import ConfigError, parse_yaml_mapping

from . import CONFIG_VERSION


@dataclass(frozen=True)
class Component:
    name: str
    composition: tuple[tuple[str, int], ...]
    energy: float
    diffusion: float
    initial: tuple[float, float]


@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: tuple[tuple[str, int], ...]
    products: tuple[tuple[str, int], ...]
    rate: float


@dataclass(frozen=True)
class ReactorConfig:
    seed: int
    width: int
    height: int
    boundary: str
    steps: int
    snapshot_interval: int
    energy_initial: tuple[float, float]
    energy_diffusion: float
    energy_source: float
    energy_decay: float
    components: tuple[Component, ...]
    reactions: tuple[Reaction, ...]
    chemistry_config_version: int = CONFIG_VERSION


def _object(raw: object, keys: str, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != set(keys.split()):
        raise ConfigError(f"{label} must contain exactly: {keys}")
    return raw


def _integer(raw: object, low: int, high: int, label: str) -> int:
    if type(raw) is not int or not low <= raw <= high:
        raise ConfigError(f"{label} must be an integer in [{low}, {high}]")
    return raw


def _number(raw: object, high: float, label: str) -> float:
    if (
        not isinstance(raw, int | float)
        or isinstance(raw, bool)
        or not 0 <= raw <= high
        or not math.isfinite(raw)
    ):
        raise ConfigError(f"{label} must be a finite number in [0, {high}]")
    return float(raw)


def _range(raw: object, label: str) -> tuple[float, float]:
    if not isinstance(raw, list | tuple) or len(raw) != 2:
        raise ConfigError(f"{label} must be [min, max]")
    low, high = (_number(value, 1_000.0, label) for value in raw)
    if low > high:
        raise ConfigError(f"{label}: min exceeds max")
    return low, high


def _name(raw: object) -> str:
    if not isinstance(raw, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", raw):
        raise ConfigError("component, basis and reaction names must be ASCII identifiers")
    return raw


def _terms(raw: object, label: str) -> tuple[tuple[str, int], ...]:
    if not isinstance(raw, dict) or not 1 <= len(raw) <= 16:
        raise ConfigError(f"{label} must be a nonempty mapping of up to 16 terms")
    return tuple(sorted((_name(key), _integer(value, 1, 16, label)) for key, value in raw.items()))


def _component(name: str, raw: object) -> Component:
    row = _object(raw, "composition energy diffusion initial", name)
    return Component(
        name,
        _terms(row["composition"], name),
        _number(row["energy"], 1_000.0, f"{name}.energy"),
        _number(row["diffusion"], 0.25, f"{name}.diffusion"),
        _range(row["initial"], f"{name}.initial"),
    )


def _reaction(name: str, raw: object) -> Reaction:
    row = _object(raw, "reactants products rate", name)
    return Reaction(
        name,
        _terms(row["reactants"], name),
        _terms(row["products"], name),
        _number(row["rate"], 1.0, f"{name}.rate"),
    )


def _named_rows(raw: object, label: str, limit: int, *, empty: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict) or not int(not empty) <= len(raw) <= limit:
        raise ConfigError(f"{label} requires {'0' if empty else '1'} to {limit} entries")
    return {_name(key): value for key, value in sorted(raw.items())}


def _composition(
    terms: tuple[tuple[str, int], ...], components: dict[str, Component]
) -> dict[str, int]:
    totals: dict[str, int] = {}
    for name, coefficient in terms:
        if name not in components:
            raise ConfigError(f"Unknown reaction component: {name}")
        for basis, amount in components[name].composition:
            totals[basis] = totals.get(basis, 0) + coefficient * amount
    return totals


def parse_reactor_config(text: str) -> ReactorConfig:
    root = _object(
        parse_yaml_mapping(text),
        "chemistry_config_version seed world run energy components reactions",
        "chemistry",
    )
    _integer(root["chemistry_config_version"], CONFIG_VERSION, CONFIG_VERSION, "version")
    world = _object(root["world"], "width height boundary", "world")
    run = _object(root["run"], "steps snapshot_interval", "run")
    energy = _object(root["energy"], "initial diffusion source decay", "energy")
    width = _integer(world["width"], 1, 512, "width")
    height = _integer(world["height"], 1, 512, "height")
    boundary = world["boundary"]
    if boundary not in ("closed", "periodic"):
        raise ConfigError("world.boundary must be closed or periodic")
    components = {
        name: _component(name, row)
        for name, row in _named_rows(root["components"], "components", 16).items()
    }
    reactions = tuple(
        _reaction(name, row)
        for name, row in _named_rows(root["reactions"], "reactions", 32, empty=True).items()
    )
    if width * height * (len(components) + len(reactions)) > 2_000_000:
        raise ConfigError("grid-channel budget exceeds 2000000")
    for reaction in reactions:
        if reaction.reactants == reaction.products:
            raise ConfigError(f"{reaction.name} must change at least one component")
        if _composition(reaction.reactants, components) != _composition(
            reaction.products, components
        ):
            raise ConfigError(f"{reaction.name} does not conserve composition")
    steps = _integer(run["steps"], 0, 100_000, "steps")
    interval = _integer(run["snapshot_interval"], 0, 100_000, "snapshot_interval")
    return ReactorConfig(
        _integer(root["seed"], 0, 2**64 - 1, "seed"),
        width,
        height,
        boundary,
        steps,
        interval,
        _range(energy["initial"], "energy.initial"),
        _number(energy["diffusion"], 0.25, "energy.diffusion"),
        _number(energy["source"], 1_000.0, "energy.source"),
        _number(energy["decay"], 1.0, "energy.decay"),
        tuple(components.values()),
        reactions,
    )
