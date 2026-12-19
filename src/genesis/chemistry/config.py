"""Strict, self-contained configuration for the abstract lattice reactor."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from genesis.config import ConfigError, parse_yaml_mapping
from genesis.core.topology import Mask

from . import (
    CONFIG_VERSION,
    PERMEABILITY_RULESET,
    REGIONAL_RESERVOIR_RULESET,
    RESERVOIR_RULESET,
    RULESET,
    SPATIAL_RULESET,
)
from .display import LayerDisplay, parse_display


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    width: int
    height: int
    shape: str = "rectangle"

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.y, self.y + self.height), slice(self.x, self.x + self.width)

    def ellipse_mask(self) -> Mask:
        y = (2 * np.arange(self.height) + 1 - self.height) / self.height
        x = (2 * np.arange(self.width) + 1 - self.width) / self.width
        return y[:, None] ** 2 + x**2 <= 1


@dataclass(frozen=True)
class DiffusionBarrier:
    component: str
    strength: float


@dataclass(frozen=True)
class Component:
    name: str
    composition: tuple[tuple[str, int], ...]
    energy: float
    diffusion: float
    initial: tuple[float, float]
    initial_region: Region | None = None
    outside: float = 0.0
    reservoir_target: float = 0.0
    reservoir_rate: float = 0.0
    reservoir_region: Region | None = None
    reservoir_outside_target: float = 0.0
    diffusion_barrier: DiffusionBarrier | None = None


@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: tuple[tuple[str, int], ...]
    products: tuple[tuple[str, int], ...]
    rate: float
    mass_action: bool = False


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
    chemistry_config_version: int = 1
    energy_source_region: Region | None = None
    energy_source_until: int | None = None
    display: dict[str, LayerDisplay] = field(default_factory=dict)

    @property
    def ruleset(self) -> str:
        return (
            RULESET,
            SPATIAL_RULESET,
            RESERVOIR_RULESET,
            REGIONAL_RESERVOIR_RULESET,
            PERMEABILITY_RULESET,
        )[self.chemistry_config_version - 1]


def _object(raw: object, keys: str, label: str, optional: str = "") -> dict[str, Any]:
    required = set(keys.split())
    if not isinstance(raw, dict) or not required <= set(raw) <= required | set(optional.split()):
        extra = f" with optional: {optional}" if optional else ""
        raise ConfigError(f"{label} requires: {keys}{extra}")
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


def _region(raw: object, width: int, height: int, label: str, *, v5: bool = False) -> Region:
    fields = _object(raw, "x y width height", label, "shape" if v5 else "")
    x = _integer(fields["x"], 0, width - 1, f"{label}.x")
    y = _integer(fields["y"], 0, height - 1, f"{label}.y")
    shape = fields.get("shape", "rectangle")
    if shape not in ("rectangle", "ellipse"):
        raise ConfigError(f"{label}.shape must be rectangle or ellipse")
    return Region(
        x,
        y,
        _integer(fields["width"], 1, width - x, f"{label}.width"),
        _integer(fields["height"], 1, height - y, f"{label}.height"),
        shape,
    )


def _component(name: str, raw: object, version: int, width: int, height: int) -> Component:
    optional = (
        "",
        "initial_region",
        "initial_region outside reservoir",
        "initial_region outside reservoir",
        "initial_region outside reservoir diffusion_barrier",
    )[version - 1]
    row = _object(raw, "composition energy diffusion initial", name, optional)
    if "outside" in row and "initial_region" not in row:
        raise ConfigError(f"{name}.outside requires initial_region")
    reservoir = (
        _object(
            row["reservoir"],
            "target rate",
            f"{name}.reservoir",
            "region outside_target" if version >= 4 else "",
        )
        if "reservoir" in row
        else {}
    )
    if ("region" in reservoir) != ("outside_target" in reservoir):
        raise ConfigError(f"{name}.reservoir requires region and outside_target together")
    barrier = None
    if "diffusion_barrier" in row:
        label = f"{name}.diffusion_barrier"
        fields = _object(row["diffusion_barrier"], "component strength", label)
        barrier = DiffusionBarrier(
            _name(fields["component"]),
            _number(fields["strength"], 1_000.0, f"{label}.strength"),
        )
    return Component(
        name,
        _terms(row["composition"], name),
        _number(row["energy"], 1_000.0, f"{name}.energy"),
        _number(row["diffusion"], 0.25, f"{name}.diffusion"),
        _range(row["initial"], f"{name}.initial"),
        _region(row["initial_region"], width, height, f"{name}.initial_region", v5=version >= 5)
        if "initial_region" in row
        else None,
        _number(row.get("outside", 0), 1_000.0, f"{name}.outside"),
        _number(reservoir.get("target", 0), 1_000.0, f"{name}.reservoir.target"),
        _number(reservoir.get("rate", 0), 1.0, f"{name}.reservoir.rate"),
        _region(reservoir["region"], width, height, f"{name}.reservoir.region", v5=version >= 5)
        if "region" in reservoir
        else None,
        _number(reservoir.get("outside_target", 0), 1_000.0, f"{name}.reservoir.outside_target"),
        barrier,
    )


def _reaction(name: str, raw: object, version: int) -> Reaction:
    row = _object(raw, "reactants products rate", name, "kinetics" if version >= 3 else "")
    kinetics = row.get("kinetics", "fraction")
    if kinetics not in ("fraction", "mass_action"):
        raise ConfigError(f"{name}.kinetics must be fraction or mass_action")
    terms = _terms(row["reactants"], name)
    if kinetics == "mass_action" and sum(count for _, count in terms) > 4:
        raise ConfigError(f"{name} mass-action order must be at most four")
    return Reaction(
        name,
        terms,
        _terms(row["products"], name),
        _number(row["rate"], 1.0, f"{name}.rate"),
        kinetics == "mass_action",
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
        "display",
    )
    version = _integer(root["chemistry_config_version"], 1, CONFIG_VERSION, "version")
    world = _object(root["world"], "width height boundary", "world")
    run = _object(root["run"], "steps snapshot_interval", "run")
    energy = _object(
        root["energy"],
        "initial diffusion source decay",
        "energy",
        "source_region source_until" if version >= 2 else "",
    )
    width = _integer(world["width"], 1, 512, "width")
    height = _integer(world["height"], 1, 512, "height")
    boundary = world["boundary"]
    if boundary not in ("closed", "periodic"):
        raise ConfigError("world.boundary must be closed or periodic")
    components = {
        name: _component(name, row, version, width, height)
        for name, row in _named_rows(root["components"], "components", 16).items()
    }
    for component in components.values():
        barrier = component.diffusion_barrier
        if barrier is not None and barrier.component not in components:
            raise ConfigError(f"Unknown diffusion barrier component: {barrier.component}")
    reactions = tuple(
        _reaction(name, row, version)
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
        version,
        _region(energy["source_region"], width, height, "energy.source_region")
        if "source_region" in energy
        else None,
        _integer(energy["source_until"], 0, 100_000, "energy.source_until")
        if "source_until" in energy
        else None,
        parse_display(root.get("display", {}), components),
    )
