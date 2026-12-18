"""Strict, immutable, versioned configuration; reject typos rather than silently defaulting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args, get_origin, get_type_hints

import numpy as np
import yaml

from genesis import CONFIG_SCHEMA_VERSION


class ConfigError(ValueError):
    """Invalid or unsupported experiment configuration."""


@dataclass(frozen=True)
class WorldConfig:
    width: int = 96
    height: int = 64
    boundary: Literal["closed", "periodic"] = "closed"

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1 or self.width * self.height > 4_194_304:
            raise ConfigError("world: dimensions must be positive; at most 4194304 cells")


@dataclass(frozen=True)
class TerrainConfig:
    kind: Literal["uniform", "archipelago"] = "archipelago"
    islands: int = 6
    radius: float = 0.15
    sea_level: float = 0.30
    noise: float = 0.06

    def __post_init__(self) -> None:
        if not 1 <= self.islands <= 128:
            raise ConfigError("terrain.islands must be in [1,128]")
        if not 0 < self.radius <= 1 or not 0 <= self.sea_level < 1 or not 0 <= self.noise <= 1:
            raise ConfigError("terrain: radius in (0,1], sea_level in [0,1), noise in [0,1]")


@dataclass(frozen=True)
class ConditionsConfig:
    equator_temperature: float = 25.0
    polar_drop: float = 20.0
    elevation_drop: float = 10.0
    humidity_min: float = 0.2
    humidity_max: float = 1.0
    light_min: float = 0.3
    light_max: float = 1.0

    def __post_init__(self) -> None:
        if self.polar_drop < 0 or self.elevation_drop < 0:
            raise ConfigError("conditions: temperature drops must be nonnegative")
        for name in ("humidity", "light"):
            if not 0 <= getattr(self, f"{name}_min") <= getattr(self, f"{name}_max") <= 1:
                raise ConfigError(f"conditions: 0 <= {name}_min <= {name}_max <= 1 required")


@dataclass(frozen=True)
class ResourceConfig:
    initial_min: float = 0.5
    initial_max: float = 1.5
    source_rate: float = 0.01
    diffusion: float = 0.10
    decay: float = 0.002

    def __post_init__(self) -> None:
        if not 0 <= self.initial_min <= self.initial_max or self.source_rate < 0:
            raise ConfigError("resource: initial bounds and source_rate must be nonnegative")
        if not 0 <= self.diffusion <= 0.25 or not 0 <= self.decay <= 1:
            raise ConfigError("resource: diffusion in [0,0.25], decay in [0,1] required")


@dataclass(frozen=True)
class AgentConfig:
    initial_count: int = 0
    max_population: int = 4096
    initial_energy: float = 5.0
    basal_cost: float = 0.02
    move_cost: float = 0.03
    intake_rate: float = 0.4
    assimilation_efficiency: float = 0.8
    reproduction_threshold: float = 12.0
    offspring_energy: float = 4.0
    reproduction_cost: float = 0.2
    max_age: int = 400
    death_recycle_fraction: float = 0.5

    def __post_init__(self) -> None:
        if not 0 <= self.initial_count <= self.max_population <= 250_000:
            raise ConfigError("agents: require 0 <= initial_count <= max_population <= 250000")
        if not 1 <= self.max_age <= np.iinfo(np.uint32).max:
            raise ConfigError("agents.max_age must fit uint32 and be >= 1")
        nonnegative = (
            self.initial_energy,
            self.basal_cost,
            self.move_cost,
            self.intake_rate,
            self.reproduction_threshold,
            self.offspring_energy,
            self.reproduction_cost,
        )
        if any(not math.isfinite(value) or value < 0 for value in nonnegative):
            raise ConfigError("agents: energies, rates and action costs must be nonnegative")
        if self.initial_count and self.initial_energy == 0:
            raise ConfigError("agents.initial_energy must be positive when agents are configured")
        if not math.isfinite(self.assimilation_efficiency) or not (
            0 <= self.assimilation_efficiency <= 1
        ):
            raise ConfigError("agents.assimilation_efficiency must be in [0,1]")
        if not math.isfinite(self.death_recycle_fraction) or not (
            0 <= self.death_recycle_fraction <= 1
        ):
            raise ConfigError("agents.death_recycle_fraction must be in [0,1]")
        if self.reproduction_threshold < self.offspring_energy + self.reproduction_cost:
            raise ConfigError(
                "agents.reproduction_threshold must cover offspring_energy + reproduction_cost"
            )


@dataclass(frozen=True)
class EvolutionConfig:
    initial_mean: float = 0.5
    initial_std: float = 0.05
    mutation_rate: float = 0.05
    mutation_sigma: float = 0.08
    sensing_cost: float = 0.005
    efficiency_cost: float = 0.01

    def __post_init__(self) -> None:
        unit_values = (self.initial_mean, self.initial_std, self.mutation_rate)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in unit_values):
            raise ConfigError("evolution: initial_mean/std and mutation_rate must be in [0,1]")
        costs = (self.mutation_sigma, self.sensing_cost, self.efficiency_cost)
        if any(not math.isfinite(value) or value < 0 or value > 1e6 for value in costs):
            raise ConfigError("evolution: mutation sigma and trait costs must be finite in [0,1e6]")


@dataclass(frozen=True)
class RunConfig:
    steps: int = 200
    metrics_interval: int = 10
    checkpoint_interval: int = 0

    def __post_init__(self) -> None:
        values = (self.steps, self.metrics_interval, self.checkpoint_interval)
        if any(type(value) is not int for value in values):
            raise ConfigError("run controls must be integers")
        if self.steps < 0 or self.metrics_interval < 1 or self.checkpoint_interval < 0:
            raise ConfigError(
                "run: steps >= 0, metrics_interval >= 1 and checkpoint_interval >= 0 required"
            )


@dataclass(frozen=True)
class Config:
    schema_version: int = CONFIG_SCHEMA_VERSION
    seed: int = 42
    world: WorldConfig = field(default_factory=WorldConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    conditions: ConditionsConfig = field(default_factory=ConditionsConfig)
    resource: ResourceConfig = field(default_factory=ResourceConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def __post_init__(self) -> None:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(f"Unsupported config schema_version: {self.schema_version}")
        if not 0 <= self.seed < 2**64:
            raise ConfigError("seed must be in [0,2**64)")
        # These are intentionally generous numerical guards, not biological constraints.
        values = (
            *asdict(self.conditions).values(),
            *asdict(self.resource).values(),
            *asdict(self.agents).values(),
            *asdict(self.evolution).values(),
        )
        if any(not math.isfinite(v) or abs(v) > 1e12 for v in values):
            raise ConfigError("numeric configuration must be finite with magnitude <= 1e12")


class _Loader(yaml.SafeLoader):
    pass


def _mapping(loader: _Loader, node: yaml.MappingNode) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ConfigError("YAML keys must be strings")
        if key in result:
            raise ConfigError(f"Duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)
T = TypeVar("T")


def _decode(cls: type[T], raw: Any, path: str) -> T:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping")
    hints = get_type_hints(cls)
    extra = set(raw) - set(hints)
    if extra:
        raise ConfigError(f"{path}: unknown keys: {', '.join(sorted(map(str, extra)))}")
    values: dict[str, Any] = {}
    for item in fields(cls):  # type: ignore[arg-type]
        if item.name not in raw:
            continue
        value, kind = raw[item.name], hints[item.name]
        label = f"{path}.{item.name}"
        if isinstance(kind, type) and is_dataclass(kind):
            values[item.name] = _decode(kind, value, label)
            continue
        if get_origin(kind) is Literal:
            if value not in get_args(kind) or not isinstance(value, str):
                raise ConfigError(f"{label} must be one of {get_args(kind)}")
        elif kind is int:
            if type(value) is not int:
                raise ConfigError(f"{label} must be an integer")
        elif kind is float:
            if type(value) not in (int, float):
                raise ConfigError(f"{label} must be a finite number")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ConfigError(f"{label} is too large") from exc
            if not math.isfinite(value):
                raise ConfigError(f"{label} must be a finite number")
        values[item.name] = value
    return cls(**values)


def parse_yaml_mapping(text: str) -> dict[str, Any]:
    if len(text.encode("utf-8")) > 1_048_576:
        raise ConfigError("Config exceeds 1 MiB")
    try:
        raw = yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a mapping")
    return raw


def parse_config(text: str) -> Config:
    raw = parse_yaml_mapping(text)
    if "schema_version" not in raw:
        raise ConfigError("Explicit schema_version is required")
    return _decode(Config, raw, "config")


def load_config(path: Path) -> Config:
    return parse_config(path.read_text(encoding="utf-8"))


def dump_config(config: Config) -> str:
    return yaml.safe_dump(asdict(config), sort_keys=False)
