"""Presentation metadata shared by reactor artifacts and their readers."""

from __future__ import annotations

import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from genesis.config import ConfigError

ENERGY_LAYER = "Энергия"
Scale = tuple[float, float]


@dataclass(frozen=True)
class LayerDisplay:
    label: str = ""
    unit: str = ""
    description: str = ""


def component_layer(name: str) -> str:
    return f"Компонент {name}"


def parse_layer_display(raw: object) -> LayerDisplay:
    limits = {"label": 48, "unit": 32, "description": 160}
    if not isinstance(raw, dict) or not raw.keys() <= limits.keys():
        raise ConfigError("layer display allows label, unit and description")
    for key, value in raw.items():
        if not isinstance(value, str) or (
            value
            and (len(value) > limits[key] or value != value.strip() or not value.isprintable())
        ):
            raise ConfigError(
                f"layer {key} must be a single line of up to {limits[key]} characters"
            )
    return LayerDisplay(**raw)


def parse_display(raw: object, components: Collection[str]) -> dict[str, LayerDisplay]:
    if not isinstance(raw, dict) or not raw.keys() <= {"energy", "components"}:
        raise ConfigError("display allows energy and components")
    metadata = {}
    if "energy" in raw:
        metadata[ENERGY_LAYER] = parse_layer_display(raw["energy"])
    fields = raw.get("components", {})
    if not isinstance(fields, dict) or not fields.keys() <= set(components):
        raise ConfigError("display.components must refer to configured components")
    metadata.update(
        {component_layer(name): parse_layer_display(row) for name, row in fields.items()}
    )
    return metadata


def update_layer_ranges(
    ranges: dict[str, Scale], fields: Mapping[str, NDArray[np.float64]]
) -> None:
    for name, field in fields.items():
        low, high = float(field.min()), float(field.max())
        if name in ranges:
            previous_low, previous_high = ranges[name]
            low, high = min(low, previous_low), max(high, previous_high)
        ranges[name] = low, high


def parse_layer_ranges(raw: object) -> dict[str, Scale]:
    if not isinstance(raw, dict):
        raise ValueError("Некорректная шкала прогона")
    ranges = {}
    for key, bounds in raw.items():
        if (
            not isinstance(key, str)
            or not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(v) not in (int, float) or not 0 <= v <= sys.float_info.max for v in bounds)
            or bounds[0] > bounds[1]
        ):
            raise ValueError("Некорректный диапазон шкалы прогона")
        ranges[key] = float(bounds[0]), float(bounds[1])
    return ranges
