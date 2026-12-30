"""Matched starting fields and supply geometries for the M13-1 assay."""

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from genesis.chemistry.config import Region, parse_reactor_config
from genesis.chemistry.reactor import InitialFields, Reactor
from genesis.core.topology import FloatField

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "dividing_enclosures.yaml"
SEEDS = (93101, 93102, 93103)
STARTS = ("seeded", "scattered", "fluctuations", "uniform", "absent")
GEOMETRIES = ("strong", "weak", "uniform")
STEPS, INTERVAL = 1600, 40
SIZE = 72
MASS = 128.0
DOMAIN = {"x": 18, "y": 18, "width": 36, "height": 36, "shape": "ellipse"}


def configuration(seed: int, geometry: str) -> dict[str, Any]:
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["seed"] = seed
    raw["run"].update(steps=STEPS, snapshot_interval=INTERVAL)
    raw["components"].pop("P")
    raw["display"]["components"].pop("P")
    for name in ("U", "V"):
        row = raw["components"][name]
        del row["initial_region"]
        row.pop("outside", None)
        row["initial"] = [8, 8] if name == "U" else [0, 0]
    contrast = {"strong": 0.40, "weak": 0.20, "uniform": 0.0}[geometry]
    if contrast:
        inside = int(Region(18, 18, 36, 36, "ellipse").ellipse_mask().sum())
        raw["components"]["A"]["reservoir"].update(
            target=1.0 + contrast,
            outside_target=1.0 - contrast * inside / (SIZE * SIZE - inside),
            region=DOMAIN.copy(),
        )
    return raw


def starting_pattern(seed: int, start: str) -> FloatField:
    rng = np.random.default_rng(seed)
    field = np.zeros((SIZE, SIZE), dtype=np.float64)
    if start == "seeded":
        field[32:40, 32:40] = 2
    elif start == "scattered":
        field.flat[rng.choice(field.size, 64, replace=False)] = 2
    elif start == "fluctuations":
        centers: list[tuple[int, int]] = []
        candidates = [(y, x) for y in range(10, 62) for x in range(10, 62)]
        for index in rng.permutation(len(candidates)):
            y, x = candidates[int(index)]
            if all((y - cy) ** 2 + (x - cx) ** 2 >= 16**2 for cy, cx in centers):
                centers.append((y, x))
                if len(centers) == 3:
                    break
        if len(centers) != 3:
            raise RuntimeError("Could not place three separated fluctuations")
        yy, xx = np.indices(field.shape)
        for y, x in centers:
            field += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8.0)
        field *= MASS / field.sum()
    elif start == "uniform":
        field.fill(MASS / field.size)
    elif start != "absent":
        raise ValueError(f"Unknown starting condition: {start}")
    return field


def initial_fields(seed: int, start: str) -> InitialFields:
    config = parse_reactor_config(yaml.safe_dump(configuration(seed, "uniform")))
    reactor = Reactor(config)
    pattern = starting_pattern(seed, start)
    reactor.quantities[reactor.component_names.index("V")] = pattern
    reactor.quantities[reactor.component_names.index("U")] -= pattern
    return InitialFields(reactor.component_names, reactor.quantities, reactor.energy)
