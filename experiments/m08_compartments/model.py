"""Matched configurations and topology observation for the M08 assay."""

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from genesis.chemistry.config import Region
from genesis.core.topology import Mask

BASE = Path(__file__).resolve().parents[2] / "configs" / "compartment.yaml"
SEEDS = (88101, 88102, 88103, 88104, 88105, 88106)
MODES = ("sealed", "transparent", "gap", "no_assembly", "uniform")
CENTER = (24, 24)
THRESHOLDS = (0.35, 0.50, 0.75)
LATE = 300
STEPS = 600
INTERVAL = 10


def configuration(seed: int, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown M08 mode: {mode}")
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["seed"] = seed
    c = raw["components"]
    if mode == "transparent":
        c["P"]["diffusion_barrier"]["strength"] = 0
    elif mode == "gap":
        c["G"]["initial"] = [10, 10]
    elif mode == "no_assembly":
        raw["reactions"]["assemble"]["rate"] = 0
    elif mode == "uniform":
        h, w = raw["world"]["height"], raw["world"]["width"]
        region = Region(**c["A"]["initial_region"])
        area_fraction = float(region.ellipse_mask().sum()) / (h * w)
        c["A"]["initial"] = [q * area_fraction for q in c["A"]["initial"]]
        c["B"]["initial"] = [1 - area_fraction] * 2
        for name, target in (("A", area_fraction), ("B", 1 - area_fraction)):
            c[name].pop("initial_region")
            c[name].pop("outside", None)
            rate = c[name]["reservoir"]["rate"]
            c[name]["reservoir"] = {"rate": rate, "target": target}
    return raw


def enclosed_center(wall: Mask, center: tuple[int, int]) -> Mask:
    """Return the centre's four-connected interior if it cannot reach any outer edge."""
    h, w = wall.shape
    interior = np.zeros_like(wall)
    if wall[center]:
        return interior
    frontier = deque([center])
    interior[center] = True
    while frontier:
        y, x = frontier.popleft()
        if y in (0, h - 1) or x in (0, w - 1):
            return np.zeros_like(wall)
        for cell in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if not wall[cell] and not interior[cell]:
                interior[cell] = True
                frontier.append(cell)
    return interior
