"""Construct paired variant experiments from the generic reaction rules."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("A", "B")
SLOW = 0.245
FAST = 0.255


def configuration(
    seed: int,
    rates: tuple[float, float],
    mutation: float,
    founder: str = "mixed",
) -> dict[str, Any]:
    raw = yaml.safe_load((ROOT / "configs" / "dividing_spots.yaml").read_text(encoding="utf-8"))
    raw["seed"] = seed
    raw["run"] = {"steps": 3600, "snapshot_interval": 60}
    template = raw["components"].pop("V")
    for label in VARIANTS:
        component = deepcopy(template)
        if founder == "mixed":
            component["initial"] = [0.1225, 0.1275]
        elif label != founder:
            component["initial"] = [0.0, 0.0]
        raw["components"][label] = component
    rules = {}
    for parent, partner, rate in (
        ("A", "A", rates[0]),
        ("A", "B", rates[0]),
        ("B", "A", rates[1]),
        ("B", "B", rates[1]),
    ):
        existing = {parent: 2} if parent == partner else {parent: 1, partner: 1}
        other = "B" if parent == "A" else "A"
        for child, fraction in ((parent, 1 - mutation), (other, mutation)):
            if not fraction:
                continue
            products = existing.copy()
            products[child] = products.get(child, 0) + 1
            rules[f"birth_{parent}{partner}_{child}"] = {
                "reactants": {"U": 1, **existing},
                "products": products,
                "kinetics": "mass_action",
                "rate": rate * fraction,
            }
    raw["reactions"] = rules
    return raw
