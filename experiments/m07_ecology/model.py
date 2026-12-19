"""Symmetric abstract reaction network with a resource-affinity trade-off."""

from __future__ import annotations

from typing import Any

WIDTH, HEIGHT = 48, 24
STEPS, INTERVAL = 1200, 40
SEEDS = (87101, 87102, 87103, 87104, 87105, 87106)
MODES = ("mosaic", "swapped", "uniform", "equal", "rare_a", "rare_b")


def configuration(seed: int, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown experiment mode: {mode}")
    base = {"composition": {"q": 1}, "energy": 1}
    components = {}
    for resource, x in (("U", 0), ("W", WIDTH // 2)):
        reservoir: dict[str, Any] = {"target": 0.5, "rate": 0.08}
        if mode != "uniform":
            reservoir.update(
                target=0.8,
                outside_target=0.2,
                region={"x": x, "y": 0, "width": WIDTH // 2, "height": HEIGHT},
            )
        components[resource] = {
            **base,
            "diffusion": 0.12,
            "initial": [0.5, 0.5],
            "reservoir": reservoir,
        }
    for variant in ("A", "B"):
        rare_mode = "rare_a" if variant == "A" else "rare_b"
        frequency = 0.01 if mode == rare_mode else 0.99 if mode.startswith("rare") else 0.5
        components[variant] = {
            **base,
            "diffusion": 0.04,
            "initial": [0.038 * frequency, 0.042 * frequency],
            "reservoir": {"target": 0, "rate": 0.06},
        }
    rates = (0.32, 0.06)
    if mode == "swapped":
        rates = rates[::-1]
    elif mode == "equal":
        rates = (0.19, 0.19)
    reactions = {}
    for resource, pair in (("U", rates), ("W", rates[::-1])):
        for variant, rate in zip(("A", "B"), pair, strict=True):
            reactions[f"use_{resource}_{variant}"] = {
                "reactants": {resource: 1, variant: 1},
                "products": {variant: 2},
                "rate": rate,
                "kinetics": "mass_action",
            }
    return {
        "chemistry_config_version": 4,
        "seed": seed,
        "world": {"width": WIDTH, "height": HEIGHT, "boundary": "closed"},
        "run": {"steps": STEPS, "snapshot_interval": INTERVAL},
        "energy": {"initial": [0, 0], "diffusion": 0, "source": 0, "decay": 0},
        "components": components,
        "reactions": reactions,
    }
