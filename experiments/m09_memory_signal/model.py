"""Matched configurations for a local memory and signalling assay."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "memory_signal.yaml"
SEEDS = (89101, 89102, 89103, 89104, 89105, 89106)
MODES = (
    "active",
    "no_pulse",
    "weak_pulse",
    "no_feedback",
    "no_emission",
    "no_transport",
    "no_sensor",
)
SENDER = (slice(5, 12), slice(10, 15))
RECEIVERS = tuple((slice(5, 12), slice(x, x + 5)) for x in (23, 35, 45))
DISTANCES = (9, 21, 31)  # Nearest receiver column minus last sender column.
STEPS = 1200
INTERVAL = 10
LATE = 800
RESPONSE = 0.10
TRIGGER_CLEAR = 1e-8
BALANCE = 1e-8


def configuration(seed: int, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown M09 mode: {mode}")
    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["seed"] = seed
    c, r = raw["components"], raw["reactions"]
    if mode in ("no_pulse", "weak_pulse"):
        total = c["T"]["initial"][0]
        pulse = 0 if mode == "no_pulse" else 0.08
        c["T"]["initial"] = [pulse, pulse]
        c["D"]["initial"] = [total - pulse, total - pulse]
    elif mode == "no_transport":
        c["S"]["diffusion"] = 0
    else:
        disabled = {"no_feedback": "feedback", "no_emission": "emit", "no_sensor": "sense"}
        if mode in disabled:
            r[disabled[mode]]["rate"] = 0
    return raw
