"""Reversible binding and paired spatial patterns for M13-2."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from genesis.chemistry.reactor import InitialFields, Reactor
from genesis.core.topology import Mask
from genesis.viewer.recording import Frame
from genesis.viewer.structures import segment

from ..m12_dividing_enclosures.observe import SPOT_THRESHOLD, WALL_THRESHOLD, interiors
from ..m12_enclosure_transfer.transfer import _expanded

ROOT = Path(__file__).resolve().parents[2]
DONOR_TICK = 2800
STEPS, INTERVAL = 400, 20
SIZE = 64


@dataclass(frozen=True)
class Parent:
    fields: InitialFields
    interior: Mask
    bounds: tuple[int, int, int, int]


def configuration() -> dict[str, Any]:
    path = ROOT / "configs" / "dividing_enclosures.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["seed"] = 94300
    raw["world"].update(width=SIZE, height=SIZE)
    raw["run"].update(steps=STEPS, snapshot_interval=INTERVAL)
    components, display = raw["components"], raw["display"]["components"]
    del components["P"], display["P"]
    for name in ("U", "V"):
        row = components[name]
        del row["initial_region"]
        row.pop("outside", None)
        row["initial"] = [8, 8] if name == "U" else [0, 0]
    for name, basis, label in (
        ("F", {"f": 1}, "Свободный компонент F"),
        ("S", {"s": 1}, "Свободный компонент S"),
        ("X", {"f": 1, "s": 1}, "Связанный носитель X"),
    ):
        components[name] = {
            "composition": basis,
            "energy": sum(basis.values()),
            "diffusion": 0.06,
            "initial": [0, 0],
            "diffusion_barrier": {"component": "M", "strength": 4},
        }
        display[name] = {"label": label, "unit": "усл. ед. вещества"}
    raw["reactions"].update(
        bind_carrier={
            "reactants": {"F": 1, "S": 1},
            "products": {"X": 1},
            "rate": 0.0005,
            "kinetics": "mass_action",
        },
        unbind_carrier={"reactants": {"X": 1}, "products": {"F": 1, "S": 1}, "rate": 0.0008},
    )
    return raw


def transfer(frame: Frame, recipient: Reactor) -> Parent:
    if frame.tick != DONOR_TICK:
        raise ValueError(f"Expected donor tick {DONOR_TICK}")
    m, v = (frame.layers[f"Компонент {name}"] for name in "MV")
    spots, _ = segment(v >= SPOT_THRESHOLD, 12, periodic=False)
    labels, regions, _ = interiors(m, spots, WALL_THRESHOLD)
    if not regions:
        raise ValueError("No enclosed parent on donor frame")
    region = regions[0]
    mask = labels == region.id
    halo = _expanded(mask, 3) & ((labels == 0) | mask)
    y, x = np.where(halo)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()), int(y.max())
    source = np.s_[y0 : y1 + 1, x0 : x1 + 1]
    h, w = halo[source].shape
    py, px = (SIZE - h) // 2, (SIZE - w) // 2
    target = np.s_[py : py + h, px : px + w]
    data = recipient.quantities.copy()
    for name in "AMUV":
        np.copyto(
            data[recipient.component_names.index(name)][target],
            frame.layers[f"Компонент {name}"][source],
            where=halo[source],
        )
    copied = np.zeros_like(recipient.energy, dtype=np.bool_)
    copied[target] = mask[source]
    return Parent(
        InitialFields(recipient.component_names, data, recipient.energy.copy()),
        copied,
        (x0, y0, x1, y1),
    )


def patterned(parent: Parent, sign: int, permutation_seed: int | None = None) -> InitialFields:
    """Write opposite spatial states or permute exactly the same material."""
    data = parent.fields.quantities.copy()
    y, x = np.where(parent.interior)
    order = np.argsort(x - y, kind="stable")
    size = len(order)
    values = np.full(size, 0.08)
    values[order[size // 2 :]] = 0.92
    if size % 2:
        values[order[size // 2]] = 0.5
    if sign == -1:
        # Reverse the existing vector values to retain the exact sorted histogram.
        values[order] = values[order][::-1]
    elif sign != 1:
        raise ValueError("Pattern sign must be 1 or -1")
    if permutation_seed is not None:
        values = np.random.default_rng(permutation_seed).permutation(values)
    for name in "FSX":
        field = data[parent.fields.component_names.index(name)]
        field[y, x] = values if name == "X" else 1 - values
    return InitialFields(parent.fields.component_names, data, parent.fields.energy.copy())
