"""Extract one identified daughter into a fresh homogeneous reactor."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.chemistry.reactor import InitialFields, Reactor
from genesis.core.topology import Mask
from genesis.viewer.recording import Frame
from genesis.viewer.structures import segment

from ..m12_dividing_enclosures.observe import SPOT_THRESHOLD, WALL_THRESHOLD, interiors


@dataclass(frozen=True)
class Inoculum:
    fields: InitialFields
    interior: Mask
    source: dict[str, Any]


def _expanded(mask: Mask, steps: int) -> Mask:
    for _ in range(steps):
        area = mask.copy()
        area[1:, :] |= mask[:-1, :]
        area[:-1, :] |= mask[1:, :]
        area[:, 1:] |= mask[:, :-1]
        area[:, :-1] |= mask[:, 1:]
        mask = area
    return mask


def transplant(frame: Frame, recipient: Reactor) -> Inoculum:
    m, p, v = (frame.layers[f"Компонент {name}"] for name in "MPV")
    spots, _ = segment(v >= SPOT_THRESHOLD, 12, periodic=False)
    labels, regions, assignments = interiors(m, spots, WALL_THRESHOLD)
    region = next((region for region in regions if len(assignments[region.id]) == 1), None)
    if region is None:
        raise ValueError(f"No singly occupied compartment on donor tick {frame.tick}")
    mask = labels == region.id
    support = _expanded(mask, 2)
    # Keep the local halo without importing another detected spot.
    own = assignments[region.id][0]
    if np.any(support & (spots != 0) & (spots != own)):
        raise ValueError("Selected daughter support intersects another spot")
    ys, xs = np.nonzero(support)
    source = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = recipient.energy.shape
    sy, sx = support[source].shape
    if sy > height or sx > width:
        raise ValueError("Daughter does not fit in the recipient grid")
    y, x = (height - sy) // 2, (width - sx) // 2
    target = np.s_[y : y + sy, x : x + sx]
    data = recipient.quantities.copy()
    copied = {}
    for name, field, selected in (("M", m, support), ("V", v, support), ("P", p, mask)):
        values = np.where(selected[source], field[source], 0)
        data[recipient.component_names.index(name)][target] = values
        copied[name] = float(values.sum())
    target_mask = np.zeros_like(recipient.energy, dtype=np.bool_)
    target_mask[target] = mask[source]
    source_record = {
        "tick": frame.tick,
        "interior_id": region.id,
        "interior_area": region.area,
        "source_bounds": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "target_origin": [x, y],
        "transferred_mass": copied,
    }
    return Inoculum(
        InitialFields(recipient.component_names, data, recipient.energy.copy()),
        target_mask,
        source_record,
    )


def save_initial(path: Path, fields: InitialFields) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            initial_fields_version=np.array(1),
            component_names=np.array(fields.component_names),
            quantities=fields.quantities,
            energy=fields.energy,
        )
