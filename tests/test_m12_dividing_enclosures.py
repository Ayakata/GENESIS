import numpy as np
import pytest

from experiments.m12_dividing_enclosures.observe import interiors, inward_flux
from genesis.core.topology import diffuse


def test_closed_interior_requires_wall_and_spot():
    wall = np.zeros((9, 9))
    wall[1:8, 1:8] = 1
    wall[2:7, 2:7] = 0
    spot = np.zeros(wall.shape, dtype=np.int64)
    spot[3:5, 3:5] = 1
    labels, regions, assignments = interiors(wall, spot, 0.5)
    assert len(regions) == 1 and regions[0].area == 25
    assert assignments == {1: (1,)}
    assert (labels[2:7, 2:7] == 1).all()
    wall[1, 4] = 0
    assert not interiors(wall, spot, 0.5)[1]


def test_inward_flux_equals_change_in_fixed_mask_after_diffusion():
    initial = np.random.default_rng(7).random((8, 9))
    mask = np.zeros(initial.shape, dtype=bool)
    mask[2:5, 3:6] = True
    diffused = diffuse(initial, np.ones_like(mask), 0.04, "closed")
    assert inward_flux(initial, mask, 0.04) == pytest.approx(
        diffused[mask].sum() - initial[mask].sum(), abs=1e-14
    )
