import numpy as np
import pytest
import yaml

from experiments.m12_dividing_enclosures.observe import SPOT_THRESHOLD
from experiments.m13_start_conditions.model import (
    GEOMETRIES,
    MASS,
    STARTS,
    configuration,
    initial_fields,
)
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.viewer.structures import segment


@pytest.mark.parametrize("start", STARTS)
def test_starts_match_local_budget_and_only_seed_has_initial_spot(start):
    fields = initial_fields(93002, start)
    m, u, v = (fields.quantities[fields.component_names.index(name)] for name in "MUV")
    np.testing.assert_allclose(u + v, 8, atol=1e-12, rtol=0)
    assert not m.any()
    assert v.sum() == pytest.approx(0 if start == "absent" else MASS, abs=1e-12)
    assert len(segment(v >= SPOT_THRESHOLD, 12, periodic=False)[1]) == (start == "seeded")
    np.testing.assert_array_equal(fields.quantities, initial_fields(93002, start).quantities)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_supply_profiles_match_mean_and_absent_v_remains_zero(geometry):
    cfg = parse_reactor_config(yaml.safe_dump(configuration(93002, geometry)))
    reactor = Reactor(cfg, initial_fields=initial_fields(93002, "absent"))
    a, m, v = (reactor.component_names.index(name) for name in "AMV")
    target = np.asarray(reactor.reservoir_targets[a])
    assert target.mean() == pytest.approx(1, abs=1e-12)
    assert (target.ndim == 0) == (geometry == "uniform")
    for _ in range(10):
        reactor.step()
    assert not reactor.quantities[[m, v]].any()
