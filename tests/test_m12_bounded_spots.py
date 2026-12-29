import numpy as np
import yaml

from experiments.m12_bounded_spots.reproduce import configuration
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.lab.reactor import measure


def test_combined_scenario_forms_wall_and_preserves_matched_initial_conditions():
    reactors = {
        mode: Reactor(parse_reactor_config(yaml.safe_dump(configuration(1, mode))))
        for mode in ("active", "transparent", "blocked")
    }
    active = reactors["active"]
    m, p, v = (active.component_names.index(name) for name in "MPV")
    assert not active.quantities[m].any()
    initial_v = active.quantities[v].sum()
    for reactor in reactors.values():
        np.testing.assert_array_equal(reactor.quantities, active.quantities)

    for reactor in reactors.values():
        for _ in range(60):
            metrics = measure(reactor, reactor.step())
        assert abs(metrics["energy_error"]) < 1e-8
        assert abs(reactor.quantities[p].sum() - 16) < 1e-8
        assert reactor.quantities[m].max() > 0.75
        np.testing.assert_array_equal(reactor.quantities[m], active.quantities[m])
    assert active.quantities[v].sum() > initial_v
    assert reactors["blocked"].quantities[v].sum() < initial_v / 2
