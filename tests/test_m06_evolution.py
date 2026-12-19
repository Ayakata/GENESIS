import numpy as np
import pytest
import yaml

from experiments.m06_evolution.model import FAST, SLOW, configuration
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.lab.reactor import measure


@pytest.mark.parametrize("mutation", [0.0, 0.002])
def test_variant_appears_only_through_copy_errors(mutation):
    raw = configuration(86101, (SLOW, FAST), mutation, "A")
    reactor = Reactor(parse_reactor_config(yaml.safe_dump(raw)))
    index = reactor.component_names.index("B")
    flux = reactor.step()
    metrics = measure(reactor, flux)
    if mutation:
        assert metrics["reaction_extents"]["birth_AA_B"] > 0
        product = float(reactor.quantities[index].sum())
        assert product == pytest.approx(metrics["reaction_extents"]["birth_AA_B"])
    else:
        assert not np.any(reactor.quantities[index])
        assert "birth_AA_B" not in metrics["reaction_extents"]
    assert abs(metrics["matter_error"]["q"]) < 1e-8


def test_swapping_rates_changes_metrics_without_changing_founders():
    reactors = [
        Reactor(parse_reactor_config(yaml.safe_dump(configuration(86101, rates, 0.0))))
        for rates in ((SLOW, FAST), (FAST, SLOW))
    ]
    np.testing.assert_array_equal(reactors[0].quantities, reactors[1].quantities)
    starting = reactors[0].quantities[1].sum() / reactors[0].quantities[:2].sum()
    for reactor in reactors:
        for _ in range(80):
            reactor.step()
    shares = [r.quantities[1].sum() / r.quantities[:2].sum() for r in reactors]
    assert shares[0] > starting > shares[1]
