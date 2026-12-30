import numpy as np
import yaml

from experiments.m13_pattern_carrier.model import Parent, configuration, patterned
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import InitialFields, Reactor
from genesis.lab.reactor import measure


def test_permutation_preserves_inventory_and_cell_budgets():
    reactor = Reactor(parse_reactor_config(yaml.safe_dump(configuration())))
    mask = np.zeros_like(reactor.energy, dtype=bool)
    mask[10:15, 10:17] = True
    fields = InitialFields(reactor.component_names, reactor.quantities, reactor.energy)
    parent = Parent(fields, mask, (10, 10, 16, 14))
    plus, minus, shuffled = (patterned(parent, 1), patterned(parent, -1), patterned(parent, 1, 21))
    x, f, s = (reactor.component_names.index(name) for name in "XFS")
    assert not fields.quantities[x].any()
    assert not np.array_equal(plus.quantities[x], minus.quantities[x])
    assert not np.array_equal(plus.quantities[x], shuffled.quantities[x])
    for sample in (plus, minus, shuffled):
        np.testing.assert_array_equal(
            np.sort(plus.quantities[x][mask]), np.sort(sample.quantities[x][mask])
        )
        for i in (f, s):
            np.testing.assert_array_equal(sample.quantities[i] + sample.quantities[x], mask)
    run = Reactor(reactor.config, initial_fields=shuffled)
    for _ in range(10):
        row = measure(run, run.step())
    assert abs(row["matter"]["f"] - mask.sum()) < 1e-12
    assert abs(row["matter"]["s"] - mask.sum()) < 1e-12
