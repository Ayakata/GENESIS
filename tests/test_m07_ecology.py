import numpy as np
import pytest
import yaml

from experiments.m07_ecology.model import configuration
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.config import ConfigError
from genesis.lab.reactor import measure


def test_regional_reservoir_accounts_import_export_and_internal_energy():
    raw = configuration(1, "mosaic")
    raw["world"].update(width=2, height=1)
    raw["reactions"] = {}
    raw["components"] = {"U": raw["components"]["U"]}
    raw["components"]["U"]["energy"] = 2
    raw["components"]["U"]["reservoir"] = {
        "target": 0.75,
        "outside_target": 0.25,
        "rate": 0.5,
        "region": {"x": 0, "y": 0, "width": 1, "height": 1},
    }
    reactor = Reactor(parse_reactor_config(yaml.safe_dump(raw)))
    metrics = measure(reactor, reactor.step())
    np.testing.assert_array_equal(reactor.quantities[0], [[0.625, 0.375]])
    assert metrics["matter_import"] == metrics["matter_export"] == {"q": 0.125}
    assert metrics["imported_internal_energy"] == metrics["exported_internal_energy"] == 0.25
    assert metrics["matter_error"] == {"q": 0.0}
    assert metrics["energy_error"] == 0


@pytest.mark.parametrize("issue", ["old_version", "missing_target", "outside_grid"])
def test_regional_reservoir_requires_version_and_valid_rectangle(issue):
    raw = configuration(1, "mosaic")
    reservoir = raw["components"]["U"]["reservoir"]
    if issue == "old_version":
        raw["chemistry_config_version"] = 3
    elif issue == "missing_target":
        reservoir.pop("outside_target")
    else:
        reservoir["region"]["width"] = 500
    with pytest.raises(ConfigError):
        parse_reactor_config(yaml.safe_dump(raw))


def test_resource_preference_swap_preserves_initial_fields_and_reverses_reaction_rates():
    configs = [
        parse_reactor_config(yaml.safe_dump(configuration(1, mode)))
        for mode in ("mosaic", "swapped")
    ]
    np.testing.assert_array_equal(Reactor(configs[0]).quantities, Reactor(configs[1]).quantities)
    rates = [{reaction.name: reaction.rate for reaction in cfg.reactions} for cfg in configs]
    assert rates[0]["use_U_A"] == rates[1]["use_U_B"] == 0.32
    assert rates[0]["use_W_B"] == rates[1]["use_W_A"] == 0.32
