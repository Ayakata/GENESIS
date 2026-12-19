import numpy as np
import pytest
import yaml

from experiments.m09_memory_signal.model import RECEIVERS, SENDER, configuration
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.lab.reactor import measure


def build(mode: str) -> Reactor:
    return Reactor(parse_reactor_config(yaml.safe_dump(configuration(1, mode))))


def field(reactor: Reactor, name: str) -> np.ndarray:
    return reactor.quantities[reactor.component_names.index(name)]


def memory_share(reactor: Reactor) -> np.ndarray:
    x = field(reactor, "X")[SENDER]
    return x / (field(reactor, "A")[SENDER] + x)


@pytest.mark.parametrize("mode", ["no_pulse", "weak_pulse", "no_feedback", "active"])
def test_memory_retains_written_state_only_after_sufficient_pulse_with_feedback(mode):
    reactor = build(mode)
    np.testing.assert_array_equal(field(reactor, "X"), 0)
    peak = 0.0
    for _ in range(160):
        metrics = measure(reactor, reactor.step())
        peak = max(peak, float(memory_share(reactor).mean()))
    assert field(reactor, "T").max() < 1e-8
    assert metrics["matter_import"]["t"] == 0
    if mode == "active":
        assert memory_share(reactor).min() > 0.80
        flux = metrics["reaction_extents"]
        assert flux["feedback"] == pytest.approx(flux["forget"], abs=1e-10)
        assert flux["feedback"] > 3
    else:
        assert memory_share(reactor).max() < 1e-6
        assert peak >= {"no_pulse": 0, "weak_pulse": 0.02, "no_feedback": 0.20}[mode]


@pytest.mark.parametrize("mode", ["no_emission", "no_transport", "no_sensor", "active"])
def test_receiver_response_requires_emission_transport_and_sensing(mode):
    reactor = build(mode)
    initial = build("active")
    np.testing.assert_array_equal(initial.quantities, reactor.quantities)
    for _ in range(180):
        metrics = measure(reactor, reactor.step())
    near, middle, far = RECEIVERS
    assert field(reactor, "T")[near].max() == 0
    assert memory_share(reactor).min() > 0.80
    assert metrics["matter_error"]["t"] == pytest.approx(0, abs=1e-10)
    assert metrics["energy_error"] == pytest.approx(0, abs=1e-10)
    if mode == "active":
        response = field(reactor, "O")
        assert response[near].mean() > response[middle].mean() > response[far].mean() > 0
    else:
        assert field(reactor, "O").max() == 0
        if mode == "no_sensor":
            assert field(reactor, "S")[near].mean() > 0.1
        elif mode == "no_transport":
            assert field(reactor, "S")[SENDER].mean() > 1
            assert field(reactor, "S")[near].max() == 0
        else:
            assert field(reactor, "S").max() == 0
