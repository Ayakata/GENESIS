import numpy as np
import pytest
import yaml

from experiments.m08_compartments.model import configuration, enclosed_center
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.config import ConfigError
from genesis.core.topology import diffuse, diffuse_permeable


@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (2, 3), (6, 8)])
@pytest.mark.parametrize("boundary", ["closed", "periodic"])
def test_permeable_transport_conserves_mass_and_matches_unit_edges(shape, boundary):
    rng = np.random.default_rng(42)
    field, permeability = rng.random(shape), rng.random(shape)
    initial = field.copy()
    result = diffuse_permeable(field, permeability, 0.25, boundary)
    np.testing.assert_array_equal(field, initial)
    assert field.min() <= result.min() <= result.max() <= field.max()
    assert result.sum() == pytest.approx(field.sum(), rel=0, abs=1e-14)
    active = np.ones(shape, dtype=bool)
    np.testing.assert_array_equal(
        diffuse_permeable(field, np.ones(shape), 0.25, boundary),
        diffuse(field, active, 0.25, boundary),
    )


def test_permeability_is_symmetric_and_uses_both_endpoints():
    p = np.array([[0.5, 0.25, 0.0]])
    np.testing.assert_array_equal(
        diffuse_permeable(np.array([[1.0, 0.0, 0.0]]), p, 0.25, "closed"),
        [[0.9375, 0.0625, 0.0]],
    )
    np.testing.assert_array_equal(
        diffuse_permeable(np.array([[0.0, 1.0, 0.0]]), p, 0.25, "closed"),
        [[0.0625, 0.9375, 0.0]],
    )


@pytest.mark.parametrize("issue", ["version", "shape", "unknown", "negative", "nan"])
def test_v5_config_rejects_invalid_permeability_and_regions(issue):
    raw = configuration(1, "sealed")
    barrier = raw["components"]["P"]["diffusion_barrier"]
    if issue == "version":
        raw["chemistry_config_version"] = 4
        raw["components"]["A"]["initial_region"].pop("shape")
    elif issue == "shape":
        raw["components"]["A"]["initial_region"]["shape"] = "annulus"
    elif issue == "unknown":
        barrier["component"] = "missing"
    else:
        barrier["strength"] = {"negative": -1, "nan": float("nan")}[issue]
    with pytest.raises(ConfigError):
        parse_reactor_config(yaml.safe_dump(raw))


def test_ellipse_initial_and_reservoir_fields_use_cell_centres():
    raw = configuration(1, "sealed")
    raw.pop("display", None)
    raw.update(reactions={}, components={"A": raw["components"]["A"]})
    raw["components"]["A"].update(initial=[0.6, 0.6], diffusion=0, outside=0.1)
    reactor = Reactor(parse_reactor_config(yaml.safe_dump(raw)))
    assert reactor.config.ruleset == "lattice-chemistry-v5"
    initial = reactor.quantities[0].copy()
    assert np.count_nonzero(initial == 0.6) == 489
    assert initial[24, 24] == 0.6
    assert initial[12, 12] == 0.1
    reactor.step()
    assert reactor.quantities[0, 24, 24] == pytest.approx(0.68)
    assert reactor.quantities[0, 12, 12] == pytest.approx(0.08)


def test_transport_uses_tick_start_barrier_before_its_reservoir_update():
    raw = configuration(1, "sealed")
    raw.pop("display", None)
    raw["world"].update(width=2, height=1)
    raw["reactions"] = {}
    raw["components"] = {
        "M": dict(
            composition={"m": 1},
            energy=0,
            initial=[1, 1],
            diffusion=0,
            reservoir={"rate": 1, "target": 0},
        ),
        "P": dict(
            composition={"p": 1},
            energy=0,
            initial=[1, 1],
            diffusion=0.25,
            initial_region={"x": 0, "y": 0, "width": 1, "height": 1},
            diffusion_barrier={"component": "M", "strength": 2},
        ),
    }
    reactor = Reactor(parse_reactor_config(yaml.safe_dump(raw)))
    reactor.step()
    np.testing.assert_array_equal(reactor.quantities[0], [[0, 0]])
    assert reactor.quantities[1, 0, 1] == pytest.approx(0.25 * np.exp(-2))
    reactor.step()
    assert reactor.quantities[1, 0, 1] == pytest.approx(0.25 + 0.125 * np.exp(-2))


def test_enclosed_centre_requires_closed_four_neighbour_path():
    wall = np.zeros((7, 7), dtype=bool)
    wall[1:6, 1:6] = True
    wall[2:5, 2:5] = False
    wall[1, 1] = False  # Diagonal connection does not match the transport stencil.
    expected = np.zeros_like(wall)
    expected[2:5, 2:5] = True
    np.testing.assert_array_equal(enclosed_center(wall, (3, 3)), expected)
    wall[1, 3] = False
    assert not enclosed_center(wall, (3, 3)).any()
    assert not enclosed_center(np.ones_like(wall), (3, 3)).any()
