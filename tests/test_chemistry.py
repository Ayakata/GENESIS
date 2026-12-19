import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import Reactor
from genesis.cli import main
from genesis.config import ConfigError
from genesis.viewer.recording import Recording

DEMO = Path(__file__).resolve().parents[1] / "configs" / "digital_reactor.yaml"


def reactor_config():
    return {
        "chemistry_config_version": 1,
        "seed": 42,
        "world": {"width": 1, "height": 1, "boundary": "closed"},
        "run": {"steps": 2, "snapshot_interval": 1},
        "energy": {"initial": [0, 0], "diffusion": 0, "source": 0, "decay": 0},
        "components": {
            "A": {"composition": {"a": 1}, "energy": 1, "diffusion": 0, "initial": [1, 1]},
            "B": {"composition": {"b": 1}, "energy": 1, "diffusion": 0, "initial": [1, 1]},
            "AB": {"composition": {"a": 1, "b": 1}, "energy": 1, "diffusion": 0, "initial": [0, 0]},
        },
        "reactions": {
            "bind": {"reactants": {"A": 1, "B": 1}, "products": {"AB": 1}, "rate": 1},
            "split": {"reactants": {"AB": 1}, "products": {"A": 1, "B": 1}, "rate": 1},
        },
    }


def simulation(raw):
    return Reactor(parse_reactor_config(yaml.safe_dump(raw, sort_keys=False)))


def test_closed_binding_and_dissociation_are_synchronous():
    reactor = simulation(reactor_config())
    assert reactor.step().extents == (1, 0)
    assert reactor.energy.item() == 1
    assert reactor.quantities[:, 0, 0].tolist() == [0, 1, 0]
    assert reactor.step().extents == (0, 1)
    assert reactor.energy.item() == 0
    assert reactor.quantities[:, 0, 0].tolist() == [1, 0, 1]
    assert reactor.matter().tolist() == [1, 1]
    assert reactor.total_energy() == 2


def test_endothermic_reaction_observes_local_energy_budget():
    raw = reactor_config()
    raw["components"]["A"]["initial"] = raw["components"]["B"]["initial"] = [0, 0]
    raw["components"]["AB"]["initial"] = [1, 1]
    raw["energy"]["initial"] = [0.25, 0.25]
    reactor = simulation(raw)
    assert reactor.step().extents == (0, 0.25)
    assert reactor.energy.item() == 0
    assert reactor.total_energy() == 1.25


def test_competing_reactions_share_reactants_and_energy_in_canonical_order():
    raw = reactor_config()
    raw["components"]["C"] = {**raw["components"]["A"], "energy": 2, "initial": [0, 0]}
    raw["components"]["D"] = raw["components"]["C"].copy()
    raw["reactions"] = {
        name: {"reactants": {"A": 1}, "products": {name: 1}, "rate": 1} for name in ("C", "D")
    }
    raw["energy"]["initial"] = [0.5, 0.5]
    first = simulation(raw)
    raw["components"] = dict(reversed(list(raw["components"].items())))
    raw["reactions"] = dict(reversed(list(raw["reactions"].items())))
    second = simulation(raw)
    assert first.step().extents == second.step().extents == (0.25, 0.25)
    assert first.energy.item() == 0
    assert first.digest() == second.digest()


@pytest.mark.parametrize("boundary, expected", [("closed", 0), ("periodic", 0.25)])
def test_only_neighbor_cells_exchange_components(boundary, expected):
    raw = reactor_config()
    raw["world"].update(width=4, boundary=boundary)
    raw["components"]["A"]["diffusion"] = 0.25
    raw["reactions"] = {}
    reactor = simulation(raw)
    reactor.quantities[0, 0] = [1, 0, 0, 0]
    reactor.step()
    assert reactor.quantities[0, 0, -1] == expected
    assert reactor.quantities[0].sum() == 1


def test_external_energy_is_reported():
    raw = reactor_config()
    raw["reactions"] = {}
    raw["energy"].update(source=0.5, decay=0.25)
    reactor = simulation(raw)
    flux = reactor.step()
    assert flux.source == 0.5 and flux.sink == 0.125
    assert reactor.total_energy() == reactor.initial_energy + flux.source - flux.sink


def test_mass_action_reservoir_reports_import_and_export():
    from genesis.lab.reactor import measure

    raw = reactor_config()
    raw["chemistry_config_version"] = 3
    raw["components"]["A"]["reservoir"] = {"rate": 0.5, "target": 2}
    raw["components"]["B"]["reservoir"] = {"rate": 0.5, "target": 0}
    raw["reactions"] = {
        "bind": {**raw["reactions"]["bind"], "kinetics": "mass_action", "rate": 0.25}
    }
    reactor = simulation(raw)
    flux = reactor.step()
    assert flux.extents == (0.1875,)
    metrics = measure(reactor, flux)
    assert metrics["matter_import"] == {"a": 0.5, "b": 0}
    assert metrics["matter_export"] == {"a": 0, "b": 0.5}
    assert metrics["matter_error"] == {"a": 0, "b": 0}
    assert metrics["energy_error"] == 0


def test_spatial_initialization_and_source_cutoff_are_local():
    raw = reactor_config()
    raw["chemistry_config_version"] = 2
    raw["world"].update(width=4, height=2)
    raw["reactions"] = {}
    raw["components"]["A"]["initial_region"] = {"x": 1, "y": 0, "width": 2, "height": 1}
    raw["energy"].update(
        source=0.5,
        source_region={"x": 3, "y": 1, "width": 1, "height": 1},
        source_until=2,
    )
    reactor = simulation(raw)
    np.testing.assert_array_equal(reactor.quantities[0], [[0, 1, 1, 0], [0, 0, 0, 0]])
    assert [reactor.step().source for _ in range(3)] == [0.5, 0.5, 0]
    np.testing.assert_array_equal(reactor.energy, [[0, 0, 0, 0], [0, 0, 0, 1]])
    assert reactor.source == 1
    assert reactor.total_energy() == reactor.initial_energy + 1
    assert reactor.config.ruleset == "lattice-chemistry-v2"


@pytest.mark.parametrize("version, x, until", [(1, 0, 1), (2, 1, 1), (2, 0, -1), (2, 0, True)])
def test_invalid_spatial_sources_are_rejected(version, x, until):
    raw = reactor_config()
    raw["chemistry_config_version"] = version
    raw["energy"].update(
        source_region={"x": x, "y": 0, "width": 1, "height": 1}, source_until=until
    )
    with pytest.raises(ConfigError):
        simulation(raw)


@pytest.mark.parametrize("case", ["matter", "unknown", "nan", "bool", "duplicate"])
def test_invalid_rules_and_config_are_rejected(case):
    raw = reactor_config()
    if case == "matter":
        raw["reactions"]["bind"]["products"] = {"AB": 2}
    elif case == "unknown":
        raw["reactions"]["bind"]["products"] = {"Z": 1}
    elif case == "nan":
        raw["energy"]["source"] = float("nan")
    elif case == "bool":
        raw["run"]["steps"] = True
    text = yaml.safe_dump(raw)
    if case == "duplicate":
        text += "seed: 3\n"
    with pytest.raises(ConfigError):
        parse_reactor_config(text)


def test_cli_artifacts_open_in_viewer_without_agents(tmp_path, capsys):
    output = tmp_path / "reactor"
    command = ["reactor", "--config", str(DEMO), "--output", str(output)]
    assert main(command) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["max_abs_matter_error"] < 1e-8
    assert summary["max_abs_energy_error"] < 1e-8
    assert main(command) == 2
    recording = Recording(output)
    assert recording.chemistry
    assert [ref.tick for ref in recording.snapshots] == list(range(0, 121, 10))
    first, last = recording.load_frame(0), recording.load_frame(12)
    assert last.ids.size == 0
    assert np.all(first.layers["Компонент AB"] == 0)
    assert last.layers["Компонент AB"].sum() > 0


@pytest.mark.skipif(os.environ.get("GENESIS_VIEWER_SMOKE") != "1", reason="requires graphical Tk")
def test_reactor_graphical_viewer(tmp_path):
    import tkinter as tk

    from genesis.lab.reactor import run_reactor
    from genesis.viewer.window import Viewer

    batch = tmp_path / "demo"
    run_reactor(DEMO, batch)
    root = tk.Tk()
    try:
        viewer = Viewer(root, Recording(batch))
        root.update()
        assert viewer.chemistry_panel.winfo_ismapped()
        assert not viewer.agent_panel.winfo_ismapped()
        viewer.layer.set("AB · Связанный компонент")
        viewer.change_layer()
        viewer.show(12)
        root.update()
        assert viewer.frame is not None and viewer.frame.tick == 120
        assert viewer.view is not None and viewer.image is not None
        x, y = map(int, viewer.view.center(4, 8))
        viewer.pick_cell(SimpleNamespace(x=x, y=y))
        root.update()
        assert viewer.chemistry_details.get("1.0", "end-1c").startswith("Клетка (4, 8)")
    finally:
        root.destroy()
