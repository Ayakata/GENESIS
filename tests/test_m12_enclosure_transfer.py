import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments.m12_enclosure_transfer.reproduce import configuration
from experiments.m12_enclosure_transfer.transfer import save_initial
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.reactor import InitialFields, Reactor
from genesis.cli import main
from genesis.viewer.recording import Recording


def test_reactor_cli_records_supplied_fields_and_rebases_balances(tmp_path: Path):
    raw = configuration("active")
    raw["run"]["steps"] = 2
    config = tmp_path / "input.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    reactor = Reactor(parse_reactor_config(config.read_text(encoding="utf-8")))
    fields = reactor.quantities.copy()
    fields[reactor.component_names.index("P"), 4, 6] = 3.25
    initial = tmp_path / "seed.npz"
    save_initial(initial, InitialFields(reactor.component_names, fields, reactor.energy))

    output = tmp_path / "run"
    assert (
        main(
            [
                "reactor",
                "--config",
                str(config),
                "--initial-state",
                str(initial),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    recording = Recording(output)
    frame = recording.load_frame(0)
    assert frame.tick == 0
    np.testing.assert_array_equal(frame.layers["Компонент P"], fields[2])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["matter"]["p"] == pytest.approx(3.25)
    assert summary["max_abs_matter_error"] < 1e-8
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    payload = initial.read_bytes()
    assert (output / "initial_state.npz").read_bytes() == payload
    assert manifest["initial_state"]["sha256"] == hashlib.sha256(payload).hexdigest()


def test_initial_fields_validate_names_shape_and_values():
    cfg = parse_reactor_config(yaml.safe_dump(configuration("active")))
    reactor = Reactor(cfg)
    q, energy, names = reactor.quantities, reactor.energy, reactor.component_names
    for fields in (
        InitialFields(names[::-1], q, energy),
        InitialFields(names, q[:, :-1], energy),
        InitialFields(names, q, energy.astype(np.float32)),
        InitialFields(names, q, energy - 1),
        InitialFields(names, q, energy + np.nan),
    ):
        with pytest.raises(ValueError, match="Initial state"):
            Reactor(cfg, initial_fields=fields)
