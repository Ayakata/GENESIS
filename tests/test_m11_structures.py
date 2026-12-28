import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import yaml

from genesis.cli import main
from genesis.lab.reactor import run_reactor
from genesis.viewer.recording import Recording
from genesis.viewer.structures import _Tracker, segment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("before", "after", "kind", "shape"),
    [
        (["11111"], ["11011"], "split", (1, 2)),
        (["11011"], ["11111"], "merge", (2, 1)),
        (["00000"], ["01100"], "appearance", (0, 1)),
        (["01100"], ["00000"], "disappearance", (1, 0)),
        (["11100"], ["00111"], "ambiguous", (1, 1)),
        (["111", "000", "111"], ["101", "101", "101"], "ambiguous", (2, 2)),
    ],
)
def test_tracker_classifies_transitions(before, after, kind, shape):
    tracker = _Tracker()
    initial = tracker.update(0, *segment(_mask(before), 2, periodic=False))
    assert all(event.kind == "initial" for event in initial)
    [event] = tracker.update(20, *segment(_mask(after), 2, periodic=False))
    assert event.kind == kind
    assert (event.previous_tick, event.tick) == (0, 20)
    assert (len(event.before), len(event.after)) == shape
    assert {region.id for region in event.before}.isdisjoint(region.id for region in event.after)


def _mask(rows):
    return np.array([[bit == "1" for bit in row] for row in rows])


def test_tracker_keeps_identity_after_strong_overlap():
    tracker = _Tracker()
    first = tracker.update(0, *segment(_mask(["11100"]), 2, periodic=False))
    assert not tracker.update(10, *segment(_mask(["01110"]), 2, periodic=False))
    [last] = tracker.update(20, *segment(_mask(["00000"]), 2, periodic=False))
    assert last.before[0].id == first[0].after[0].id
    assert last.before[0].anchor == (1, 0)


def test_segmentation_wraps_periodic_edges_and_rejects_diagonal_links():
    mask = _mask(["10001", "01000"])
    _, closed = segment(mask, 2, periodic=False)
    labels, periodic = segment(mask, 2, periodic=True)
    assert not closed
    assert len(periodic) == 1 and periodic[0].area == 2
    assert labels[0, 0] == labels[0, 4] == 1
    assert labels[1, 1] == 0


@pytest.fixture
def reactor(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "digital_reactor.yaml").read_text(encoding="utf-8"))
    cfg["run"] = {"steps": 12, "snapshot_interval": 3}
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = tmp_path / "run"
    run_reactor(path, run)
    return run


def test_cli_exports_events_without_modifying_recording(tmp_path, reactor):
    before = {path: path.read_bytes() for path in reactor.rglob("*") if path.is_file()}
    output = tmp_path / "events.json"
    args = [
        "track",
        "--run",
        str(reactor),
        "--layer",
        "Компонент AB",
        "--threshold",
        "0.01",
        "--min-cells",
        "2",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["structure_history_version"] == 1
    assert report["boundary"] == "periodic"
    assert report["events"][0]["kind"] == "appearance"
    assert report["events"][0]["tick"] == 3
    assert len(report["snapshots"]) == 5
    assert main(args) == 2
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.skipif(os.environ.get("GENESIS_VIEWER_SMOKE") != "1", reason="requires graphical Tk")
def test_tk_history_navigates_to_both_frames(reactor):
    import tkinter as tk

    from genesis.viewer.window import Viewer

    root = tk.Tk()
    try:
        viewer = Viewer(root, Recording(reactor))
        viewer.open_structure_history()
        history = viewer.structure_window
        history.layer.set("AB · Связанный компонент")
        history.threshold.delete(0, "end")
        history.threshold.insert(0, "0.01")
        history.analyze()
        deadline = monotonic() + 5
        while history.scan is not None and monotonic() < deadline:
            root.update()
        assert history.scan is None
        history.tree.selection_set("0")
        root.update()
        assert viewer.frame.tick == 3
        assert viewer.structure_regions and viewer.cell == viewer.structure_regions[0].anchor
        history.jump(before=True)
        root.update()
        assert viewer.frame.tick == 0 and not viewer.structure_regions
        viewer.open_recording(Recording(reactor))
        assert not history.root.winfo_exists()
    finally:
        root.destroy()
