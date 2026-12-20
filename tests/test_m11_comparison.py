import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from genesis.cli import main
from genesis.lab.reactor import run_reactor
from genesis.viewer.comparison import Comparison
from genesis.viewer.map import Viewport, colorbar, render
from genesis.viewer.recording import Recording, SnapshotRef

DEMO = Path(__file__).resolve().parents[1] / "configs" / "digital_reactor.yaml"
LAYER = "Компонент AB"


@pytest.fixture
def reactor_pair(tmp_path):
    results = []
    for mode, interval, rate in (("primary", 2, 0.16), ("control", 3, 0.0)):
        raw = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
        raw["run"] = {"steps": 12, "snapshot_interval": interval}
        raw["reactions"]["bind"]["rate"] = rate
        cfg = tmp_path / f"{mode}.yaml"
        cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
        artifact = tmp_path / mode
        run_reactor(cfg, artifact)
        results.append(Recording(artifact))
    return tuple(results)


def test_comparison_uses_exact_ticks_and_union_of_full_run_ranges(reactor_pair):
    left, right = reactor_pair
    expected = right.layer_ranges.copy()
    right.layer_ranges.clear()
    pair = Comparison(left, right)
    assert pair.ticks == (0, 6, 12)
    assert pair.indices == ((0, 0), (3, 2), (6, 4))
    assert [frame.tick for frame in pair.load(1)] == [6, 6]
    progress = list(pair.prepare_ranges())
    assert progress[-1] == (1, 5, 5)
    assert right.layer_ranges == expected
    low, high = pair.limits(LAYER)
    assert low == 0 < high
    assert high == max(left.layer_ranges[LAYER][1], right.layer_ranges[LAYER][1])
    assert not list(pair.prepare_ranges())

    frame = pair.first[0]
    rows, columns = frame.land.shape
    viewport = Viewport.fit(columns, rows, columns, rows)
    images = [render(f, LAYER, viewport, limits=(low, high))[0] for f in pair.first]
    assert images[0] == images[1]
    ramp = colorbar(2, 1, (low, high))
    assert ramp[-6:-3] == images[0][-3:]
    assert ramp[-6:-3] != ramp[-3:]
    assert colorbar(2, 1, (0, 0))[-6:-3] == colorbar(2, 1, (0, 0))[-3:]


def test_comparison_hides_layers_with_conflicting_units(reactor_pair):
    from dataclasses import replace

    left, right = reactor_pair
    right.layer_display[LAYER] = replace(right.layer_display[LAYER], unit="другая единица")
    pair = Comparison(left, right)
    assert LAYER not in pair.layers
    assert pair.incompatible == [LAYER]


def test_comparison_rejects_non_overlapping_ticks(reactor_pair):
    left, right = reactor_pair
    right.snapshots = (SnapshotRef(100, right.snapshots[0].path),)
    with pytest.raises(ValueError, match="одинаковыми тиками"):
        Comparison(left, right)


def test_cli_dispatches_comparison(monkeypatch):
    pytest.importorskip("tkinter")
    opened = []
    monkeypatch.setattr("genesis.viewer.window.launch", lambda *paths: opened.append(paths))
    assert main(["view", "--run", "main", "--control", "control"]) == 0
    assert opened == [(Path("main"), Path("control"))]


@pytest.mark.skipif(os.environ.get("GENESIS_VIEWER_SMOKE") != "1", reason="requires graphical Tk")
def test_tk_comparison_scrub_layer_cell_and_close(reactor_pair):
    import tkinter as tk

    from genesis.viewer.compare_window import CompareViewer

    left, right = reactor_pair
    right.layer_ranges.clear()
    root = tk.Tk()
    try:
        match = Comparison(left, right)
        viewer = CompareViewer(root, match)
        deadline = monotonic() + 4
        while not viewer.ready and monotonic() < deadline:
            root.update()
        root.update()
        assert viewer.ready and "Тик 0" in viewer.position.get()
        viewer.layer_picker.current(viewer.layer_keys.index(LAYER))
        viewer.layer_picker.event_generate("<<ComboboxSelected>>")
        root.update()
        legend = viewer.scale.get()
        x, y = map(int, viewer.views[1].center(4, 8))
        viewer.pick_cell(SimpleNamespace(widget=viewer.canvases[1], x=x, y=y))
        viewer.slider.set(1)
        deadline = monotonic() + 4
        while viewer.index != 1 and monotonic() < deadline:
            root.update()
        root.update()
        assert [f.tick for f in viewer.frames] == [6, 6]
        assert viewer.scale.get() == legend
        assert all("Клетка (4, 8)" in field.get() for field in viewer.values)
        assert np.any(viewer.frames[0].layers[LAYER] > 0)
        assert np.all(viewer.frames[1].layers[LAYER] == 0)
        viewer.toggle_play()
        assert viewer.play_job is not None
    finally:
        root.destroy()
