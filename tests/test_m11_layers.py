import json
import os
from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from genesis.chemistry.config import parse_reactor_config
from genesis.config import ConfigError
from genesis.lab.reactor import run_reactor
from genesis.viewer.map import Viewport, render
from genesis.viewer.recording import Recording

DEMO = Path(__file__).resolve().parents[1] / "configs" / "digital_reactor.yaml"
LAYER = "Компонент AB"


@pytest.fixture
def annotated_and_legacy(tmp_path):
    with_display = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    with_display["run"] = {"steps": 12, "snapshot_interval": 3}
    annotated_config = tmp_path / "annotated.yaml"
    annotated_config.write_text(yaml.safe_dump(with_display, allow_unicode=True), encoding="utf-8")
    legacy_config = tmp_path / "legacy.yaml"
    del with_display["display"]
    legacy_config.write_text(yaml.safe_dump(with_display), encoding="utf-8")
    annotated, legacy = tmp_path / "annotated", tmp_path / "legacy"
    run_reactor(annotated_config, annotated)
    run_reactor(legacy_config, legacy)
    manifest_path = legacy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["layer_display"], manifest["layer_ranges"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return Recording(annotated), Recording(legacy)


def test_display_is_optional_and_does_not_change_physics(annotated_and_legacy):
    annotated, legacy = annotated_and_legacy
    metadata = annotated.layer_display[LAYER]
    assert metadata.label == "Связанный компонент"
    assert metadata.unit == "усл. ед. комплекса"
    assert metadata.description.startswith("Образуется")
    assert not legacy.layer_display and not legacy.layer_ranges
    for name in ("summary.json", "metrics.jsonl"):
        assert (annotated.directory / name).read_bytes() == (legacy.directory / name).read_bytes()
    for index in range(len(annotated.snapshots)):
        new, old = annotated.load_frame(index), legacy.load_frame(index)
        assert new.tick == old.tick
        assert new.layers.keys() == old.layers.keys()
        for layer in new.layers:
            np.testing.assert_array_equal(new.layers[layer], old.layers[layer])


def test_run_scale_matches_saved_frames_and_legacy_scan(annotated_and_legacy):
    annotated, legacy = annotated_and_legacy
    frames = [annotated.load_frame(index) for index in range(len(annotated.snapshots))]
    for layer, limits in annotated.layer_ranges.items():
        assert limits == (
            min(float(frame.layers[layer].min()) for frame in frames),
            max(float(frame.layers[layer].max()) for frame in frames),
        )
    scan = legacy.scan_layer_ranges()
    next(scan)
    scan.close()
    assert not legacy.layer_ranges
    list(legacy.scan_layer_ranges())
    assert legacy.layer_ranges == annotated.layer_ranges

    frame = frames[-1]
    field = frame.layers[LAYER]
    viewport = Viewport.fit(field.shape[1], field.shape[0], field.shape[1], field.shape[0])
    limits = legacy.layer_ranges[LAYER]
    initial_ppm, *initial_scale = render(frames[0], LAYER, viewport, limits=limits)
    final_ppm, *final_scale = render(frame, LAYER, viewport, limits=limits)
    assert tuple(initial_scale) == tuple(final_scale) == limits
    assert initial_ppm != final_ppm
    assert render(frames[0], LAYER, viewport)[1:] == (0, 0)


def test_fixed_scale_maps_equal_values_to_equal_colors(annotated_and_legacy):
    annotated, _ = annotated_and_legacy
    frame = annotated.load_frame(0)
    one = replace(frame, layers={LAYER: np.array([[0.5, 1.0]])}, land=np.ones((1, 2), bool))
    two = replace(one, layers={LAYER: np.array([[0.5, 2.0]])})
    viewport = Viewport.fit(2, 1, 2, 1)
    # The first three bytes after the PPM header are the first pixel.
    fixed_one, *_ = render(one, LAYER, viewport, limits=(0, 2))
    fixed_two, *_ = render(two, LAYER, viewport, limits=(0, 2))
    assert fixed_one[-6:-3] == fixed_two[-6:-3]
    adaptive, *_ = render(two, LAYER, viewport)
    assert fixed_one[-6:-3] != adaptive[-6:-3]


def test_legacy_scan_verifies_snapshot_integrity(annotated_and_legacy):
    _, legacy = annotated_and_legacy
    legacy.snapshots[-1].path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        list(legacy.scan_layer_ranges())
    assert not legacy.layer_ranges


@pytest.mark.parametrize(
    "display",
    [
        {"components": {"missing": {"label": "Unknown"}}},
        {"components": {"AB": {"label": "A\nB"}}},
        {"energy": {"unit": 12}},
        {"energy": {"description": "x" * 161}},
        {"energy": {"unknown": "x"}},
        None,
    ],
)
def test_config_rejects_malformed_display(display):
    config = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    config["display"] = display
    with pytest.raises(ConfigError):
        parse_reactor_config(yaml.safe_dump(config))


@pytest.mark.skipif(os.environ.get("GENESIS_VIEWER_SMOKE") != "1", reason="requires graphical Tk")
def test_tk_reactor_scale_and_cell_inspector(annotated_and_legacy):
    import tkinter as tk

    from genesis.viewer.window import FRAME_SCALE, RUN_SCALE, Viewer

    annotated, legacy = annotated_and_legacy
    root = tk.Tk()
    try:
        viewer = Viewer(root, annotated)
        root.update()
        assert viewer.scale.get() == RUN_SCALE
        viewer.layer.set("AB · Связанный компонент")
        viewer.change_layer()
        root.update()
        legend = viewer.legend.get()
        point = viewer.view.center(4, 8)
        viewer.pick_cell(SimpleNamespace(x=int(point[0]), y=int(point[1])))
        viewer.show(len(annotated.snapshots) - 1)
        root.update()
        assert viewer.legend.get() == legend
        details = viewer.chemistry_details.get("1.0", "end-1c")
        assert details.startswith("Клетка (4, 8)")
        assert annotated.layer_display[LAYER].description in details
        assert "усл. ед. комплекса" in details
        viewer.scale.set(FRAME_SCALE)
        viewer.change_scale()
        root.update()
        assert viewer.legend.get().startswith(FRAME_SCALE)

        viewer.open_recording(legacy)
        assert viewer.scale.get() == FRAME_SCALE
        viewer.layer.set(LAYER)
        viewer.change_layer()
        viewer.scale.set(RUN_SCALE)
        viewer.change_scale()
        deadline = monotonic() + 3
        while viewer.scale_job is not None and monotonic() < deadline:
            root.update()
        root.update()
        assert legacy.layer_ranges == annotated.layer_ranges
        assert viewer.legend.get() == legend
        assert not viewer.scale_status.get()
    finally:
        root.destroy()
