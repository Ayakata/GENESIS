import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from genesis.cli import main
from genesis.viewer.map import Viewport, render
from genesis.viewer.recording import Recording

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
HISTORY = EXPERIMENTS / "s01_history" / "evidence" / "acceptance"


@pytest.mark.parametrize(
    ("path", "ticks", "has_genes", "has_events"),
    [
        ("s01_environment/evidence/acceptance/closed_control", [500], False, False),
        ("s01_agents/evidence/acceptance/agents_closed_42_a", [300], False, False),
        ("s01_evolution/evidence/acceptance/control_42_a", [300], True, False),
        ("s01_history/evidence/acceptance/continuous-42", [60, 120, 180], True, True),
        ("s01_history/evidence/acceptance/resumed-42", [120, 180], True, True),
    ],
)
def test_recording_compatibility(path, ticks, has_genes, has_events):
    recording = Recording(EXPERIMENTS / path)
    assert [ref.tick for ref in recording.snapshots] == ticks
    for index, tick in enumerate(ticks):
        frame = recording.load_frame(index)
        assert frame.tick == tick
        assert (frame.genome is not None) == has_genes
        assert frame.land[frame.y, frame.x].all()
    assert recording.has_events == has_events


def test_lineage_tracks_retained_births_without_revealing_future_events(tmp_path):
    source = HISTORY / "continuous-42"
    manifest = json.loads((source / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for entry in manifest["checkpoints"]:
        target = tmp_path / entry["path"]
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((source / entry["path"]).read_bytes())
    # This segment's synthetic child is born and dies between saved frames.
    journal = [
        {
            "event_schema_version": 1,
            "type": "tick",
            "tick": tick,
            "agents": {"born_ids": born, "parent_ids": parents, "dead_ids": dead},
        }
        for tick, born, parents, dead in ((61, [9999], [0], []), (62, [], [], [9999]))
    ]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in journal))
    recording = Recording(tmp_path)
    first, last = recording.load_frame(0), recording.load_frame(2)
    identity = 9999
    life = recording.lives[identity]
    assert life.born == 61 and life.died == 62 and life.parent == 0
    assert recording.parent_of(first, identity) is None
    assert identity not in recording.children_at(first, life.parent)
    assert last.agent_index(identity) is None
    assert recording.parent_of(last, identity) == life.parent
    assert identity in recording.children_at(last, life.parent)


def test_snapshot_integrity_and_manifest_paths(tmp_path):
    source = HISTORY / "continuous-42"
    manifest = json.loads((source / "manifest.json").read_text())
    entry = manifest["checkpoints"][0]
    entry["path"] = "frame.npz"
    manifest["checkpoints"] = [entry]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "frame.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        Recording(tmp_path).load_frame(0)
    entry["path"] = "../frame.npz"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Недопустимый путь"):
        Recording(tmp_path)


def test_map_geometry_and_render():
    frame = Recording(HISTORY / "continuous-42").load_frame(0)
    rows, columns = frame.land.shape
    viewport = Viewport.fit(701, 530, columns, rows)
    assert viewport.cell(0, 0) is None
    x, y = viewport.center(20, 10)
    assert viewport.cell(int(x), int(y)) == (20, 10)
    ppm, low, high = render(frame, "resource", viewport)
    header = f"P6\n{viewport.width} {viewport.height}\n255\n".encode()
    assert ppm.startswith(header)
    assert len(ppm) == len(header) + viewport.width * viewport.height * 3
    assert low == pytest.approx(frame.layers["resource"][frame.land].min())
    assert high == pytest.approx(frame.layers["resource"][frame.land].max())


def test_cli_dispatches_to_viewer(monkeypatch):
    pytest.importorskip("tkinter")
    opened = []
    monkeypatch.setattr("genesis.viewer.window.launch", opened.append)
    assert main(["view", "--run", "recording"]) == 0
    assert opened == [Path("recording")]


@pytest.mark.skipif(os.environ.get("GENESIS_VIEWER_SMOKE") != "1", reason="requires graphical Tk")
def test_tk_smoke_interacts_with_saved_experiment():
    import tkinter as tk

    from genesis.viewer.window import Viewer

    recording = Recording(HISTORY / "continuous-42")
    files = [recording.directory / "manifest.json", *(ref.path for ref in recording.snapshots)]
    before = [hashlib.sha256(path.read_bytes()).digest() for path in files]
    root = tk.Tk()
    try:
        viewer = Viewer(root, recording)
        root.update()
        assert viewer.canvas.winfo_width() > 400
        assert viewer.lineage.winfo_height() > 45
        assert viewer.view is not None and viewer.frame is not None
        assert viewer.image is not None and viewer.image.width() > 400
        groups, counts = np.unique(
            np.column_stack((viewer.frame.x, viewer.frame.y)), axis=0, return_counts=True
        )
        x, y = map(int, groups[np.argmax(counts)])
        px, py = map(int, viewer.view.center(x, y))
        viewer.pick_cell(SimpleNamespace(x=px, y=py))
        assert len(viewer.cell_agents) > 1
        viewer.cell_picker.current(1)
        viewer.select_in_cell(None)
        assert viewer.identity == viewer.cell_agents[1]
        assert len(viewer.genes.get_children()) == 8
        viewer.layer.set("Температура")
        viewer.change_layer()
        root.update()
        assert viewer.legend.get()
        viewer.show(2)
        root.update()
        assert viewer.frame.tick == 180
        child, life = next(
            (identity, life)
            for identity, life in recording.lives.items()
            if life.parent is not None
        )
        viewer.search.set(str(child))
        viewer.find_agent()
        assert viewer.lineage_ids[0] == life.parent
        viewer.lineage.selection_set(0)
        viewer.open_relative()
        assert viewer.identity == life.parent
        viewer.slider.set(1)
        root.after(100, root.quit)
        root.mainloop()
        assert viewer.frame.tick == 120
        viewer.toggle_play()
        root.after(650, root.quit)
        root.mainloop()
        assert viewer.frame.tick == 180
    finally:
        root.destroy()
    assert [hashlib.sha256(path.read_bytes()).digest() for path in files] == before
