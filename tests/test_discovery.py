import json
from pathlib import Path

import pytest
import yaml

from genesis.cli import main
from genesis.lab.discovery import Sample, describe, load_plan, rank
from genesis.viewer.recording import Recording

PLAN = Path(__file__).resolve().parents[1] / "configs" / "discovery_m10.yaml"


def test_sustained_spatial_reversal_requires_consecutive_occupied_frames():
    contrasts = (0, -0.5, -0.4, -0.3, 0, 0.1, 0.4, 0.5, 0.5)
    samples = tuple(
        Sample(tick, 1, 0.01 if tick == 0 else 0.4, contrast, tick != 2)
        for tick, contrast in enumerate(contrasts)
    )
    descriptor, events = describe(samples)
    assert all(0 <= value <= 1 for value in descriptor)
    assert "spatial_reversal" not in events
    occupied = tuple(Sample(r.tick, r.total, r.share, r.contrast, True) for r in samples)
    _, events = describe(occupied)
    assert events == {"rare_recovery": 2, "spatial_sorting": 6, "spatial_reversal": 2}


def test_novelty_ranks_against_growing_archive_and_breaks_ties_by_name():
    descriptors = {"reference": (0.5,), "first": (0.0,), "other": (1.0,), "near": (0.05,)}
    assert rank(descriptors, "reference", 2) == [("first", 0.5), ("other", 0.75)]
    assert rank(dict(reversed(list(descriptors.items()))), "reference", 2) == [
        ("first", 0.5),
        ("other", 0.75),
    ]


@pytest.mark.parametrize("issue", ["overlap", "duplicate_slot", "bad_path", "too_many_runs"])
def test_discovery_plan_validates_before_running(tmp_path, issue):
    raw = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    raw["base"] = str(PLAN.with_name("discovery_reactor.yaml"))
    if issue == "overlap":
        raw["heldout_seeds"] = raw["search_seeds"]
    elif issue == "duplicate_slot":
        raw["axes"][1]["paths"][0] = raw["axes"][0]["paths"][0]
    elif issue == "bad_path":
        raw["axes"][1]["paths"][0] = "components.U.initial.50"
    else:
        raw["search_seeds"] = list(range(8))
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_plan(plan)
    output = tmp_path / "result"
    assert main(["discover", "--plan", str(plan), "--output", str(output)]) == 2
    assert not output.exists()


def test_discovery_cli_saves_matched_replayable_runs(tmp_path, capsys):
    raw = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    base = yaml.safe_load(PLAN.with_name(raw["base"]).read_text(encoding="utf-8"))
    base["run"] = {"steps": 16, "snapshot_interval": 2}
    (tmp_path / raw["base"]).write_text(yaml.safe_dump(base), encoding="utf-8")
    raw.update(top=1, search_seeds=[1, 2], heldout_seeds=[3, 4], axes=raw["axes"][:1])
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(raw), encoding="utf-8")
    output = tmp_path / "result"
    args = ["discover", "--plan", str(plan), "--output", str(output), "--jobs", "2"]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["search_runs"], summary["heldout_runs"]) == (6, 4)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    selected = report["ranking"][0][0]
    assert set(report["heldout"]) == {selected, "uniform"}
    assert all(set(rows) == {"3", "4"} for rows in report["heldout"].values())
    recording = Recording(output / "runs" / selected / "seed-4")
    assert recording.load_frame(8).tick == 16
    saved_config = output / "configs" / selected / "seed-4.yaml"
    assert yaml.safe_load(saved_config.read_text(encoding="utf-8"))["seed"] == 4
    assert main(args) == 2
