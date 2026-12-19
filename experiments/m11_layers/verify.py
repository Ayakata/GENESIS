"""Verify that annotated M11-1 replays match legacy reactor recordings."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.lab.reactor import run_reactor
from genesis.viewer.recording import Recording

from ..m05_replication.reproduce import exact_repeat

ROOT = Path(__file__).resolve().parents[2]
CASES = (
    ("m08", "compartment.yaml", "runs/m08-check/88101-sealed", ("M", "P")),
    ("m09", "memory_signal.yaml", "runs/m09-check/89101-active", ("X", "S", "O")),
    ("m10", "discovery_reactor.yaml", "runs/m10-check/runs/strong-opposed-off/seed-90201", ("B",)),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = provenance()
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, template, reference, layers in CASES:
        legacy = Recording(ROOT / reference)
        raw = yaml.safe_load((legacy.directory / "config.yaml").read_text(encoding="utf-8"))
        presentation = yaml.safe_load((ROOT / "configs" / template).read_text(encoding="utf-8"))
        raw["display"] = presentation["display"]
        config = args.output / f"{name}.yaml"
        config.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
        path = args.output / name
        summary = run_reactor(config, path)
        current = Recording(path)
        exact = exact_repeat(legacy, current)
        saved_ranges = current.layer_ranges
        list(legacy.scan_layer_ranges())
        list(current.scan_layer_ranges())
        range_match = saved_ranges == current.layer_ranges == legacy.layer_ranges
        fields = {}
        for component in layers:
            layer = f"Компонент {component}"
            fields[layer] = {
                "display": asdict(current.layer_display[layer]),
                "range": saved_ranges[layer],
            }
        results[name] = {
            "exact_metrics_digest_and_snapshots": exact,
            "snapshot_count": summary["snapshot_count"],
            "state_digest": summary["state_digest"],
            "saved_ranges_match_scan": range_match,
            "checked_layers": fields,
        }
    report = {"provenance": evidence, "results": results}
    write_json(args.output / "report.json", report)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return int(
        not all(
            row["exact_metrics_digest_and_snapshots"] and row["saved_ranges_match_scan"]
            for row in results.values()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
