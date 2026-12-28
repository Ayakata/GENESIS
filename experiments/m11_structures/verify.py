"""Verify structure tracking against M05 annotations and negative controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording
from genesis.viewer.structures import StructureHistory

ROOT = Path(__file__).resolve().parents[2]
LAYER = "Компонент V"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "runs" / "m05-acceptance")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(
        (ROOT / "experiments" / "m05_replication" / "evidence" / "report.json").read_text(
            encoding="utf-8"
        )
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for name, run in reference["runs"].items():
        recording = Recording(args.archive / name)
        results = {}
        for key in ("0.18", "0.2", "0.22"):
            expected = run["thresholds"][key]
            history = StructureHistory(recording, LAYER, float(key), 12)
            for _ in history.scan():
                pass
            observed = Counter(event.tick for event in history.events if event.kind == "split")
            annotated = Counter(event["split_tick"] for event in expected["verified_splits"])
            # M05 lists the first founder split and verifies later splits separately.
            # Count the annotated windows only when computing the reference error rates.
            windows = set(annotated)
            if expected["founder_split_tick"] is not None:
                founder = expected["founder_split_tick"]
                annotated[founder] += 1
                windows.add(founder)
                scored = Counter({tick: observed[tick] for tick in windows})
            else:
                scored = observed.copy()
            results[key] = {
                "counts": dict(Counter(event.kind for event in history.events)),
                "detected_split_ticks": sorted(observed.elements()),
                "reference_split_ticks": sorted(annotated.elements()),
                "matched": (annotated & scored).total(),
                "missed": (annotated - scored).total(),
                "false_in_evaluated_frames": (scored - annotated).total(),
                "unlabelled_split_ticks": sorted((observed - scored).elements()),
            }
            if key == "0.2":
                history.save(args.output / f"{name}.json")
        rows[name] = results
    all_results = [row for result in rows.values() for row in result.values()]
    totals = {
        key: sum(row[key] for row in all_results)
        for key in ("matched", "missed", "false_in_evaluated_frames")
    }
    summary = {"provenance": provenance(), "results": rows, "totals": totals}
    write_json(args.output / "report.json", summary)
    print(json.dumps(totals))
    return int(totals["missed"] != 0 or totals["false_in_evaluated_frames"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
