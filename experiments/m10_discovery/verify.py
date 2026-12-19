"""Verify the registered M10 assay using two completed discovery series."""

import argparse
import json
from pathlib import Path

from genesis.history.artifacts import write_json
from genesis.viewer.recording import Recording

from ..m05_replication.reproduce import exact_repeat


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, second = (
        json.loads((path / "report.json").read_text(encoding="utf-8"))
        for path in (args.primary, args.repeat)
    )
    exact_report = all(first[key] == second.get(key) for key in first if key != "provenance")
    events = first["event_coverage"][-1]["event_types"]
    search_count = sum(len(rows) for rows in first["search"].values())
    heldout_count = sum(len(rows) for rows in first["heldout"].values())
    supported = [row for row in first["hypotheses"] if row["supported"]]
    reversals = [row for row in supported if row["event"] == "spatial_reversal"]
    summaries = [
        json.loads(path.read_text(encoding="utf-8"))
        for root in (args.primary, args.repeat)
        for path in (root / "runs").glob("*/*/summary.json")
    ]
    balance = {
        key: max(row[key] for row in summaries)
        for key in ("max_abs_matter_error", "max_abs_energy_error")
    }
    replayed = {}
    if reversals:
        candidate = reversals[0]
        seed = min(candidate["heldout_ticks"], key=int)
        for name in (candidate["world"], candidate["control"]):
            folder = Path("runs") / name / f"seed-{seed}"
            replayed[name] = exact_repeat(
                Recording(args.primary / folder), Recording(args.repeat / folder)
            )
    passed = (
        search_count == 54
        and len(first["ranking"]) == 4
        and len(events) == 3
        and all(value < 1e-8 for value in balance.values())
        and all(len(rows) == 6 for rows in first["heldout"].values())
        and len(summaries) == 2 * (search_count + heldout_count)
        and bool(reversals)
        and exact_report
        and all(replayed.values())
    )
    verification = {
        "passed": passed,
        "exact_report": exact_report,
        "primary_provenance": first["provenance"],
        "repeat_provenance": second["provenance"],
        "replayed_worlds": replayed,
        "search_runs": search_count,
        "heldout_runs": heldout_count,
        "ranking": first["ranking"],
        "supported": supported,
        "balance": balance,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.output, verification)
    print(json.dumps(verification, indent=2))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
