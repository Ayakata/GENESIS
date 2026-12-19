"""Plot paired-seed trajectories from the M06 report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

PANELS = (
    (
        "Mixed founders",
        (("b_fast", "B faster"), ("a_fast", "A faster"), ("equal_mixed", "Equal rates")),
    ),
    (
        "A-only founders",
        (
            ("mutation_selection", "Copy errors + selection"),
            ("mutation_equal", "Copy errors, equal rates"),
            ("no_mutation", "No copy errors"),
        ),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    figure = Figure(figsize=(10.5, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    for axis, (title, treatments) in zip(axes, PANELS, strict=True):
        for (mode, label), color in zip(treatments, ("#007e70", "#b65121", "#615b8c"), strict=True):
            runs = [row for row in report["runs"].values() if row["mode"] == mode]
            ticks = [row["tick"] for row in runs[0]["samples"]]
            shares = np.array([[sample["share_b"] for sample in row["samples"]] for row in runs])
            axis.fill_between(
                ticks, shares.min(axis=0), shares.max(axis=0), alpha=0.16, color=color
            )
            axis.plot(ticks, np.median(shares, axis=0), color=color, label=label)
        axis.set(title=title, xlabel="Tick", ylim=(-0.03, 1.03))
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, loc="best")
    axes[0].set_ylabel("Fraction of variant B")
    figure.suptitle("Genesis M06 | Selection across six paired seeds")
    figure.savefig(args.output, dpi=160)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
