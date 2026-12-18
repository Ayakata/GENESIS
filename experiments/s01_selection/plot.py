"""Render the birth-cohort trajectories and paired contrasts from a saved report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["status"] == "invalid":
        parser.error("report must contain valid paired cohorts")

    fig = Figure(figsize=(10, 6.8), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.subplots(2, 2)
    endpoint = report["design"]["endpoint_generation"]
    generations = np.arange(endpoint + 1)
    colors = {"low": "#087969", "high": "#ac4a20"}
    for column, mode in enumerate(("mutation", "control")):
        top, bottom = grid[:, column]
        for environment in ("low", "high"):
            cohorts = [
                [row["gene_means"]["body_size"] for row in run["cohorts"][: endpoint + 1]]
                for run in report["runs"]
                if run["mode"] == mode and run["environment"] == environment
            ]
            values = np.asarray(cohorts)
            changes = values - values[:, :1]
            quartiles = np.quantile(changes, [0.25, 0.5, 0.75], axis=0)
            color = colors[environment]
            top.fill_between(generations, quartiles[0], quartiles[2], color=color, alpha=0.16)
            top.plot(
                generations, quartiles[1], color=color, marker="o", label=f"{environment} supply"
            )
        top.axhline(0, color="0.5", linewidth=0.8)
        top.set(
            title="Mutations enabled" if column == 0 else "Mutation-free control",
            xlabel="Pedigree generation",
            ylabel="Body-size gene change from founders",
        )
        top.xaxis.set_major_locator(MultipleLocator(1))
        top.legend(frameon=False)
        stats = report["statistics"][mode]["change"]
        differences = np.array(stats["low_minus_high_by_seed"])
        bottom.scatter(differences, np.arange(1, len(differences) + 1), color="#27435d", s=18)
        bottom.axvline(0, color="0.5", linewidth=0.8)
        bottom.axvline(stats["median"], color="#3a4596", linestyle="--")
        bottom.axvspan(*stats["median_interval"], color="#3a4596", alpha=0.12)
        bottom.set(
            xlabel=f"Low minus high supply, G{endpoint} change",
            ylabel="Paired seed index",
            title=f"Exact sign test  p = {stats['p_value']:.4g}",
        )
        for axis in (top, bottom):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(alpha=0.16)
            axis.set_axisbelow(True)
    ymin = min(axis.get_ylim()[0] for axis in grid[0])
    ymax = max(axis.get_ylim()[1] for axis in grid[0])
    xmin = min(axis.get_xlim()[0] for axis in grid[1])
    xmax = max(axis.get_xlim()[1] for axis in grid[1])
    for axis in grid[0]:
        axis.set_ylim(ymin, ymax)
    for axis in grid[1]:
        axis.set_xlim(xmin, xmax)
    fig.suptitle("Genesis S01-8 | Resource supply and inherited body size")
    fig.savefig(args.output, dpi=150)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
