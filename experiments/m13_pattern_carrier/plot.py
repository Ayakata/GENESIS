"""Plot carrier readout trajectories for the two states and spatial controls."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from .reproduce import DONORS, LATE, PERMUTATIONS

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    fig, grid = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    for seed, axis in zip(DONORS[1:], grid, strict=True):
        runs = report["results"][str(seed)]["runs"]
        rows = [sample for sample in runs["plus"]["samples"] if sample["contrast"] is not None]
        ticks = [row["tick"] for row in rows]
        for key, label, color in (
            ("plus", "Рисунок +", "#146c64"),
            ("minus", "Рисунок −", "#424fa2"),
        ):
            axis.plot(
                ticks,
                [
                    sample["contrast"]
                    for sample in runs[key]["samples"]
                    if sample["contrast"] is not None
                ],
                color=color,
                label=label,
            )
        shuffled = np.array(
            [
                [
                    sample["contrast"]
                    for sample in runs[f"shuffle-{p}"]["samples"]
                    if sample["contrast"] is not None
                ]
                for p in PERMUTATIONS
            ]
        )
        axis.fill_between(
            ticks,
            shuffled.min(axis=0),
            shuffled.max(axis=0),
            color="#777782",
            alpha=0.25,
            label="Четыре перемешивания",
        )
        axis.axhline(0, color="#666677", linewidth=0.8)
        axis.axvspan(LATE, 400, color="#777782", alpha=0.08)
        axis.set(title=f"Донор {seed}", xlabel="Тик после переноса", ylim=(-0.85, 0.85))
        axis.grid(axis="y", alpha=0.2)
    grid[0].set_ylabel("Разность долей X у потомков")
    grid[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Чтение родительского рисунка после разделения")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
