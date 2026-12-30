"""Plot matched marker retention and wall recovery after transfer."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    fig, (probe, wall) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for mode, label, color in (
        ("active", "С границей", "#146c64"),
        ("transparent", "Прозрачная", "#4d62a6"),
        ("no_wall", "Без сборки", "#a24a24"),
        ("no_growth", "Без роста", "#80578f"),
    ):
        data = [run["runs"][mode]["samples"] for run in report["results"].values()]
        ticks = [row["tick"] for row in data[0]]
        fractions = 100 * np.array([[row["marker_in_initial_mask"] for row in run] for run in data])
        present = np.array([[row["compartments"] > 0 for row in run] for run in data])
        probe.plot(ticks, np.median(fractions, axis=0), color=color, label=label)
        probe.fill_between(
            ticks, fractions.min(axis=0), fractions.max(axis=0), color=color, alpha=0.1
        )
        if mode != "transparent":
            wall.step(ticks, present.sum(axis=0), where="post", color=color, label=label)
    probe.set(title="Маркер в исходной маске", xlabel="Тик после переноса", ylabel="Доля P, %")
    wall.set(
        title="Сохранённые кадры с компартментом",
        xlabel="Тик после переноса",
        ylabel="Число прогонов из 3",
        ylim=(-0.1, 3.2),
        yticks=[0, 1, 2, 3],
    )
    for axis in (probe, wall):
        axis.grid(axis="y", alpha=0.22)
        axis.legend()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
