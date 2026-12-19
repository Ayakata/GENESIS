"""Plot saved M08 snapshots and passive-probe leakage."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from genesis.viewer.recording import Recording

from .model import SEEDS

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

MODES = ("sealed", "gap", "transparent", "no_assembly", "uniform")
LABELS = ("Замкнутая", "С проёмом", "Прозрачная", "Без сборки", "Однородная")
COLORS = ("#156c63", "#a74b29", "#315dae", "#69677c", "#915889")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.runs / "report.json").read_text(encoding="utf-8"))
    seed = SEEDS[0]
    fig, grid = plt.subplots(2, 5, figsize=(14, 6), layout="constrained")
    for column, (mode, label) in enumerate(zip(MODES, LABELS, strict=True)):
        recording = Recording(args.runs / f"{seed}-{mode}")
        frame = recording.load_frame(len(recording.snapshots) - 1)
        grid[0, column].set_title(label, fontsize=12)
        for row, name, color, high in (
            (0, "M", "magma", 3.5),
            (1, "P", "cividis", 0.06),
        ):
            axis = grid[row, column]
            image = axis.imshow(frame.layers[f"Компонент {name}"], cmap=color, vmin=0, vmax=high)
            axis.set(xticks=[], yticks=[])
            if column == 0:
                axis.set_ylabel("Материал границы M" if row == 0 else "Пассивный маркер P")
        # Use the same concentration scale for every condition in the row.
        if column == len(MODES) - 1:
            fig.colorbar(image, ax=grid[1, :], location="right", shrink=0.83, extend="max")
            fig.colorbar(grid[0, -1].images[0], ax=grid[0, :], location="right", shrink=0.83)
    fig.suptitle(f"Сборка границы и распределение маркера · тик 600 · seed {seed}", fontsize=16)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "fields.png", dpi=150)
    plt.close(fig)

    fig, grid_leak = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, key, title in (
        (grid_leak[0], "core_fraction", "Ядро · радиус ≤ 9"),
        (grid_leak[1], "exterior_fraction", "Внешняя зона · радиус ≥ 16"),
    ):
        for mode, label, color in zip(MODES, LABELS, COLORS, strict=True):
            samples = [report["runs"][str(seed)][mode]["samples"] for seed in SEEDS]
            series = 100 * np.array([[sample[key] for sample in run] for run in samples])
            ticks = [sample["tick"] for sample in samples[0]]
            axis.plot(
                ticks,
                np.median(series, axis=0),
                color=color,
                label=label,
                linestyle="--" if mode == "no_assembly" else "-",
            )
            axis.fill_between(
                ticks, series.min(axis=0), series.max(axis=0), color=color, alpha=0.15
            )
        axis.set(xlabel="Тик", ylabel="Доля маркера, %", title=title, ylim=(-2, 104))
        axis.grid(axis="y", alpha=0.25)
        axis.axvspan(300, 600, color="black", alpha=0.035)
    grid_leak[1].legend(loc="upper left", fontsize=9)
    fig.savefig(args.output / "retention.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
