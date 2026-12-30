"""Plot recorded emergence and extinction across the matched starts."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from genesis.viewer.recording import Recording

from .model import SEEDS
from .observe import EXTINCTION

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.runs / "report.json").read_text(encoding="utf-8"))
    fig, grid = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    for row, (start, name) in enumerate(
        (("fluctuations", "Гладкие возмущения"), ("scattered", "Разбросанные клетки"))
    ):
        recording = Recording(args.runs / f"{SEEDS[0]}-{start}-uniform")
        for column, tick in enumerate((0, 600, 1600)):
            frame = recording.load_frame(tick // 40)
            axis = grid[row, column]
            v, m = (frame.layers[f"Компонент {key}"] for key in "VM")
            panel = axis.imshow(v, vmin=0, vmax=3.0, cmap="magma")
            if m.min() < 0.16 < m.max():
                axis.contour(m, levels=[0.16], colors=["#54dad1"], linewidths=0.8)
            axis.set(xticks=[], yticks=[])
            if column == 0:
                axis.set_ylabel(name)
            if row == 0:
                axis.set_title(f"Тик {frame.tick}")
    fig.colorbar(panel, ax=grid, extend="max", label="Количество V", shrink=0.83)
    fig.suptitle("Одинаковая масса V и однородная подача · seed 93101")
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "fields.png", dpi=150)
    plt.close(fig)

    fig, (mass, count) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for start, label, color in (
        ("seeded", "Затравка", "#146c64"),
        ("scattered", "Разброс", "#9d3c26"),
        ("fluctuations", "Возмущения", "#3b57a6"),
        ("uniform", "Равномерно", "#80578f"),
    ):
        data = [report["results"][f"{seed}-{start}-uniform"]["samples"] for seed in SEEDS]
        ticks = [row["tick"] for row in data[0]]
        for axis, key in ((mass, "v_mass"), (count, "enclosures")):
            values = np.array([[row[key] for row in run] for run in data])
            axis.plot(ticks, np.median(values, axis=0), color=color, label=label)
            axis.fill_between(
                ticks, values.min(axis=0), values.max(axis=0), color=color, alpha=0.13
            )
    mass.set(title="Масса V", ylabel="Количество вещества", ylim=(0, 5000))
    mass.set_yscale("symlog", linthresh=EXTINCTION)
    mass.axhline(EXTINCTION, color="#666666", linewidth=1, linestyle="--")
    count.set(title="Замкнутые области с пятном", ylabel="Число областей")
    for axis in (mass, count):
        axis.set(xlabel="Тик")
        axis.grid(axis="y", alpha=0.22)
    mass.legend()
    fig.savefig(args.output / "trajectories.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
