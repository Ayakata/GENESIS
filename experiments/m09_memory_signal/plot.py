"""Plot the retained state, propagation and controls from saved M09 runs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from genesis.viewer.recording import Recording

from .model import DISTANCES, INTERVAL, LATE, RECEIVERS, RESPONSE, SEEDS, SENDER, STEPS

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

COLORS = ("#146c64", "#a24a24", "#315dae")
MEMORY_MODES = ("active", "no_feedback", "weak_pulse", "no_pulse")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.runs / "report.json").read_text(encoding="utf-8"))
    runs = [report["runs"][str(seed)] for seed in SEEDS]
    ticks = [row["tick"] for row in runs[0]["active"]["samples"]]
    args.output.mkdir(parents=True, exist_ok=True)

    fig, (memory, signal) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    labels = ("Сильный импульс", "Без обратной связи", "Слабый импульс", "Без импульса")
    for mode, label, color in zip(MEMORY_MODES, labels, (*COLORS, "#69677c"), strict=True):
        samples = [[row["memory"] for row in run[mode]["samples"]] for run in runs]
        memory.plot(ticks, 100 * np.median(samples, axis=0), color=color, label=label)
    memory.set(title="Состояние источника", ylabel="Доля X, %")
    memory.legend(fontsize=9, loc="center right")

    for index, (distance, color) in enumerate(zip(DISTANCES, COLORS, strict=True)):
        samples = [[row["responses"][index] for row in run["active"]["samples"]] for run in runs]
        signal.plot(
            ticks, 100 * np.median(samples, axis=0), color=color, label=f"{distance} клеток"
        )
    signal.axhline(100 * RESPONSE, color="#686878", linewidth=1, linestyle="--")
    signal.set(title="Отклик на разных расстояниях", ylabel="Доля O, %")
    signal.legend(fontsize=9, loc="center right")
    for axis in (memory, signal):
        axis.set(xlabel="Тик", ylim=(-3, 100), xlim=(0, STEPS))
        axis.grid(axis="y", alpha=0.25)
        axis.axvspan(LATE, STEPS, color="black", alpha=0.045)
    fig.savefig(args.output / "time-series.png", dpi=150)
    plt.close(fig)

    recording = Recording(args.runs / f"{SEEDS[0]}-active")
    fig, axes = plt.subplots(3, 3, figsize=(11, 4.7), layout="constrained")
    for column, tick in enumerate((30, 240, STEPS)):
        frame = recording.load_frame(tick // INTERVAL)
        axes[0, column].set_title(f"Тик {frame.tick}", fontsize=11)
        for row, (name, label, color, limit) in enumerate(
            (
                ("X", "Состояние X", "viridis", 1),
                ("S", "Сигнал S", "magma", 0.6),
                ("O", "Отклик O", "cividis", 1),
            ),
        ):
            axis = axes[row, column]
            image = axis.imshow(frame.layers[f"Компонент {name}"], cmap=color, vmin=0, vmax=limit)
            axis.set(xticks=[], yticks=[])
            if column == 0:
                axis.set_ylabel(label)
            for region in (SENDER, *RECEIVERS):
                x = region[1]
                axis.plot([x.start - 0.5, x.stop - 0.5], [1, 1], color="white", linewidth=1.2)
            if column == 2:
                fig.colorbar(
                    image,
                    ax=axes[row, :],
                    location="right",
                    shrink=0.83,
                    extend="max" if name == "S" else "neither",
                )
    fig.suptitle("Запись состояния, перенос сигнала и отклик", fontsize=15)
    fig.savefig(args.output / "fields.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
