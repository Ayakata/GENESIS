"""Plot a validated reversal and related controls from the M10 report."""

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
    reversals = [
        row
        for row in report["hypotheses"]
        if row["supported"] and row["event"] == "spatial_reversal"
    ]
    candidate = reversals[0]["world"]
    controls = {row["axis"]: row["control"] for row in reversals if row["world"] == candidate}
    labels = {
        "supply_contrast": "Однородная подача",
        "initial_gradient": "Без начального градиента",
        "switching": "Без превращения вариантов",
    }
    colors = ("#146c64", "#aa4826", "#315dae", "#69677c")
    series = [
        (candidate, "Найденный мир"),
        *((world, labels[axis]) for axis, world in controls.items()),
    ]
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for (world, label), color in zip(series, colors, strict=False):
        samples = [run["samples"] for run in report["heldout"][world].values()]
        ticks = [row["tick"] for row in samples[0]]
        contrasts = 100 * np.array([[row["contrast"] for row in run] for run in samples])
        axis.plot(ticks, np.median(contrasts, axis=0), color=color, label=label)
        axis.fill_between(
            ticks, contrasts.min(axis=0), contrasts.max(axis=0), color=color, alpha=0.15
        )
    for threshold in (-25, 25):
        axis.axhline(threshold, color="#686878", linewidth=1, linestyle="--")
    axis.axhline(0, color="#363640", linewidth=0.75)
    axis.axvspan(540, 720, color="black", alpha=0.045)
    axis.set(
        title="Смена пространственного преимущества",
        xlabel="Тик",
        ylabel="Доля B справа минус доля слева, п. п.",
        xlim=(0, 720),
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=9, loc="best")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
