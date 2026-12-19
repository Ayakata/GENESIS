"""Plot relative variant abundance in the saved spatial controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from genesis.viewer.recording import Recording

from .model import SEEDS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    figure = Figure(figsize=(10.5, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    panels = (
        ("mosaic", 0, "Mixed start"),
        ("mosaic", -1, "Resource mosaic"),
        ("swapped", -1, "Affinities swapped"),
        ("uniform", -1, "Uniform resources"),
        ("equal", -1, "Equal affinities"),
        ("rare_a", -1, "A starts at 1%"),
    )
    for axis, (mode, index, label) in zip(axes.flat, panels, strict=True):
        run = Recording(args.experiment / f"{SEEDS[0]}-{mode}")
        frame = run.load_frame(index)
        a = frame.layers["Компонент A"]
        b = frame.layers["Компонент B"]
        share = np.divide(a, a + b, out=np.zeros_like(a), where=(a + b) > 0)
        image = axis.imshow(share, vmin=0, vmax=1, cmap="BrBG", interpolation="nearest")
        axis.set_axis_off()
        axis.set_title(f"{label} · tick {frame.tick}", fontsize=10)
    figure.colorbar(image, ax=axes, shrink=0.82, label="Local fraction of A")
    figure.suptitle("Genesis M07 | Resource niches in a shared reactor")
    figure.savefig(args.output, dpi=160)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
