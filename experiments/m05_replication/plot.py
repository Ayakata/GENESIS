"""Render comparable V fields from a saved replication experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from genesis.viewer.recording import Recording


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recording = Recording(args.run)
    frames = {ref.tick: index for index, ref in enumerate(recording.snapshots)}
    figure = Figure(figsize=(10.5, 3.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 4)
    for axis, tick in zip(axes, (0, 1100, 2300, 3000), strict=True):
        frame = recording.load_frame(frames[tick])
        image = axis.imshow(
            frame.layers["Компонент V"], cmap="magma", vmin=0, vmax=0.36, interpolation="nearest"
        )
        axis.set_title(f"Tick {tick}")
        axis.set_axis_off()
    figure.colorbar(image, ax=axes, shrink=0.75, label="Amount of V per cell")
    figure.savefig(args.output, dpi=160)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
