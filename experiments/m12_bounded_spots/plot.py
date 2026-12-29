"""Plot the measured spot field and retained marker with the wall contour."""

import argparse
from pathlib import Path

import matplotlib

from genesis.viewer.recording import Recording

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    active = Recording(args.runs / "91201-active")
    transparent = Recording(args.runs / "91201-transparent")
    frames = {ref.tick: index for index, ref in enumerate(active.snapshots)}
    fig, grid = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    for column, tick in enumerate((60, 1200, 3600)):
        frame = active.load_frame(frames[tick])
        axis = grid[0, column]
        spot = axis.imshow(frame.layers["Компонент V"], cmap="magma", vmin=0, vmax=0.4)
        axis.contour(frame.layers["Компонент M"], levels=[0.50], colors=["#51d4cf"], linewidths=0.8)
        axis.set_title(f"Тик {tick}")
    fig.colorbar(spot, ax=grid[0], shrink=0.8, extend="max", label="Количество V")
    for column, (recording, title) in enumerate(
        ((active, "Граница удерживает P"), (transparent, "Прозрачная граница"))
    ):
        frame = recording.load_frame(len(recording.snapshots) - 1)
        axis = grid[1, column]
        probe = axis.imshow(frame.layers["Компонент P"], cmap="cividis", vmin=0, vmax=0.012)
        axis.contour(frame.layers["Компонент M"], levels=[0.50], colors=["#51d4cf"], linewidths=0.8)
        axis.set_title(title)
    grid[1, 2].set_visible(False)
    fig.colorbar(probe, ax=grid[1], shrink=0.8, extend="max", label="Количество P на тике 3600")
    for axis in grid.flat:
        axis.set(xticks=[], yticks=[])
    fig.suptitle("Деление пятен внутри общей границы · seed 91201")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
