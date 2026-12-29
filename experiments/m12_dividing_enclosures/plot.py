"""Plot wall evolution and the distribution of the initial passive marker."""

import argparse
from pathlib import Path

import matplotlib

from genesis.viewer.recording import Recording

from .observe import WALL_THRESHOLD

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recording = Recording(args.run)
    indices = {ref.tick: index for index, ref in enumerate(recording.snapshots)}
    fig, grid = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    for column, tick in enumerate((1200, 1700, 3200)):
        frame = recording.load_frame(indices[tick])
        m, p, v = (frame.layers[f"Компонент {name}"] for name in "MPV")
        grid[0, column].set_title(f"Тик {tick}")
        for row, (field, palette, maximum) in enumerate(((v, "magma", 3.2), (p, "cividis", 0.18))):
            axis = grid[row, column]
            image = axis.imshow(field, cmap=palette, vmin=0, vmax=maximum)
            axis.contour(m, levels=[WALL_THRESHOLD], colors=["#54dad1"], linewidths=0.8)
            axis.set(xticks=[], yticks=[])
            if column == 2:
                label = "Пятна V" if row == 0 else "Пассивный маркер P"
                fig.colorbar(image, ax=grid[row], label=label, extend="max", shrink=0.82)
    fig.suptitle("Разделение компартментов с пятнами · seed 92201", fontsize=15)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
