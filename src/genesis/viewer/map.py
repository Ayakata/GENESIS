"""Canvas geometry and field rendering independent of Tk."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from genesis.chemistry.display import Scale

from .recording import Frame


@dataclass(frozen=True)
class Viewport:
    width: int
    height: int
    columns: int
    rows: int
    left: int
    top: int

    @classmethod
    def fit(cls, width: int, height: int, columns: int, rows: int) -> Viewport:
        scale = min(width / columns, height / rows)
        fitted_width = max(1, round(columns * scale))
        fitted_height = max(1, round(rows * scale))
        return cls(
            fitted_width,
            fitted_height,
            columns,
            rows,
            (width - fitted_width) // 2,
            (height - fitted_height) // 2,
        )

    def cell(self, x: int, y: int) -> tuple[int, int] | None:
        dx, dy = x - self.left, y - self.top
        if 0 <= dx < self.width and 0 <= dy < self.height:
            return (
                (2 * dx + 1) * self.columns // (2 * self.width),
                (2 * dy + 1) * self.rows // (2 * self.height),
            )
        return None

    def center(self, x: int, y: int) -> tuple[float, float]:
        return (
            self.left + (x + 0.5) * self.width / self.columns,
            self.top + (y + 0.5) * self.height / self.rows,
        )


def render(
    frame: Frame, layer: str, view: Viewport, *, limits: Scale | None = None
) -> tuple[bytes, float, float]:
    """Render a PPM image with a dark sea, scalable land shading and agent marks."""
    data = frame.layers[layer]
    if limits is None:
        ground = data[frame.land]
        limits = (float(ground.min()), float(ground.max())) if ground.size else (0.0, 0.0)
    low, high = limits
    xx = (2 * np.arange(view.width) + 1) * view.columns // (2 * view.width)
    yy = (2 * np.arange(view.height) + 1) * view.rows // (2 * view.height)
    values = data[np.ix_(yy, xx)]
    normalized = (values - low) / (high - low) if high > low else np.full(values.shape, 0.5)
    palette = np.array([[36, 57, 48], [52, 127, 93], [209, 229, 134]])
    shade = np.clip(normalized, 0, 1)
    color = np.stack(
        [np.interp(shade, (0.0, 0.55, 1.0), palette[:, channel]) for channel in range(3)],
        axis=-1,
    ).astype(np.uint8)
    color[~frame.land[np.ix_(yy, xx)]] = (17, 33, 50)
    ax = ((frame.x.astype(np.float64) + 0.5) * view.width / view.columns).astype(np.intp)
    ay = ((frame.y.astype(np.float64) + 0.5) * view.height / view.rows).astype(np.intp)
    radius = min(3, max(0, int(min(view.width / view.columns, view.height / view.rows) / 4)))
    for offset in range(-radius, radius + 1):
        color[np.clip(ay + offset, 0, view.height - 1), ax] = (255, 195, 91)
        color[ay, np.clip(ax + offset, 0, view.width - 1)] = (255, 195, 91)
    return f"P6\n{view.width} {view.height}\n255\n".encode() + color.tobytes(), low, high
