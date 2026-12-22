"""Matplotlib drawing helpers — single grid coordinate system.

`draw_grid` renders only the base occupancy image; all path/robot/trail
overlays are drawn by `MainTab._plot_overlays` so they can update without a
full redraw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.image import AxesImage

    from pathfinding_sim.maps.grid_map import Cell


def cell_center(row: int, col: int) -> tuple[float, float]:
    return (col + 0.5, row + 0.5)


def display_to_cell(
    x: float | None,
    y: float | None,
    rows: int,
    cols: int,
) -> Cell | None:
    if x is None or y is None:
        return None
    col = int(np.floor(x + 1e-9))
    row = int(np.floor(y + 1e-9))
    if 0 <= row < rows and 0 <= col < cols:
        return (row, col)
    return None


def search_animation_counts(
    step: int,
    expanded_count: int,
    path_count: int,
) -> tuple[int, int]:
    """Split one animation timeline into search and path-reconstruction phases."""
    step = max(0, int(step))
    expanded_count = max(0, int(expanded_count))
    path_count = max(0, int(path_count))
    shown_expanded = min(step, expanded_count)
    shown_path = min(max(0, step - expanded_count), path_count)
    return shown_expanded, shown_path


def render_display_buffer(
    grid: np.ndarray,
    max_display_cells: int,
) -> tuple[np.ndarray, int, int]:
    rows, cols = grid.shape
    if rows * cols <= max_display_cells:
        return grid, 1, 1
    step = int(np.ceil(np.sqrt((rows * cols) / max_display_cells)))
    return grid[::step, ::step], step, step


@dataclass
class GridDrawState:
    rows: int = 0
    cols: int = 0
    step_r: int = 1
    step_c: int = 1
    display: np.ndarray | None = None


def update_grid_image(
    image: AxesImage,
    state: GridDrawState,
    grid: np.ndarray,
    max_display_cells: int,
) -> GridDrawState:
    display, sr, sc = render_display_buffer(grid, max_display_cells)
    rows, cols = grid.shape
    if state.display is None or state.display.shape != display.shape:
        state = GridDrawState(rows=rows, cols=cols, step_r=sr, step_c=sc, display=display.copy())
    else:
        np.copyto(state.display, display)
        state.rows, state.cols, state.step_r, state.step_c = rows, cols, sr, sc
    image.set_data(state.display)
    return state


def draw_grid(
    ax: Axes,
    grid: np.ndarray,
    max_display_cells: int = 2_000_000,
    background: np.ndarray | None = None,
) -> tuple[int, int, int, int, GridDrawState, AxesImage | None]:
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    display, step_r, step_c = render_display_buffer(grid, max_display_cells)
    state = GridDrawState(rows=rows, cols=cols, step_r=step_r, step_c=step_c, display=display.copy())

    ax.clear()
    from matplotlib.colors import BoundaryNorm, ListedColormap

    if background is not None:
        ax.imshow(
            background,
            interpolation="bilinear",
            aspect="equal",
            origin="upper",
            extent=[0, cols, rows, 0],
            zorder=0,
        )
        terrain_cmap = ListedColormap([
            (1.0, 1.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.18, 0.62, 0.85, 0.0),
        ])
    else:
        terrain_cmap = ListedColormap(["white", "#202020", "#2f9ed8"])
    terrain_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], terrain_cmap.N)
    im = ax.imshow(
        state.display,
        cmap=terrain_cmap,
        norm=terrain_norm,
        interpolation="nearest",
        aspect="equal",
        origin="upper",
        extent=[0, cols, rows, 0],
        zorder=1,
    )
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_autoscale_on(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    return rows, cols, step_r, step_c, state, im
