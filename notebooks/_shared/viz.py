"""Matplotlib visualization helpers for notebook learning."""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from pathfinding_sim.maps.grid_map import Cell, GridMap

FREE_COLOR = "#f5f5f5"
WALL_COLOR = "#2c3e50"
WATER_COLOR = "#2f9ed8"
VISITED_COLOR = "#aed6f1"
FRONTIER_COLOR = "#f9e79f"
PATH_COLOR = "#e74c3c"
START_COLOR = "#27ae60"
GOAL_COLOR = "#8e44ad"
TARGET_COLOR = "#e67e22"

_GRID_CMAP = ListedColormap([FREE_COLOR, WALL_COLOR, WATER_COLOR])
_GRID_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], _GRID_CMAP.N)


def setup_notebook_path() -> None:
    """Ensure notebooks/ is on sys.path so `_shared` imports work."""
    import sys
    from pathlib import Path

    here = Path.cwd().resolve()
    candidates = [here, here.parent]
    for base in candidates:
        shared = base / "notebooks" / "_shared"
        if shared.is_dir():
            nb_root = str(base / "notebooks")
            if nb_root not in sys.path:
                sys.path.insert(0, nb_root)
            return
    raise ImportError(
        "Could not locate notebooks/_shared. Run Jupyter from the project root "
        "or from the notebooks/ directory."
    )


def plot_grid(
    grid: GridMap,
    *,
    start: Cell | None = None,
    goal: Cell | None = None,
    targets: Iterable[Cell] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    ax = ax or plt.gca()
    ax.imshow(grid.grid, cmap=_GRID_CMAP, norm=_GRID_NORM, origin="upper", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, grid.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.rows, 1), minor=True)
    ax.grid(which="minor", color="#bdc3c7", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if start is not None:
        ax.scatter([start[1]], [start[0]], c=START_COLOR, s=120, marker="o", zorder=5, label="start")
    if goal is not None:
        ax.scatter([goal[1]], [goal[0]], c=GOAL_COLOR, s=120, marker="*", zorder=5, label="goal")
    if targets:
        for t in targets:
            ax.scatter([t[1]], [t[0]], c=TARGET_COLOR, s=80, marker="D", zorder=5)
    if title:
        ax.set_title(title)
    return ax


def plot_path(
    path: list[Cell],
    *,
    ax: plt.Axes | None = None,
    color: str = PATH_COLOR,
    label: str | None = "path",
    linewidth: float = 2.0,
) -> plt.Axes:
    ax = ax or plt.gca()
    if len(path) < 2:
        if path:
            ax.scatter([path[0][1]], [path[0][0]], c=color, s=40, zorder=4)
        return ax
    cols = [c for _, c in path]
    rows = [r for r, _ in path]
    ax.plot(cols, rows, color=color, linewidth=linewidth, marker="o", markersize=3, label=label, zorder=4)
    return ax


def plot_search_state(
    grid: GridMap,
    *,
    visited: set[Cell] | None = None,
    frontier: set[Cell] | None = None,
    current: Cell | None = None,
    path: list[Cell] | None = None,
    start: Cell | None = None,
    goal: Cell | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    ax = ax or plt.gca()
    overlay = np.zeros((grid.rows, grid.cols), dtype=float)
    overlay[grid.grid == 1] = np.nan
    if visited:
        for r, c in visited:
            if grid.is_walkable((r, c)):
                overlay[r, c] = 0.35
    if frontier:
        for r, c in frontier:
            if grid.is_walkable((r, c)) and (r, c) not in (visited or set()):
                overlay[r, c] = 0.65
    if current is not None and grid.is_walkable(current):
        overlay[current[0], current[1]] = 0.9
    ax.imshow(grid.grid, cmap=_GRID_CMAP, norm=_GRID_NORM, origin="upper", interpolation="nearest")
    ax.imshow(
        overlay,
        cmap=ListedColormap(["#ffffff00", VISITED_COLOR, FRONTIER_COLOR, "#3498db"]),
        origin="upper",
        interpolation="nearest",
        vmin=0,
        vmax=1,
        alpha=0.85,
    )
    ax.set_xticks(np.arange(-0.5, grid.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.rows, 1), minor=True)
    ax.grid(which="minor", color="#bdc3c7", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if start is not None:
        ax.scatter([start[1]], [start[0]], c=START_COLOR, s=120, marker="o", zorder=5)
    if goal is not None:
        ax.scatter([goal[1]], [goal[0]], c=GOAL_COLOR, s=120, marker="*", zorder=5)
    if path:
        plot_path(path, ax=ax, label=None)
    if title:
        ax.set_title(title)
    return ax
