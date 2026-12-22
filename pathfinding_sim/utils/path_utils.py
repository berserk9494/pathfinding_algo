"""Path metrics and post-processing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathfinding_sim.maps.grid_map import Cell, GridMap


def path_cost(grid: GridMap, path: list[Cell], allow_diagonal: bool | None = None) -> float:
    if len(path) < 2:
        return 0.0
    diag = grid.allow_diagonal if allow_diagonal is None else allow_diagonal
    total = 0.0
    for i in range(len(path) - 1):
        r0, c0 = path[i]
        r1, c1 = path[i + 1]
        dr, dc = abs(r1 - r0), abs(c1 - c0)
        if dr + dc == 1:
            total += grid.orthogonal_cost * grid.traversal_costs[path[i + 1]]
        elif dr == 1 and dc == 1 and diag:
            total += grid.diagonal_cost * grid.traversal_costs[path[i + 1]]
        else:
            raise ValueError(f"Non-adjacent or disabled path step: {path[i]} -> {path[i + 1]}")
    return float(total)


def path_clearance_stats(grid: GridMap, path: list[Cell]) -> tuple[float, float]:
    """Minimum and mean Chebyshev distance from path cells to any obstacle."""
    if not path:
        return float("inf"), float("inf")
    distances = grid.obstacle_distances()
    values = [float(distances[cell]) for cell in path]
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("inf"), float("inf")
    return min(finite), sum(finite) / len(finite)


def simplify_collinear(path: list[Cell]) -> list[Cell]:
    """Display-only shortcut; do not use for robot motion (cuts through walls)."""
    if len(path) <= 2:
        return list(path)

    def direction(a: Cell, b: Cell) -> tuple[int, int]:
        return (b[0] - a[0], b[1] - a[1])

    simplified = [path[0]]
    prev_dir = direction(path[0], path[1])
    for i in range(1, len(path) - 1):
        d = direction(path[i], path[i + 1])
        if d != prev_dir:
            simplified.append(path[i])
            prev_dir = d
    simplified.append(path[-1])
    return simplified


def cell_center_xy(cell: Cell) -> tuple[float, float]:
    r, c = cell
    return (c + 0.5, r + 0.5)


def validate_path(grid: GridMap, path: list[Cell]) -> bool:
    """Every cell must be free; each step must not cross an obstacle."""
    if not path:
        return False
    for cell in path:
        if not grid.is_walkable(cell):
            return False
    for i in range(len(path) - 1):
        x0, y0 = cell_center_xy(path[i])
        x1, y1 = cell_center_xy(path[i + 1])
        if not grid.segment_is_walkable(x0, y0, x1, y1):
            return False
    return True


def grid_path_to_waypoints(
    path: list[Cell],
    cell_size: float = 1.0,
) -> list[tuple[float, float]]:
    """Convert grid cells to continuous waypoints at cell centers."""
    return [((c + 0.5) * cell_size, (r + 0.5) * cell_size) for r, c in path]


def estimate_sim_time_sec(
    path: list[Cell],
    max_linear_speed: float,
    slack: float = 2.0,
) -> float:
    """Rough time budget from path length and robot speed."""
    n = max(1, len(path))
    speed = max(0.15, max_linear_speed)
    return max(30.0, (n / speed) * slack)
