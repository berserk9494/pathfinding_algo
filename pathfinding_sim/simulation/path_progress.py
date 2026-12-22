"""Track robot progress along the planned cell path."""

from __future__ import annotations

import math

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.utils.collision import can_drive_toward
from pathfinding_sim.utils.path_utils import grid_path_to_waypoints


def straight_run_end(path: list[Cell], start: int) -> int:
    """Last index of the straight run that the robot is on when targeting ``start``."""
    last = len(path) - 1
    if last < 1:
        return last
    first = max(start, 1)
    direction = (path[first][0] - path[first - 1][0], path[first][1] - path[first - 1][1])
    end = first
    while end < last:
        step = (path[end + 1][0] - path[end][0], path[end + 1][1] - path[end][1])
        if step != direction:
            break
        end += 1
    return end


def waypoint_indices(path: list[Cell], waypoints: list[Cell]) -> list[int]:
    """Path index at which each waypoint is reached when visited in order."""
    indices: list[int] = []
    position = 0
    for waypoint in waypoints:
        position = path.index(waypoint, position)
        indices.append(position)
    return indices


def nearest_path_index(
    path: list[Cell], x: float, y: float, start: int = 0, stop: int | None = None,
) -> int:
    """Index of the path cell nearest to (x, y) within ``path[start:stop]``."""
    best_i = start
    best_d = math.inf
    for i in range(start, len(path) if stop is None else min(stop, len(path))):
        wx, wy = grid_path_to_waypoints([path[i]])[0]
        d = math.hypot(x - wx, y - wy)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def follow_target_index(
    path: list[Cell], x: float, y: float, tolerance: float, current: int = 0,
) -> int:
    """Index of the path cell the robot should drive toward next.

    Only the straight run around ``current`` is searched. A path through targets
    may visit a cell more than once, so a search of the whole path could match
    the wrong visit and the robot would never advance past it.
    """
    if not path:
        return 0
    current = max(0, min(current, len(path) - 1))
    # One cell past the run lets a slightly off-center robot get around a corner.
    stop = straight_run_end(path, current) + 2
    i = nearest_path_index(path, x, y, max(0, current - 1), stop)
    wx, wy = grid_path_to_waypoints([path[i]])[0]
    if i < len(path) - 1 and math.hypot(x - wx, y - wy) <= tolerance:
        return i + 1
    return i


def straight_lookahead_target(
    grid: GridMap,
    path: list[Cell],
    x: float,
    y: float,
    start_index: int,
    lookahead_cells: int,
) -> tuple[tuple[float, float], int]:
    """Choose the farthest visible cell on the current straight path run.

    Stopping at the next direction change prevents the robot from cutting a
    planned corner or bypassing deliberately expensive terrain. The final
    line-of-sight check keeps the target safe if the robot is off-center.
    """
    if not path:
        raise ValueError("Path cannot be empty")
    start = max(0, min(int(start_index), len(path) - 1))
    end = min(straight_run_end(path, start), start + max(1, int(lookahead_cells)) - 1)

    for index in range(end, start - 1, -1):
        target = grid_path_to_waypoints([path[index]])[0]
        if can_drive_toward(grid, x, y, *target):
            return target, index
    return grid_path_to_waypoints([path[start]])[0], start


def find_reachable_target(
    grid: GridMap,
    path: list[Cell],
    x: float,
    y: float,
    start_index: int,
) -> tuple[tuple[float, float], int] | None:
    """Next path cell center reachable by a straight segment from the robot."""
    for i in range(start_index, len(path)):
        tx, ty = grid_path_to_waypoints([path[i]])[0]
        if can_drive_toward(grid, x, y, tx, ty):
            return (tx, ty), i
    return None
