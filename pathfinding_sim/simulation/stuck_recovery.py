"""Back up along the path after a collision before retrying."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pathfinding_sim.maps.grid_map import Cell
from pathfinding_sim.utils.path_utils import grid_path_to_waypoints


@dataclass(frozen=True)
class RecoveryState:
    active: bool = False
    target_xy: tuple[float, float] | None = None
    resume_index: int = 0


def back_index(current: int, back_cells: int) -> int:
    return max(0, current - back_cells)


def recovery_target_for_path(
    path: list[Cell],
    current_path_index: int,
    back_cells: int,
) -> tuple[tuple[float, float], int]:
    """Return (xy target, path index to resume from) after backing up."""
    idx = back_index(current_path_index, back_cells)
    return grid_path_to_waypoints([path[idx]])[0], idx


def is_at_target(x: float, y: float, target: tuple[float, float], tolerance: float) -> bool:
    return math.hypot(x - target[0], y - target[1]) <= tolerance
