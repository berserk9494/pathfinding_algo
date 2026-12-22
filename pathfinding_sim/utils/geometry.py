"""2D geometry helpers for grid and robot coordinates."""

from __future__ import annotations

import math


def euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def heading_to_point(x: float, y: float, tx: float, ty: float) -> float:
    return math.atan2(ty - y, tx - x)


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def cell_center(row: int, col: int) -> tuple[float, float]:
    """Continuous (x, y) at cell center; x=col, y=row convention for plotting."""
    return (col + 0.5, row + 0.5)
