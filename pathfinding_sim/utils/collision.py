"""Collision checks for continuous robot motion on the grid."""

from __future__ import annotations

import math

from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.robot.differential_drive_robot import DifferentialDriveRobot
from pathfinding_sim.robot.robot_state import ControlCommand, RobotState


def _substeps_for_motion(v: float, omega: float, dt: float, min_steps: int = 8, max_steps: int = 32) -> int:
    dist = abs(v) * dt + 0.15 * abs(omega) * dt
    return int(max(min_steps, min(max_steps, math.ceil(dist * 12))))


def position_walkable(grid: GridMap, x: float, y: float) -> bool:
    return grid.is_position_walkable(x, y)


def motion_is_walkable(
    grid: GridMap,
    before: RobotState,
    after: RobotState,
) -> bool:
    if not position_walkable(grid, after.x, after.y):
        return False
    if not grid.segment_is_walkable(before.x, before.y, after.x, after.y):
        return False
    # Midpoint catches fast steps that leap over thin walls
    mx = 0.5 * (before.x + after.x)
    my = 0.5 * (before.y + after.y)
    return position_walkable(grid, mx, my)


def apply_control_with_collision(
    robot: DifferentialDriveRobot,
    grid: GridMap,
    cmd: ControlCommand,
    dt: float,
    substeps: int | None = None,
) -> bool:
    """Integrate motion in substeps; block entry into obstacle cells."""
    n = substeps or _substeps_for_motion(cmd.v, cmd.omega, dt)
    sub_dt = dt / n
    collided = False

    for _ in range(n):
        before = robot.get_state()
        robot.apply_control(cmd, sub_dt)
        after = robot.get_state()

        if not motion_is_walkable(grid, before, after):
            robot.reset(before)
            collided = True
            break

    if collided:
        s = robot.get_state()
        s.linear_velocity = 0.0
        s.angular_velocity = 0.0
        robot.reset(s)

    return collided


def can_drive_toward(
    grid: GridMap,
    x: float,
    y: float,
    tx: float,
    ty: float,
) -> bool:
    """Whether a straight move toward (tx, ty) stays out of walls."""
    if not position_walkable(grid, x, y):
        return False
    return grid.segment_is_walkable(x, y, tx, ty)
