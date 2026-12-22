"""Path-constrained control helpers (stay in corridor, no corner cutting)."""

from __future__ import annotations

import math

from pathfinding_sim.controllers.base_controller import BaseController
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.robot.robot_state import ControlCommand, RobotState
from pathfinding_sim.utils.collision import can_drive_toward
from pathfinding_sim.utils.geometry import heading_to_point, wrap_angle

# 8 grid directions: E, NE, N, NW, W, SW, S, SE (continuous headings)
EIGHT_WAY_HEADINGS = tuple(
    math.atan2(dy, dx) for dx, dy in (
        (1, 0), (1, 1), (0, 1), (-1, 1),
        (-1, 0), (-1, -1), (0, -1), (1, -1),
    )
)


def _desired_heading_4way(dx: float, dy: float) -> float:
    if abs(dx) >= abs(dy):
        return 0.0 if dx >= 0 else math.pi
    return math.pi / 2 if dy >= 0 else -math.pi / 2


def _desired_heading_8way(dx: float, dy: float) -> float:
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    angle = math.atan2(dy, dx)
    return min(EIGHT_WAY_HEADINGS, key=lambda h: abs(wrap_angle(angle - h)))


def compute_path_constrained_control(
    controller: BaseController,
    grid: GridMap,
    robot_state: RobotState,
    target: tuple[float, float],
    dt: float,
    max_angular_speed: float,
    max_linear_speed: float,
    heading_align_threshold: float = 0.12,
    eight_way: bool = True,
) -> ControlCommand:
    """Selected controller with collision-aware rotate-only fallback."""
    tx, ty = target
    cmd = controller.compute_control(robot_state, target, dt)
    cmd.v = max(0.0, min(max_linear_speed, cmd.v))
    cmd.omega = max(-max_angular_speed, min(max_angular_speed, cmd.omega))
    desired_heading = heading_to_point(robot_state.x, robot_state.y, tx, ty)
    heading_error = wrap_angle(desired_heading - robot_state.theta)
    # Rotate almost into the new path direction before translating. With a
    # distant lookahead target this prevents a fast, wide arc at cell corners.
    if abs(heading_error) > heading_align_threshold:
        omega = controller.turn_in_place_rate(cmd, heading_error)
        if abs(omega) < 0.05:
            omega = 2.5 * heading_error
        omega = max(-max_angular_speed, min(max_angular_speed, omega))
        return ControlCommand(v=0.0, omega=omega)
    if not can_drive_toward(grid, robot_state.x, robot_state.y, tx, ty):
        dx, dy = tx - robot_state.x, ty - robot_state.y
        desired_heading = (
            _desired_heading_8way(dx, dy) if eight_way else heading_to_point(
                robot_state.x, robot_state.y, tx, ty,
            )
        )
        err = wrap_angle(desired_heading - robot_state.theta)
        if abs(err) < 0.08:
            err = 0.25 if err >= 0 else -0.25
        omega = max(-max_angular_speed, min(max_angular_speed, 2.5 * err))
        return ControlCommand(v=0.0, omega=omega)

    return cmd


def initial_path_heading(
    from_xy: tuple[float, float],
    to_xy: tuple[float, float],
    eight_way: bool = True,
) -> float:
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    if eight_way:
        return _desired_heading_8way(dx, dy)
    return _desired_heading_4way(dx, dy)
