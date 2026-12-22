"""Simple pure pursuit controller."""

from __future__ import annotations

import math

from pathfinding_sim.controllers.base_controller import BaseController
from pathfinding_sim.robot.robot_state import ControlCommand, RobotState
from pathfinding_sim.utils.geometry import wrap_angle

_TURN_IN_PLACE_GAIN = 2.5  # rad/s of turning per radian of heading error


class PurePursuitController(BaseController):
    name = "pure_pursuit"

    def __init__(
        self,
        lookahead: float = 0.5,
        max_linear_speed: float = 1.0,
        max_angular_speed: float = 2.0,
    ) -> None:
        self.lookahead = lookahead
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed

    def compute_control(
        self,
        robot_state: RobotState,
        target_waypoint: tuple[float, float],
        dt: float,
    ) -> ControlCommand:
        tx, ty = target_waypoint
        dx, dy = tx - robot_state.x, ty - robot_state.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return ControlCommand(v=0.0, omega=0.0)

        # Curvature toward waypoint at lookahead distance
        heading_error = wrap_angle(math.atan2(dy, dx) - robot_state.theta)
        ld = max(self.lookahead, dist)
        curvature = 2.0 * math.sin(heading_error) / ld
        speed_scale = 1.0
        if abs(heading_error) > 0.8:
            speed_scale = max(0.1, math.cos(abs(heading_error)) ** 2)
        v = min(self.max_linear_speed, dist) * speed_scale
        omega = max(-self.max_angular_speed, min(self.max_angular_speed, v * curvature))
        return ControlCommand(v=v, omega=omega)

    def turn_in_place_rate(self, command: ControlCommand, heading_error: float) -> float:
        # omega follows an arc driven at speed v. With v held at zero it would be
        # far too slow, especially for a distant target, so steer by angle instead.
        return _TURN_IN_PLACE_GAIN * heading_error
