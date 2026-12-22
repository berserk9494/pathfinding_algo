"""Unicycle / differential-drive kinematic model."""

from __future__ import annotations

import math

from pathfinding_sim.robot.robot_state import ControlCommand, RobotState


class DifferentialDriveRobot:
    """
    Kinematic update (unicycle model):
        x     += v * cos(theta) * dt
        y     += v * sin(theta) * dt
        theta += omega * dt
    """

    def __init__(self, state: RobotState | None = None) -> None:
        self._state = state.copy() if state else RobotState()

    def reset(self, state: RobotState) -> None:
        self._state = state.copy()

    def get_state(self) -> RobotState:
        return self._state.copy()

    def apply_control(self, cmd: ControlCommand, dt: float) -> None:
        s = self._state
        s.linear_velocity = cmd.v
        s.angular_velocity = cmd.omega
        s.x += cmd.v * math.cos(s.theta) * dt
        s.y += cmd.v * math.sin(s.theta) * dt
        s.theta += cmd.omega * dt
        while s.theta > math.pi:
            s.theta -= 2 * math.pi
        while s.theta < -math.pi:
            s.theta += 2 * math.pi
