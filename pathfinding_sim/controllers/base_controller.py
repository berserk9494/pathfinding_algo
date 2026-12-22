"""Abstract base for path-following controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pathfinding_sim.robot.robot_state import ControlCommand, RobotState


class BaseController(ABC):
    name: str = "base"

    @abstractmethod
    def compute_control(
        self,
        robot_state: RobotState,
        target_waypoint: tuple[float, float],
        dt: float,
    ) -> ControlCommand:
        raise NotImplementedError

    def turn_in_place_rate(self, command: ControlCommand, heading_error: float) -> float:
        """Turning rate while the path follower holds the robot still to face the path.

        Override this if ``command.omega`` is only meaningful together with ``command.v``.
        """
        return command.omega

    def reset(self) -> None:
        pass
