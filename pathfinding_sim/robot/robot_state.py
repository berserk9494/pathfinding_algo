"""Robot state and control command types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    linear_velocity: float = 0.0
    angular_velocity: float = 0.0

    def copy(self) -> RobotState:
        return RobotState(
            x=self.x,
            y=self.y,
            theta=self.theta,
            linear_velocity=self.linear_velocity,
            angular_velocity=self.angular_velocity,
        )


@dataclass
class ControlCommand:
    v: float = 0.0
    omega: float = 0.0


@dataclass
class Measurement:
    x: float
    y: float
