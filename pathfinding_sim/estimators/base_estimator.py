"""Abstract state estimator."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pathfinding_sim.robot.robot_state import ControlCommand, Measurement, RobotState


class BaseEstimator(ABC):
    name: str = "base"

    @abstractmethod
    def predict(self, control: ControlCommand, dt: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def update(self, measurement: Measurement) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> RobotState:
        raise NotImplementedError

    def reset(self, initial: RobotState | None = None) -> None:
        pass
