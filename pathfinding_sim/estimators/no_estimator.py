"""Passthrough / raw measurement estimator."""

from __future__ import annotations

from pathfinding_sim.estimators.base_estimator import BaseEstimator
from pathfinding_sim.robot.robot_state import ControlCommand, Measurement, RobotState


class NoEstimator(BaseEstimator):
    name = "none"

    def __init__(self) -> None:
        self._true: RobotState | None = None
        self._measurement: Measurement | None = None

    def set_true_state(self, state: RobotState) -> None:
        self._true = state.copy()

    def predict(self, control: ControlCommand, dt: float) -> None:
        pass

    def update(self, measurement: Measurement) -> None:
        self._measurement = measurement

    def get_state(self) -> RobotState:
        if self._measurement is not None:
            s = RobotState()
            s.x = self._measurement.x
            s.y = self._measurement.y
            return s
        if self._true is not None:
            return self._true.copy()
        return RobotState()

    def reset(self, initial: RobotState | None = None) -> None:
        self._true = initial.copy() if initial else None
        self._measurement = None
