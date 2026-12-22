"""Noisy position sensor."""

from __future__ import annotations

import random

from pathfinding_sim.robot.robot_state import Measurement, RobotState


class PositionSensor:
    def __init__(self, noise_std: float = 0.05, seed: int | None = None) -> None:
        self.noise_std = noise_std
        self._rng = random.Random(seed)

    def set_noise_std(self, noise_std: float) -> None:
        self.noise_std = noise_std

    def read(self, true_state: RobotState) -> Measurement:
        if self.noise_std <= 0:
            return Measurement(x=true_state.x, y=true_state.y)
        nx = self._rng.gauss(0, self.noise_std)
        ny = self._rng.gauss(0, self.noise_std)
        return Measurement(
            x=true_state.x + nx,
            y=true_state.y + ny,
        )
