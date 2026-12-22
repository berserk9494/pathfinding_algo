"""2D position Kalman filter with constant-velocity model.

State vector: [x, y, vx, vy]^T
Measurement: [x, y]
"""

from __future__ import annotations

import math

import numpy as np

from pathfinding_sim.estimators.base_estimator import BaseEstimator
from pathfinding_sim.robot.robot_state import ControlCommand, Measurement, RobotState


# Keeps the innovation covariance invertible for a noise-free sensor (R = 0).
_MIN_MEASUREMENT_VARIANCE = 1e-9


class KalmanFilter2D(BaseEstimator):
    name = "kalman"

    def __init__(
        self,
        process_noise: float = 0.1,
        # R is a variance. The default position sensor has sigma=0.05, so the
        # matching measurement variance is 0.05**2 = 0.0025. A much larger value
        # makes the filter distrust measurements and wander/lag.
        measurement_noise: float = 0.0025,
    ) -> None:
        self.process_noise = max(0.0, float(process_noise))
        self.measurement_noise = max(0.0, float(measurement_noise))
        # State [x, y, vx, vy]
        self._x = np.zeros((4, 1))
        self._P = np.eye(4) * 1.0
        self._F = np.eye(4)
        self._H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        self._Q = np.zeros((4, 4))
        self._R = self._measurement_covariance()
        self._initialized = False

    def _measurement_covariance(self) -> np.ndarray:
        return np.eye(2) * max(_MIN_MEASUREMENT_VARIANCE, self.measurement_noise)

    def reset(self, initial: RobotState | None = None) -> None:
        self._x = np.zeros((4, 1))
        if initial is not None:
            self._x[0, 0] = initial.x
            self._x[1, 0] = initial.y
            self._initialized = True
        else:
            self._initialized = False
        self._P = np.eye(4) * 1.0

    def predict(self, control: ControlCommand, dt: float) -> None:
        if dt <= 0:
            return
        # Constant velocity: x += vx*dt, etc.
        self._F = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )
        # Discrete white-acceleration model.  Unlike q*dt*I, these terms have
        # the correct time scaling for the position/velocity state.
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.process_noise
        self._Q = q * np.array(
            [
                [dt4 / 4, 0, dt3 / 2, 0],
                [0, dt4 / 4, 0, dt3 / 2],
                [dt3 / 2, 0, dt2, 0],
                [0, dt3 / 2, 0, dt2],
            ],
            dtype=float,
        )
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q

    def update(self, measurement: Measurement) -> None:
        z = np.array([[measurement.x], [measurement.y]])
        if not self._initialized:
            self._x[0, 0] = measurement.x
            self._x[1, 0] = measurement.y
            self._initialized = True
            return
        y = z - self._H @ self._x
        S = self._H @ self._P @ self._H.T + self._R
        # Solve instead of explicitly inverting S.
        PHt = self._P @ self._H.T
        K = np.linalg.solve(S, PHt.T).T
        self._x = self._x + K @ y
        # Joseph form preserves covariance symmetry/positive semidefiniteness.
        identity = np.eye(4)
        correction = identity - K @ self._H
        self._P = correction @ self._P @ correction.T + K @ self._R @ K.T
        self._P = (self._P + self._P.T) * 0.5

    def set_measurement_noise(self, variance: float) -> None:
        """Update position-measurement variance during live sensor tuning."""
        self.measurement_noise = max(0.0, float(variance))
        self._R = self._measurement_covariance()

    def get_state(self) -> RobotState:
        return RobotState(
            x=float(self._x[0, 0]),
            y=float(self._x[1, 0]),
            theta=0.0,
            linear_velocity=math.hypot(float(self._x[2, 0]), float(self._x[3, 0])),
            angular_velocity=0.0,
        )
