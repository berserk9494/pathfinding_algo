"""Tests for Kalman covariance, noise tuning, and simulator timing."""

from __future__ import annotations

import numpy as np

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.estimators.kalman_filter import KalmanFilter2D
from pathfinding_sim.robot.robot_state import ControlCommand, Measurement, RobotState
from pathfinding_sim.simulation.simulator import Simulator
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


def test_kalman_covariance_remains_symmetric() -> None:
    estimator = KalmanFilter2D(process_noise=0.1, measurement_noise=0.01)
    estimator.reset(RobotState(x=0.0, y=0.0))
    for i in range(20):
        estimator.predict(ControlCommand(), 0.05)
        estimator.update(Measurement(x=i * 0.05, y=0.0))
    assert np.allclose(estimator._P, estimator._P.T)
    assert np.linalg.eigvalsh(estimator._P).min() >= -1e-12


def test_sensor_noise_updates_automatic_kalman_variance() -> None:
    cfg = SimulationConfig.default().update(estimator_name="kalman")
    sim = Simulator(cfg)
    sim.estimator = cfg.create_estimator()
    sim.update_sensor_noise(0.3)
    assert isinstance(sim.estimator, KalmanFilter2D)
    assert np.allclose(sim.estimator._R, np.eye(2) * 0.09)


def test_explicit_kalman_variance_is_not_overwritten() -> None:
    cfg = SimulationConfig.default().update(
        estimator_name="kalman", kalman_measurement_noise=0.5,
    )
    sim = Simulator(cfg)
    sim.estimator = cfg.create_estimator()
    sim.update_sensor_noise(0.3)
    assert isinstance(sim.estimator, KalmanFilter2D)
    assert np.allclose(sim.estimator._R, np.eye(2) * 0.5)


def test_estimated_control_cannot_remain_active_without_estimator() -> None:
    cfg = SimulationConfig.default().update(
        estimator_name="kalman", control_state_mode="estimated",
    )
    bridge = SimulationBridge(cfg)
    bridge.initial_setup()

    bridge.apply_parameter("estimator_name", "none")
    assert bridge.config.control_state_mode == "measured"

    bridge.apply_parameter("control_state_mode", "estimated")
    assert bridge.config.control_state_mode == "measured"
