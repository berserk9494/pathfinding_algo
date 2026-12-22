"""Tests for PID anti-windup, wrap-safe derivative, and turning behavior."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pathfinding_sim.controllers.pid_controller import PID, PIDController
from pathfinding_sim.controllers.pure_pursuit_controller import PurePursuitController
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.robot.differential_drive_robot import DifferentialDriveRobot
from pathfinding_sim.robot.robot_state import RobotState
from pathfinding_sim.utils.path_tracking import compute_path_constrained_control


def test_integral_is_clamped_for_anti_windup() -> None:
    # Pure integral controller saturating at output_limit=2.0.
    pid = PID(kp=0.0, ki=1.0, kd=0.0, output_limit=2.0)
    out = 0.0
    for _ in range(1000):
        out = pid.update(error=5.0, dt=0.05)
    # Without clamping the integral term would grow without bound.
    assert out <= 2.0 + 1e-9
    assert pid.integral <= 2.0 + 1e-9


def test_angular_derivative_does_not_spike_across_pi() -> None:
    pid = PID(kp=0.0, ki=0.0, kd=1.0, angular=True)
    pid.update(error=math.pi - 0.01, dt=0.1)
    # Error wraps from ~+pi to ~-pi; the true change is only ~0.02 rad.
    out = pid.update(error=-math.pi + 0.01, dt=0.1)
    assert abs(out) < 1.0


def test_non_angular_derivative_sees_raw_delta() -> None:
    pid = PID(kp=0.0, ki=0.0, kd=1.0, angular=False)
    pid.update(error=math.pi - 0.01, dt=0.1)
    out = pid.update(error=-math.pi + 0.01, dt=0.1)
    # No wrapping: the derivative reflects the full ~2*pi jump.
    assert abs(out) > 50.0


def test_first_update_has_no_derivative_kick() -> None:
    pid = PID(kp=0.0, ki=0.0, kd=1.0)
    assert pid.update(error=10.0, dt=0.1) == 0.0


def test_proportional_saturation_does_not_wind_up_integral() -> None:
    pid = PID(kp=10.0, ki=1.0, kd=0.0, output_limit=2.0)
    for _ in range(100):
        assert pid.update(error=1.0, dt=0.1) == 2.0
    assert pid.integral == 0.0


def test_pid_slows_for_sharp_turn_with_distant_target() -> None:
    controller = PIDController(max_linear_speed=10.0, max_angular_speed=3.0)
    command = controller.compute_control(
        RobotState(x=0.0, y=0.0, theta=0.0),
        (0.0, 10.0),
        0.05,
    )
    assert command.v <= 1.0 + 1e-9


@pytest.mark.parametrize("side", [1, -1])
def test_pure_pursuit_turns_promptly_toward_distant_target(side: int) -> None:
    grid = GridMap(np.zeros((41, 41), dtype=np.uint8))
    controller = PurePursuitController(max_linear_speed=1.0, max_angular_speed=3.0)
    robot = DifferentialDriveRobot(RobotState(x=20.5, y=20.5))
    seconds = 0.0
    while abs(robot.get_state().theta - side * math.pi / 2) > 0.12:
        command = compute_path_constrained_control(
            controller, grid, robot.get_state(), (20.5, 20.5 + side * 15), 0.05,
            max_angular_speed=3.0, max_linear_speed=1.0,
        )
        assert command.v == 0.0
        assert abs(command.omega) <= 3.0
        robot.apply_control(command, 0.05)
        seconds += 0.05
        assert seconds < 3.0


def test_pid_keeps_its_own_rate_when_turning_in_place() -> None:
    grid = GridMap(np.zeros((41, 41), dtype=np.uint8))
    command = compute_path_constrained_control(
        PIDController(kp_heading=0.5, kd_heading=0.0), grid,
        RobotState(x=20.5, y=20.5), (20.5, 35.5), 0.05,
        max_angular_speed=3.0, max_linear_speed=1.0,
    )
    assert command.omega == pytest.approx(0.5 * math.pi / 2)


def test_pure_pursuit_slows_for_sharp_turn_with_distant_target() -> None:
    controller = PurePursuitController(max_linear_speed=10.0, max_angular_speed=3.0)
    command = controller.compute_control(
        RobotState(x=0.0, y=0.0, theta=0.0),
        (0.0, 10.0),
        0.05,
    )
    assert command.v <= 1.0 + 1e-9
