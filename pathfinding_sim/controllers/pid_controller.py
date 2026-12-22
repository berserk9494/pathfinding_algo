"""PID controller for waypoint following."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pathfinding_sim.controllers.base_controller import BaseController
from pathfinding_sim.robot.robot_state import ControlCommand, RobotState
from pathfinding_sim.utils.geometry import heading_to_point, wrap_angle


@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    integral: float = 0.0
    prev_error: float = 0.0
    # angular=True wraps the error delta so the derivative doesn't spike when the
    # heading error jumps across the +-pi boundary.
    angular: bool = False
    # output_limit caps the integral term (ki*integral) for anti-windup so the
    # accumulator can't grow without bound while the output is saturated.
    output_limit: float | None = None
    _initialized: bool = False

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self._initialized = False

    def reset_derivative(self) -> None:
        self._initialized = False

    def update(self, error: float, dt: float) -> float:
        if dt <= 0:
            output = self.kp * error
            if self.output_limit is None:
                return output
            limit = abs(self.output_limit)
            return max(-limit, min(limit, output))
        derivative = 0.0
        if self._initialized:
            delta = error - self.prev_error
            if self.angular:
                delta = wrap_angle(delta)
            derivative = delta / dt
        self.prev_error = error
        self._initialized = True

        candidate_integral = self.integral + error * dt
        output = self.kp * error + self.ki * candidate_integral + self.kd * derivative
        if self.output_limit is None:
            self.integral = candidate_integral
            return output

        limit = abs(self.output_limit)
        saturated = max(-limit, min(limit, output))
        # Integrate only when it does not push an already saturated output
        # farther into saturation. This is conditional-integration anti-windup.
        drives_further = (output > limit and error > 0) or (output < -limit and error < 0)
        if not drives_further:
            self.integral = candidate_integral
        return saturated

    def set_gains(self, kp: float, ki: float, kd: float) -> None:
        self.kp, self.ki, self.kd = kp, ki, kd


class PIDController(BaseController):
    name = "pid"

    def __init__(
        self,
        kp_heading: float = 2.0,
        ki_heading: float = 0.0,
        kd_heading: float = 0.1,
        kp_speed: float = 1.0,
        ki_speed: float = 0.0,
        kd_speed: float = 0.0,
        max_linear_speed: float = 1.0,
        max_angular_speed: float = 2.0,
    ) -> None:
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        self._heading_pid = PID(
            kp_heading, ki_heading, kd_heading, angular=True, output_limit=max_angular_speed,
        )
        self._speed_pid = PID(kp_speed, ki_speed, kd_speed, output_limit=max_linear_speed)
        self.history: dict[str, list[float]] = {
            "time": [],
            "heading_error": [],
            "v": [],
            "omega": [],
        }
        self._time = 0.0
        self._target_waypoint: tuple[float, float] | None = None

    def set_gains(
        self,
        kp_heading: float | None = None,
        ki_heading: float | None = None,
        kd_heading: float | None = None,
        kp_speed: float | None = None,
        ki_speed: float | None = None,
        kd_speed: float | None = None,
    ) -> None:
        if kp_heading is not None:
            self._heading_pid.kp = kp_heading
        if ki_heading is not None:
            self._heading_pid.ki = ki_heading
        if kd_heading is not None:
            self._heading_pid.kd = kd_heading
        if kp_speed is not None:
            self._speed_pid.kp = kp_speed
        if ki_speed is not None:
            self._speed_pid.ki = ki_speed
        if kd_speed is not None:
            self._speed_pid.kd = kd_speed

    def set_limits(self, max_linear: float | None = None, max_angular: float | None = None) -> None:
        if max_linear is not None:
            self.max_linear_speed = max_linear
            self._speed_pid.output_limit = max_linear
        if max_angular is not None:
            self.max_angular_speed = max_angular
            self._heading_pid.output_limit = max_angular

    def reset(self) -> None:
        self._heading_pid.reset()
        self._speed_pid.reset()
        self._time = 0.0
        self._target_waypoint = None
        for key in self.history:
            self.history[key].clear()

    def reset_tracking_state(self) -> None:
        """Forget the old set point while retaining graph history."""
        self._heading_pid.reset()
        self._speed_pid.reset()
        self._target_waypoint = None

    def compute_control(
        self,
        robot_state: RobotState,
        target_waypoint: tuple[float, float],
        dt: float,
    ) -> ControlCommand:
        tx, ty = target_waypoint
        if self._target_waypoint != target_waypoint:
            # A waypoint/path change is a set-point discontinuity. Do not turn
            # it into a derivative spike or carry distance integral to a new cell.
            self._heading_pid.reset_derivative()
            self._speed_pid.reset()
            self._target_waypoint = target_waypoint
        dx, dy = tx - robot_state.x, ty - robot_state.y
        distance = math.hypot(dx, dy)
        desired_heading = heading_to_point(robot_state.x, robot_state.y, tx, ty)
        heading_error = wrap_angle(desired_heading - robot_state.theta)

        omega = self._heading_pid.update(heading_error, dt)
        omega = max(-self.max_angular_speed, min(self.max_angular_speed, omega))

        speed_scale = 1.0
        if abs(heading_error) > 0.8:
            # Strong slowdown prevents a high-speed lookahead target from
            # producing a wide arc through the inside of a sharp turn.
            speed_scale = max(0.1, math.cos(abs(heading_error)) ** 2)

        v = self._speed_pid.update(distance, dt) if distance > 0.01 else 0.0
        v = min(self.max_linear_speed, max(0.0, v * speed_scale))

        self._time += dt
        self.history["time"].append(self._time)
        self.history["heading_error"].append(heading_error)
        self.history["v"].append(v)
        self.history["omega"].append(omega)
        self._trim_history(6000)

        return ControlCommand(v=v, omega=omega)

    def _trim_history(self, max_points: int) -> None:
        if len(self.history["time"]) <= max_points:
            return
        keep = max_points // 2
        for key in self.history:
            self.history[key] = self.history[key][-keep:]
