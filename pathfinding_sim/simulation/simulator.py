"""Coordinates planning and robot simulation loop."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field, replace

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.controllers.base_controller import BaseController
from pathfinding_sim.controllers.pid_controller import PIDController
from pathfinding_sim.controllers.pure_pursuit_controller import PurePursuitController
from pathfinding_sim.estimators.base_estimator import BaseEstimator
from pathfinding_sim.estimators.kalman_filter import KalmanFilter2D
from pathfinding_sim.estimators.no_estimator import NoEstimator
from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner
from pathfinding_sim.robot.differential_drive_robot import DifferentialDriveRobot
from pathfinding_sim.robot.robot_state import ControlCommand, Measurement, RobotState
from pathfinding_sim.robot.sensors import PositionSensor
from pathfinding_sim.simulation.history_buffer import (
    HistoryBuffer,
    Plan,
    PlanReport,
    SimulationFrame,
)
from pathfinding_sim.simulation.path_executor import PathExecutor
from pathfinding_sim.simulation.path_progress import (
    find_reachable_target,
    follow_target_index,
    straight_lookahead_target,
    waypoint_indices,
)
from pathfinding_sim.simulation.stuck_recovery import (
    RecoveryState,
    is_at_target,
    recovery_target_for_path,
)
from pathfinding_sim.utils.collision import apply_control_with_collision, position_walkable
from pathfinding_sim.utils.geometry import heading_to_point, wrap_angle
from pathfinding_sim.utils.path_tracking import (
    compute_path_constrained_control,
    initial_path_heading,
)
from pathfinding_sim.utils.path_utils import (
    estimate_sim_time_sec,
    grid_path_to_waypoints,
    path_clearance_stats,
    path_cost,
    validate_path,
)


@dataclass
class SimulationResult:
    path_found: bool
    raw_path: list[Cell] = field(default_factory=list)
    selected_goal: Cell | None = None
    simulation_time: float = 0.0
    reached_goal: bool = False
    final_error: float = float("inf")
    collision_stopped: bool = False
    planner_name: str = ""
    controller_name: str = ""
    estimator_name: str = ""
    planning_time_ms: float = 0.0
    path_cost: float = float("inf")
    expanded_count: int = 0
    generated_count: int = 0
    max_frontier_size: int = 0
    minimum_clearance: float = float("inf")


@dataclass
class StepResult:
    time: float
    finished: bool
    goal_distance: float
    collided: bool = False


class Simulator:
    def __init__(self, config: SimulationConfig, record_history: bool = True) -> None:
        self.config = config
        self.record_history = record_history
        self.grid: GridMap | None = None
        self.planner: BasePlanner | None = None
        self.controller: BaseController | None = None
        self.estimator: BaseEstimator | None = None
        self.robot = DifferentialDriveRobot()
        self.sensor = PositionSensor(config.sensor_noise_std, seed=config.sensor_seed)
        self.path_index = 0
        self.history = HistoryBuffer(config.max_history_frames)
        self.raw_path: list[Cell] = []
        self.selected_goal: Cell | None = None
        self.time = 0.0
        self._last_control = ControlCommand()
        self._true_trail: list[tuple[float, float]] = []
        self._meas_trail: list[tuple[float, float]] = []
        self._est_trail: list[tuple[float, float]] = []
        self._step_counter = 0
        self.collision_stopped = False
        self.time_limit_reached = False
        self._run_time_limit: float = config.max_simulation_time
        self._recovery = RecoveryState()
        self._stuck_recoveries = 0
        self.recovering = False
        self._collide_streak = 0
        self.planning_time_ms = 0.0
        self.plan_report = PlanReport()
        self._plan = Plan()
        self._latest_plan = self._plan
        self._current_measurement: Measurement | None = None

    def visited_targets(self) -> list[Cell]:
        """Targets reached so far in this run, including under earlier plans."""
        reached = [cell for index, cell in self._plan.targets if index < self.path_index]
        return [*self._plan.visited, *reached]

    def can_restart_plan(self) -> bool:
        """Whether the active plan is the newest one and begins at the start cell."""
        return self._plan is self._latest_plan and not self._plan.from_robot

    def replan(self, inplace: bool = False, start_override: Cell | None = None) -> bool:
        """Plan from the start or, with ``start_override``, onward from the robot."""
        cfg = self.config
        if inplace and self.grid is not None:
            gmap = self.grid
            gmap.allow_diagonal = cfg.allow_diagonal
        else:
            cfg, gmap = self.config.resolve_grid_map()
            self.config = cfg
            if cfg.grid is not None:
                gmap = cfg.make_grid_map(cfg.grid, copy=False)
            self.grid = gmap
        self.planner = cfg.create_planner()
        started = time.perf_counter()
        plan_cfg = cfg
        visited: list[Cell] = []
        if start_override is not None:
            visited = self.visited_targets()
            already_visited = Counter(visited)
            remaining: list[Cell] = []
            for target in cfg.targets:
                if already_visited[target] > 0:
                    already_visited[target] -= 1
                else:
                    remaining.append(target)
            plan_cfg = replace(cfg, start=start_override, targets=remaining)
        path, sel_goal = PathExecutor.plan(self.planner, gmap, plan_cfg)
        self.planning_time_ms = (time.perf_counter() - started) * 1000.0
        self.selected_goal = sel_goal
        valid = path is not None and validate_path(gmap, path)
        metrics = self.planner.metrics
        self.plan_report = PlanReport(
            path_found=valid,
            planning_time_ms=self.planning_time_ms,
            expanded_count=metrics.expanded_count,
            generated_count=metrics.generated_count,
            max_frontier_size=metrics.max_frontier_size,
        )
        self.raw_path = path if valid and path is not None else []
        target_stops: list[tuple[int, Cell]] = []
        if self.raw_path:
            minimum, average = path_clearance_stats(gmap, self.raw_path)
            self.plan_report.path_cost = path_cost(gmap, self.raw_path)
            self.plan_report.minimum_clearance = minimum
            self.plan_report.average_clearance = average
            if not cfg.goals:
                stops = waypoint_indices(self.raw_path, plan_cfg.targets)
                target_stops = list(zip(stops, plan_cfg.targets))
        self._plan = Plan(
            path=self.raw_path,
            goal=sel_goal,
            report=self.plan_report,
            targets=tuple(target_stops),
            visited=tuple(visited),
            from_robot=start_override is not None,
        )
        self._latest_plan = self._plan
        self.path_index = 0
        if start_override is not None:
            # A live map edit creates a new path/set point. The robot is paused
            # during replanning, so old commands must not leak into the new path.
            self._last_control = ControlCommand()
            self._recovery = RecoveryState()
            self.recovering = False
            if isinstance(self.controller, PIDController):
                self.controller.reset_tracking_state()
            # Mark where the plan changed, so that scrubbing back and returning
            # does not resume the superseded path.
            self._record_frame()
        if valid:
            self._sync_run_time_limit(self.time if start_override is not None else 0.0)
        return valid

    def _sync_run_time_limit(self, base_time: float = 0.0) -> None:
        """Apply max_simulation_time and path-length estimate to the active run cap."""
        cfg = self.config
        if self.raw_path:
            est = estimate_sim_time_sec(self.raw_path, cfg.max_linear_speed)
            self._run_time_limit = max(cfg.max_simulation_time, base_time + est)
        else:
            self._run_time_limit = cfg.max_simulation_time

    def reset_simulation(self) -> None:
        if not self.raw_path:
            return
        self._sync_run_time_limit()
        cfg = self.config
        # Robot spawns at first waypoint (path cell center), aligned with drawn path
        start_cell = self.raw_path[0] if self.raw_path else cfg.start
        sx, sy = grid_path_to_waypoints([start_cell])[0]
        if len(self.raw_path) > 1:
            nx, ny = grid_path_to_waypoints([self.raw_path[1]])[0]
            theta0 = initial_path_heading((sx, sy), (nx, ny), eight_way=cfg.allow_diagonal)
        else:
            goal_cell = self.selected_goal or cfg.goal
            gx, gy = grid_path_to_waypoints([goal_cell])[0]
            theta0 = (
                initial_path_heading((sx, sy), (gx, gy), eight_way=cfg.allow_diagonal)
                if (sx, sy) != (gx, gy)
                else 0.0
            )
        self.robot.reset(RobotState(x=sx, y=sy, theta=theta0))
        if cfg.sensor_seed is not None:
            # Restart the noise sequence so that every seeded run is identical.
            self.sensor = PositionSensor(cfg.sensor_noise_std, seed=cfg.sensor_seed)
        self.controller = cfg.create_controller()
        self.controller.reset()
        self.estimator = cfg.create_estimator()
        self.estimator.reset(self.robot.get_state())
        self.path_index = 0
        self.time = 0.0
        self.collision_stopped = False
        self.time_limit_reached = False
        self._recovery = RecoveryState()
        self._stuck_recoveries = 0
        self.recovering = False
        self._collide_streak = 0
        self._step_counter = 0
        self.history.clear()
        self._true_trail = [(sx, sy)]
        self._meas_trail = []
        self._est_trail = []
        self._current_measurement = self.sensor.read(self.robot.get_state())
        self.estimator.update(self._current_measurement)
        self._record_frame()

    def _control_state(self, measurement: Measurement | None = None) -> RobotState:
        mode = self.config.control_state_mode
        true = self.robot.get_state()
        if mode == "true":
            return true
        if isinstance(self.estimator, NoEstimator):
            self.estimator.set_true_state(true)
        if mode == "measured" and measurement is not None:
            return RobotState(x=measurement.x, y=measurement.y, theta=true.theta)
        est = self.estimator.get_state() if self.estimator else true
        est.theta = true.theta
        return est

    def _record_frame(self) -> None:
        if not self.record_history:
            return
        true = self.robot.get_state()
        meas = self._current_measurement or self.sensor.read(true)
        if isinstance(self.estimator, NoEstimator):
            self.estimator.set_true_state(true)
        est_state = self.estimator.get_state() if self.estimator else true
        if self.raw_path:
            index = min(self.path_index, len(self.raw_path) - 1)
            target = grid_path_to_waypoints([self.raw_path[index]])[0]
        else:
            target = (true.x, true.y)
        he = wrap_angle(heading_to_point(true.x, true.y, target[0], target[1]) - true.theta)
        goal_cell = self.selected_goal or self.config.goal
        gx, gy = grid_path_to_waypoints([goal_cell])[0]
        gd = math.hypot(true.x - gx, true.y - gy)
        previous = self.history.current()
        frame = SimulationFrame(
            index=previous.index + 1 if previous is not None else 0,
            time=self.time,
            robot_true=true.copy(),
            measurement_x=meas.x,
            measurement_y=meas.y,
            estimate_x=est_state.x,
            estimate_y=est_state.y,
            control=ControlCommand(v=self._last_control.v, omega=self._last_control.omega),
            path_index=self.path_index,
            heading_error=he,
            goal_distance=gd,
            collision_stopped=self.collision_stopped,
            recovering=self.recovering,
            time_limit_reached=self.time_limit_reached,
            plan=self._plan,
            recovery=self._recovery,
        )
        self.history.record(frame)
        self._meas_trail.append((meas.x, meas.y))
        self._est_trail.append((est_state.x, est_state.y))

    def _sample_current_measurement(self) -> None:
        self._current_measurement = self.sensor.read(self.robot.get_state())

    def _finish_estimator_step(self, control: ControlCommand, dt: float) -> None:
        """Synchronize the estimate with the robot state just produced."""
        if self.estimator is None:
            return
        self._sample_current_measurement()
        self.estimator.predict(control, dt)
        assert self._current_measurement is not None
        self.estimator.update(self._current_measurement)

    def restore_frame(self, frame: SimulationFrame) -> None:
        self.robot.reset(frame.robot_true.copy())
        self._last_control = ControlCommand(v=frame.control.v, omega=frame.control.omega)
        self._current_measurement = Measurement(frame.measurement_x, frame.measurement_y)
        if self.estimator is not None:
            restored_estimate = RobotState(
                x=frame.estimate_x,
                y=frame.estimate_y,
                theta=frame.robot_true.theta,
            )
            self.estimator.reset(restored_estimate)
        if isinstance(self.controller, PIDController):
            self.controller.reset_tracking_state()
        self.time = frame.time
        if frame.plan is not None and frame.plan is not self._plan:
            self._plan = frame.plan
            self.raw_path = frame.plan.path
            self.selected_goal = frame.plan.goal
            self.plan_report = frame.plan.report
        self._recovery = frame.recovery
        self.path_index = frame.path_index
        self.collision_stopped = frame.collision_stopped
        self.recovering = frame.recovering
        self.time_limit_reached = frame.time_limit_reached
        # Slice trails by the frame's current list position, not its stored
        # `index`: the buffer drops its oldest frames without renumbering, so
        # `frame.index` can exceed the list length on long runs.
        idx = max(0, min(self.history.cursor, len(self.history.frames) - 1))
        self._true_trail = [
            (self.history.frames[i].robot_true.x, self.history.frames[i].robot_true.y)
            for i in range(idx + 1)
        ]
        self._meas_trail = [
            (self.history.frames[i].measurement_x, self.history.frames[i].measurement_y)
            for i in range(idx + 1)
        ]
        self._est_trail = [
            (self.history.frames[i].estimate_x, self.history.frames[i].estimate_y)
            for i in range(idx + 1)
        ]

    def _start_recovery(self) -> bool:
        cfg = self.config
        if self._stuck_recoveries >= cfg.max_stuck_recoveries or self.grid is None:
            return False
        idx = self.path_index
        target_xy, resume = recovery_target_for_path(
            self.raw_path, idx, cfg.stuck_back_cells,
        )
        if resume >= idx:
            return False
        self._recovery = RecoveryState(active=True, target_xy=target_xy, resume_index=resume)
        self._stuck_recoveries += 1
        self.collision_stopped = False
        self.recovering = True
        return True

    def _follow_path_target(self, x: float, y: float, tol: float) -> tuple[tuple[float, float], int]:
        assert self.raw_path
        idx = follow_target_index(self.raw_path, x, y, tol, self.path_index)
        self.path_index = max(self.path_index, min(idx, len(self.raw_path) - 1))
        assert self.grid is not None
        return straight_lookahead_target(
            self.grid,
            self.raw_path,
            x,
            y,
            self.path_index,
            self.config.path_lookahead_cells,
        )

    def _try_skip_unreachable(self, x: float, y: float) -> bool:
        if self.grid is None or not self.raw_path:
            return False
        start = follow_target_index(
            self.raw_path, x, y, self.config.waypoint_tolerance, self.path_index,
        )
        found = find_reachable_target(self.grid, self.raw_path, x, y, start)
        if found is None:
            return False
        _target, idx = found
        self.path_index = max(self.path_index, idx)
        self.collision_stopped = False
        self._collide_streak = 0
        return True

    def _at_goal(self, goal_distance: float) -> bool:
        """At the end of the path, not merely passing the goal on the way to a target."""
        return (
            self.path_index >= len(self.raw_path) - 1
            and goal_distance < self.config.waypoint_tolerance * 2
        )

    def step(self, dt: float | None = None) -> StepResult:
        dt = dt or self.config.dt
        if self.grid is None or not self.raw_path:
            return StepResult(time=self.time, finished=True, goal_distance=float("inf"))

        true = self.robot.get_state()
        meas = self._current_measurement or self.sensor.read(true)
        state_for_control = self._control_state(meas)
        cfg = self.config
        tol = cfg.waypoint_tolerance

        goal_cell = self.selected_goal or cfg.goal
        gx, gy = grid_path_to_waypoints([goal_cell])[0]

        if self._recovery.active and self._recovery.target_xy is not None:
            target = self._recovery.target_xy
            if is_at_target(true.x, true.y, target, tol * 1.5):
                self.path_index = self._recovery.resume_index
                self._recovery = RecoveryState()
                self.recovering = False
                self._collide_streak = 0
                self.collision_stopped = False
            else:
                if not position_walkable(self.grid, true.x, true.y):
                    self._recovery = RecoveryState()
                    self.recovering = False
                    self.collision_stopped = True
                else:
                    cmd = compute_path_constrained_control(
                        self.controller,
                        self.grid,
                        state_for_control,
                        target,
                        dt,
                        max_angular_speed=cfg.max_angular_speed,
                        max_linear_speed=cfg.max_linear_speed,
                        eight_way=cfg.allow_diagonal,
                    )
                    self._last_control = cmd
                    apply_control_with_collision(
                        self.robot, self.grid, cmd, dt,
                        substeps=cfg.collision_substeps,
                    )
                self.time += dt
                new_true = self.robot.get_state()
                self._finish_estimator_step(self._last_control, dt)
                self._true_trail.append((new_true.x, new_true.y))
                gd = math.hypot(new_true.x - gx, new_true.y - gy)
                at_goal = self._at_goal(gd)
                self.time_limit_reached = not at_goal and self.time >= self._run_time_limit
                finished = at_goal or self.time_limit_reached
                self._step_counter += 1
                stride = max(1, cfg.history_record_stride)
                if self._step_counter % stride == 0 or finished:
                    self._record_frame()
                return StepResult(time=self.time, finished=finished, goal_distance=gd, collided=False)

        if not position_walkable(self.grid, true.x, true.y):
            if self.grid.is_near_obstacle(true.x, true.y) and self._start_recovery():
                return self.step(dt)
            if self._try_skip_unreachable(true.x, true.y):
                return self.step(dt)
            self.collision_stopped = True
            self._last_control = ControlCommand(v=0.0, omega=0.0)
            gd = math.hypot(true.x - gx, true.y - gy)
            give_up = self._stuck_recoveries >= cfg.max_stuck_recoveries
            return StepResult(
                time=self.time, finished=give_up, goal_distance=gd, collided=True,
            )

        target, _ = self._follow_path_target(true.x, true.y, tol)
        cmd = compute_path_constrained_control(
            self.controller,
            self.grid,
            state_for_control,
            target,
            dt,
            max_angular_speed=cfg.max_angular_speed,
            max_linear_speed=cfg.max_linear_speed,
            eight_way=cfg.allow_diagonal,
        )
        self._last_control = cmd
        collided = apply_control_with_collision(
            self.robot,
            self.grid,
            cmd,
            dt,
            substeps=cfg.collision_substeps,
        )
        if collided:
            self._collide_streak += 1
            if self._collide_streak >= 3 and self._try_skip_unreachable(
                self.robot.get_state().x, self.robot.get_state().y,
            ):
                collided = False
            elif self._start_recovery():
                collided = False
            else:
                self.collision_stopped = True
        else:
            self._collide_streak = 0
            self.collision_stopped = False

        self.time += dt

        new_true = self.robot.get_state()
        self._finish_estimator_step(self._last_control, dt)
        self._true_trail.append((new_true.x, new_true.y))
        self._follow_path_target(new_true.x, new_true.y, tol)

        gd = math.hypot(new_true.x - gx, new_true.y - gy)
        at_goal = self._at_goal(gd)
        self.time_limit_reached = (
            not at_goal and self.time >= self._run_time_limit
        )
        finished = at_goal or self.time_limit_reached

        self._step_counter += 1
        stride = max(1, cfg.history_record_stride)
        if self._step_counter % stride == 0 or finished:
            self._record_frame()
        return StepResult(
            time=self.time,
            finished=finished,
            goal_distance=gd,
            collided=collided,
        )

    def run(self) -> SimulationResult:
        found = self.replan()
        res = SimulationResult(
            path_found=found,
            raw_path=list(self.raw_path),
            selected_goal=self.selected_goal,
            planner_name=self.config.planner_name,
            controller_name=self.config.controller_name,
            estimator_name=self.config.estimator_name,
            planning_time_ms=self.plan_report.planning_time_ms,
        )
        res.expanded_count = self.plan_report.expanded_count
        res.generated_count = self.plan_report.generated_count
        res.max_frontier_size = self.plan_report.max_frontier_size
        res.path_cost = self.plan_report.path_cost
        res.minimum_clearance = self.plan_report.minimum_clearance
        if not found:
            return res
        self.reset_simulation()
        while True:
            sr = self.step()
            if sr.finished:
                break
        res.simulation_time = self.time
        res.reached_goal = self._at_goal(sr.goal_distance)
        res.final_error = sr.goal_distance
        res.collision_stopped = self.collision_stopped
        return res

    def update_pid_gains(self, config: SimulationConfig) -> None:
        if isinstance(self.controller, PIDController):
            self.controller.set_gains(
                kp_heading=config.kp_heading,
                ki_heading=config.ki_heading,
                kd_heading=config.kd_heading,
                kp_speed=config.kp_speed,
                ki_speed=config.ki_speed,
                kd_speed=config.kd_speed,
            )
            self.controller.set_limits(
                max_linear=config.max_linear_speed,
                max_angular=config.max_angular_speed,
            )
        elif isinstance(self.controller, PurePursuitController):
            self.controller.max_linear_speed = config.max_linear_speed
            self.controller.max_angular_speed = config.max_angular_speed

    def update_sensor_noise(self, std: float) -> None:
        self.sensor.set_noise_std(std)
        if isinstance(self.estimator, KalmanFilter2D) and self.config.kalman_measurement_noise is None:
            self.estimator.set_measurement_noise(std * std)
