"""Simulation configuration and registries."""

from __future__ import annotations

import difflib
import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pathfinding_sim.controllers import CONTROLLER_REGISTRY, create_controller
from pathfinding_sim.controllers.base_controller import BaseController
from pathfinding_sim.estimators import ESTIMATOR_REGISTRY, create_estimator
from pathfinding_sim.estimators.base_estimator import BaseEstimator
from pathfinding_sim.maps.grid_io import load_grid_file
from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.maps.presets import (
    GRID_PRESET_REGISTRY,
    build_grid_from_preset,
    default_demo_grid,
    get_grid_preset_metadata,
)
from pathfinding_sim.planners import PLANNER_REGISTRY, create_planner
from pathfinding_sim.planners.base_planner import BasePlanner

_CONTROL_STATE_MODES = ("true", "measured", "estimated")
# Settings that older YAML files may contain but that no longer exist.
_RETIRED_KEYS = {"auto_replan", "stuck_patience_steps"}
_POSITIVE_FIELDS = (
    "dt", "max_simulation_time", "waypoint_tolerance", "max_linear_speed", "max_angular_speed",
)
_NON_NEGATIVE_FIELDS = (
    "astar_weight", "sensor_noise_std", "kalman_process_noise",
)
_COUNT_FIELDS = (
    "grid_rows", "grid_cols", "path_lookahead_cells", "max_history_frames",
    "history_record_stride", "collision_substeps",
)


@dataclass
class SimulationConfig:
    # Grid source (one of grid / grid_file / grid_preset)
    grid: np.ndarray | None = None
    grid_file: str | None = None
    grid_preset: str = "demo_10x10"
    grid_rows: int = 20
    grid_cols: int = 20
    grid_preset_kwargs: dict[str, Any] = field(default_factory=dict)

    start: Cell = (1, 1)
    targets: list[Cell] = field(default_factory=list)
    goal: Cell = (18, 18)
    goals: list[Cell] | None = None
    auto_place_start_goal: bool = False

    planner_name: str = "astar"
    astar_weight: float = 1.0
    controller_name: str = "pid"
    estimator_name: str = "none"
    control_state_mode: str = "true"  # true | measured | estimated

    allow_diagonal: bool = True
    obstacle_proximity_weighting: bool = False
    obstacle_weight_radius: int = 2
    obstacle_max_penalty: float = 4.0
    water_cost: float = 20.0
    show_cost_heatmap: bool = True
    show_search_trace: bool = True
    search_progress_percent: float = 100.0
    dt: float = 0.05
    # A longer path raises this limit to the time its length is estimated to need.
    max_simulation_time: float = 60.0*5
    waypoint_tolerance: float = 0.28
    max_history_frames: int = 10000

    max_linear_speed: float = 10.0
    max_angular_speed: float = 3.0
    path_lookahead_cells: int = 12
    kp_heading: float = 2.0
    ki_heading: float = 0.0
    kd_heading: float = 0.1
    kp_speed: float = 1.0
    ki_speed: float = 0.0
    kd_speed: float = 0.0

    sensor_noise_std: float = 0.05
    # Set an integer to get the same sensor noise on every run.
    sensor_seed: int | None = None
    kalman_process_noise: float = 0.1
    # Measurement variance R. Matches the default sensor sigma (0.05**2 = 0.0025);
    # a much larger value makes the Kalman estimate distrust measurements and lag.
    # None keeps R synchronized to sensor_noise_std**2. Set an explicit variance
    # only when intentionally modelling a mismatched filter.
    kalman_measurement_noise: float | None = None

    show_measurements: bool = True
    show_estimate: bool = True
    show_trail: bool = True
    sim_speed: float = 10.0
    live_replan_delay_ms: int = 200
    graphs_refresh_stride: int = 3
    history_record_stride: int = 10
    collision_substeps: int = 4
    stuck_back_cells: int = 1
    max_stuck_recoveries: int = 60

    max_display_cells: int = 2_000_000
    random_obstacle_density: float = 0.2

    def __post_init__(self) -> None:
        for name in (*_POSITIVE_FIELDS, *_NON_NEGATIVE_FIELDS, *_COUNT_FIELDS, "random_obstacle_density"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if name in _POSITIVE_FIELDS and value <= 0:
                raise ValueError(f"{name} must be greater than 0, got {value!r}")
            if name in _NON_NEGATIVE_FIELDS and value < 0:
                raise ValueError(f"{name} must not be negative, got {value!r}")
            if name in _COUNT_FIELDS and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value!r}")
        if not 0 <= self.random_obstacle_density <= 1:
            raise ValueError(
                f"random_obstacle_density must be between 0 and 1, got {self.random_obstacle_density!r}"
            )
        for name, allowed in (
            ("planner_name", PLANNER_REGISTRY),
            ("controller_name", CONTROLLER_REGISTRY),
            ("estimator_name", ESTIMATOR_REGISTRY),
            ("control_state_mode", _CONTROL_STATE_MODES),
            ("grid_preset", GRID_PRESET_REGISTRY),
        ):
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")

    def make_grid_map(self, grid: np.ndarray, copy: bool = True) -> GridMap:
        gmap = GridMap(grid, allow_diagonal=self.allow_diagonal, copy=copy)
        gmap.refresh_traversal_costs(
            self.obstacle_proximity_weighting,
            self.obstacle_weight_radius,
            self.obstacle_max_penalty,
            self.water_cost,
        )
        return gmap

    def copy(self) -> SimulationConfig:
        g = None if self.grid is None else self.grid.copy()
        return replace(self, grid=g)

    def update(self, **kwargs: Any) -> SimulationConfig:
        return replace(self, **kwargs)

    def resolve_grid_map(self) -> tuple[SimulationConfig, GridMap]:
        cfg = self
        preset_metadata = get_grid_preset_metadata(self.grid_preset)
        if cfg.planner_name == "bfs" and (
            cfg.allow_diagonal or cfg.obstacle_proximity_weighting
        ):
            cfg = replace(cfg, planner_name="dijkstra")
        if self.grid is not None:
            gmap = self.make_grid_map(self.grid.copy())
        elif self.grid_file:
            arr = load_grid_file(self.grid_file)
            gmap = self.make_grid_map(arr)
        else:
            gmap = build_grid_from_preset(
                self.grid_preset,
                rows=self.grid_rows,
                cols=self.grid_cols,
                **{"density": self.random_obstacle_density, **self.grid_preset_kwargs},
            )
            gmap.allow_diagonal = self.allow_diagonal
            gmap.refresh_traversal_costs(
                self.obstacle_proximity_weighting,
                self.obstacle_weight_radius,
                self.obstacle_max_penalty,
                self.water_cost,
            )
            if preset_metadata.fixed_size is not None:
                cfg = replace(
                    cfg,
                    grid_rows=preset_metadata.fixed_size[0],
                    grid_cols=preset_metadata.fixed_size[1],
                )
        if self.auto_place_start_goal:
            s, g = gmap.corner_start_goal()
        elif (
            preset_metadata.default_start is not None
            and preset_metadata.default_goal is not None
            and (
                not gmap.is_walkable(self.start)
                or not gmap.is_walkable(self.goal)
                or self.start == self.goal
            )
        ):
            s, g = gmap.fix_start_goal(
                preset_metadata.default_start,
                preset_metadata.default_goal,
            )
        else:
            s, g = gmap.fix_start_goal(self.start, self.goal)
        walkable_targets = [t for t in self.targets if gmap.is_walkable(t)]
        return replace(cfg, start=s, goal=g, targets=walkable_targets), gmap

    def create_planner(self) -> BasePlanner:
        kwargs: dict[str, Any] = {"record_trace": self.show_search_trace}
        if self.planner_name == "astar":
            kwargs["weight"] = self.astar_weight
        return create_planner(self.planner_name, **kwargs)

    def create_controller(self) -> BaseController:
        if self.controller_name == "pid":
            return create_controller(
                "pid",
                kp_heading=self.kp_heading,
                ki_heading=self.ki_heading,
                kd_heading=self.kd_heading,
                kp_speed=self.kp_speed,
                ki_speed=self.ki_speed,
                kd_speed=self.kd_speed,
                max_linear_speed=self.max_linear_speed,
                max_angular_speed=self.max_angular_speed,
            )
        return create_controller(
            "pure_pursuit",
            max_linear_speed=self.max_linear_speed,
            max_angular_speed=self.max_angular_speed,
        )

    def create_estimator(self) -> BaseEstimator:
        if self.estimator_name == "kalman":
            return create_estimator(
                "kalman",
                process_noise=self.kalman_process_noise,
                measurement_noise=(
                    self.sensor_noise_std**2
                    if self.kalman_measurement_noise is None
                    else self.kalman_measurement_noise
                ),
            )
        return create_estimator("none")

    @staticmethod
    def default() -> SimulationConfig:
        return SimulationConfig(grid=default_demo_grid())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("grid") is not None:
            d["grid"] = d["grid"].tolist()
        return d

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimulationConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain key: value settings: {path}")
        if data.get("grid") is not None:
            data["grid"] = np.array(data["grid"], dtype=np.uint8)
        if data.get("targets"):
            data["targets"] = [tuple(t) for t in data["targets"]]
        if data.get("start"):
            data["start"] = tuple(data["start"])
        if data.get("goal"):
            data["goal"] = tuple(data["goal"])
        if data.get("goals"):
            data["goals"] = [tuple(g) for g in data["goals"]]
        # YAML parses bare `true` as a bool; control_state_mode is a string enum.
        if data.get("control_state_mode") is not None:
            data["control_state_mode"] = str(data["control_state_mode"]).lower()
        if data.get("planner_name") in {"ml_recursive", "rl"}:
            data["planner_name"] = "astar"
        if data.get("grid_preset") == "empty_bordered":
            data["grid_preset"] = "demo_10x10"
        fields = set(cls.__dataclass_fields__)
        for key in data:
            if key in fields or key in _RETIRED_KEYS:
                continue
            close = difflib.get_close_matches(str(key), fields, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            warnings.warn(f"Ignoring unknown setting '{key}' in {path}.{hint}", stacklevel=2)
        filtered = {k: v for k, v in data.items() if k in fields}
        return cls(**filtered)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.to_dict(), default_flow_style=False), encoding="utf-8")
