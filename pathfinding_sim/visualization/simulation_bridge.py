"""Reactive glue between GUI controls and Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.maps.presets import get_grid_preset_metadata
from pathfinding_sim.simulation.history_buffer import SimulationFrame
from pathfinding_sim.simulation.simulator import Simulator
from pathfinding_sim.visualization.parameter_schema import PARAMETER_SPECS, OnChange


@dataclass
class VizSnapshot:
    config: SimulationConfig
    path_found: bool
    frame_index: int
    frame_count: int
    sim_time: float
    goal_distance: float
    playing: bool


class SimulationBridge:
    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig.default()
        self.sim = Simulator(self.config, record_history=True)
        self._callbacks: list[Callable[[], None]] = []
        self._grid_callbacks: list[Callable[[], None]] = []
        self._playback_callbacks: list[Callable[[], None]] = []
        self._playing = False
        self._last_plan_ok = False
        self.edit_mode: str = "obstacle"
        self._light_refresh = False
        self._grid_buffer: np.ndarray | None = None
        self._tk_root = None
        self._live_replan_id: str | None = None
        self.auto_live_replan = True
        self._occupancy_dirty = False
        self._resume_after_map_edit = False
        # Set when terrain or markers change; cleared by the next replan.
        self._plan_stale = False

    def attach_ui(self, tk_root) -> None:
        self._tk_root = tk_root

    def on_update(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def on_grid_update(self, callback: Callable[[], None]) -> None:
        self._grid_callbacks.append(callback)

    def on_playback(self, callback: Callable[[], None]) -> None:
        self._playback_callbacks.append(callback)

    def _notify_full(self) -> None:
        self._light_refresh = False
        for cb in self._callbacks:
            cb()

    def _notify_grid_fast(self) -> None:
        self._light_refresh = True
        for cb in self._grid_callbacks:
            cb()

    def _notify_playback(self) -> None:
        for cb in self._playback_callbacks:
            cb()

    def consume_light_refresh(self) -> bool:
        v = self._light_refresh
        self._light_refresh = False
        return v

    def is_pathfinding_only(self) -> bool:
        return get_grid_preset_metadata(self.config.grid_preset).pathfinding_only

    def is_terrain_locked(self) -> bool:
        return get_grid_preset_metadata(self.config.grid_preset).terrain_locked

    def get_snapshot(self) -> VizSnapshot:
        f = self.sim.history.current()
        gd = f.goal_distance if f else float("inf")
        return VizSnapshot(
            config=self.config,
            path_found=self._last_plan_ok,
            frame_index=max(0, self.sim.history.cursor),
            frame_count=len(self.sim.history.frames),
            sim_time=self.sim.time,
            goal_distance=gd,
            playing=self._playing,
        )

    def _bind_grid_buffer(self, grid: np.ndarray) -> None:
        if grid.dtype != np.uint8:
            grid = grid.astype(np.uint8)
        self._grid_buffer = grid
        self.config = self.config.update(grid=grid)
        self.sim.config = self.config
        self.sim.grid = self.config.make_grid_map(grid, copy=False)
        self._occupancy_dirty = False

    def _bind_grid_map(self, gmap: GridMap) -> None:
        """Bind an already-built map without recalculating its derived costs."""
        self._grid_buffer = gmap.grid
        self.config = self.config.update(grid=gmap.grid)
        self.sim.config = self.config
        self.sim.grid = gmap
        self._occupancy_dirty = False

    def _refresh_grid_costs(self) -> None:
        if self.sim.grid is None:
            return
        self.sim.grid.allow_diagonal = self.config.allow_diagonal
        self.sim.grid.refresh_traversal_costs(
            self.config.obstacle_proximity_weighting,
            self.config.obstacle_weight_radius,
            self.config.obstacle_max_penalty,
            self.config.water_cost,
            occupancy_changed=self._occupancy_dirty,
        )
        self._occupancy_dirty = False

    def _robot_cell(self) -> tuple[int, int] | None:
        if self.sim.grid is None or (self.sim.time <= 0.0 and not self.sim.raw_path):
            return None
        state = self.sim.robot.get_state()
        cell = self.sim.grid.from_continuous(state.x, state.y)
        return cell if self.sim.grid.is_walkable(cell) else None

    def _robot_replan_start(self) -> tuple[int, int] | None:
        return self._robot_cell() if self.sim.time > 0.0 else None

    def _pause_for_map_edit(self) -> None:
        self._resume_after_map_edit = self._resume_after_map_edit or self._playing
        self._playing = False

    def schedule_live_replan(self) -> bool:
        """Debounced replan after an edit; returns whether one was scheduled."""
        if not self.auto_live_replan or self._tk_root is None:
            return False
        delay = max(50, int(self.config.live_replan_delay_ms))
        if self._live_replan_id is not None:
            self._tk_root.after_cancel(self._live_replan_id)
        self._live_replan_id = self._tk_root.after(delay, self._run_live_replan)
        return True

    def _run_live_replan(self) -> None:
        self._live_replan_id = None
        if self._grid_array() is not None:
            self.replan(refresh_costs=True)

    def _plan_from_start(self) -> None:
        """Plan from the start marker and put the robot there."""
        self._last_plan_ok = self.sim.replan(inplace=True)
        self._plan_stale = False
        if self._last_plan_ok:
            self._align_start_with_path()
            self.sim.reset_simulation()
        else:
            # Without a path there is no run, so the robot waits at the start marker.
            self.sim.time = 0.0
            self.sim.history.clear()

    def rebuild_grid(self) -> None:
        self._cancel_live_replan()
        self.config = self.config.copy()
        self.config.grid = None
        self.sim.config = self.config
        cfg, gmap = self.config.resolve_grid_map()
        self.config = cfg
        self._bind_grid_map(gmap)
        self._plan_from_start()
        self._notify_full()

    def _ensure_valid_markers(self) -> None:
        """Move start/goal off walls; drop targets on obstacles."""
        gmap = self.sim.grid
        if gmap is None:
            return
        s, g = gmap.fix_start_goal(self.config.start, self.config.goal)
        targets = [t for t in self.config.targets if gmap.is_walkable(t)]
        if (s, g) != (self.config.start, self.config.goal) or targets != self.config.targets:
            self.config = self.config.update(start=s, goal=g, targets=targets)
            self.sim.config = self.config

    def _prepare_replan(self, refresh_costs: bool = False) -> None:
        self._cancel_live_replan()
        if refresh_costs or self._occupancy_dirty:
            self._refresh_grid_costs()
        self._ensure_valid_markers()

    def replan(self, refresh_costs: bool = False) -> None:
        """Plan again; a robot that is already under way continues from its position."""
        self._prepare_replan(refresh_costs)
        start_override = self._robot_replan_start()
        if start_override is None:
            self._plan_from_start()
        else:
            self._last_plan_ok = self.sim.replan(inplace=True, start_override=start_override)
            self._plan_stale = False
        if self._last_plan_ok and self._resume_after_map_edit:
            self._playing = True
        self._resume_after_map_edit = False
        self._notify_full()

    def _cancel_live_replan(self) -> None:
        if self._live_replan_id is not None and self._tk_root is not None:
            self._tk_root.after_cancel(self._live_replan_id)
            self._live_replan_id = None

    def reset_robot(self) -> None:
        """Plan again from the start marker and return the robot to it."""
        self._playing = False
        self._resume_after_map_edit = False
        self._prepare_replan()
        self._plan_from_start()
        self._notify_full()

    def _restart_run(self) -> None:
        """Rewind to the start, replanning if the active path does not begin there."""
        if self._plan_stale or not self.sim.can_restart_plan():
            self._prepare_replan()
            self._plan_from_start()
        elif self._last_plan_ok:
            self.sim.reset_simulation()

    def reset_simulation(self) -> None:
        self._restart_run()
        self._notify_full()

    def rerun(self) -> None:
        """Reset and re-simulate to the end so parameter changes are visible."""
        self._playing = False
        self._restart_run()
        if not self._last_plan_ok:
            self._notify_full()
            return
        guard = 0
        max_steps = 500_000
        while guard < max_steps:
            if self.sim.step().finished:
                break
            guard += 1
        self.sim.history.seek(len(self.sim.history.frames) - 1)
        self._notify_full()

    def apply_parameter(self, key: str, value) -> None:
        terrain_mode_changed = False
        if key == "planner_name" and value == "bfs" and (self.config.obstacle_proximity_weighting or self.config.allow_diagonal):
            value = "dijkstra"
        if key == "control_state_mode" and value == "estimated" and self.config.estimator_name == "none":
            value = "measured"
        updates = {key: value}
        if key == "grid_preset":
            metadata = get_grid_preset_metadata(str(value))
            preset_size = metadata.fixed_size or metadata.default_size
            if preset_size is not None:
                updates["grid_rows"], updates["grid_cols"] = preset_size
            if metadata.default_start is not None:
                updates["start"] = metadata.default_start
            if metadata.default_goal is not None:
                updates["goal"] = metadata.default_goal
            if metadata.pathfinding_only:
                self.pause()
                self.auto_live_replan = True
                updates["auto_place_start_goal"] = False
                updates["obstacle_proximity_weighting"] = False
                updates["show_cost_heatmap"] = False
        self.config = self.config.update(**updates)
        if key == "planner_name" and value == "greedy" and self.config.obstacle_proximity_weighting:
            self.config = self.config.update(obstacle_proximity_weighting=False)
            terrain_mode_changed = True
        if key == "obstacle_proximity_weighting" and bool(value) and self.config.planner_name == "bfs":
            self.config = self.config.update(planner_name="dijkstra")
        if key == "allow_diagonal" and bool(value) and self.config.planner_name == "bfs":
            self.config = self.config.update(planner_name="dijkstra")
        if key == "estimator_name" and value == "none" and self.config.control_state_mode == "estimated":
            self.config = self.config.update(control_state_mode="measured")
        if key == "auto_place_start_goal" and value and self.sim.grid is not None:
            start, goal = self.sim.grid.corner_start_goal()
            self.config = self.config.update(start=start, goal=goal)
        self.sim.config = self.config
        spec = next((s for s in PARAMETER_SPECS if s.key == key), None)
        action: OnChange = spec.on_change if spec else "redraw"
        if action == "rebuild_grid":
            self.rebuild_grid()
        elif action == "replan":
            refresh_costs = terrain_mode_changed or key in {
                "obstacle_proximity_weighting", "obstacle_weight_radius",
                "obstacle_max_penalty", "water_cost",
            }
            self.replan(refresh_costs=refresh_costs)
        elif action == "reset_sim":
            self.sim.controller = self.config.create_controller()
            self.sim.estimator = self.config.create_estimator()
            self.reset_simulation()
        elif action == "hot_update":
            self.sim.update_pid_gains(self.config)
            self.sim.update_sensor_noise(self.config.sensor_noise_std)
            # Live tuning applies to future steps while playing; otherwise re-run
            # from the start so the recorded trajectory reflects the new values.
            if self._playing:
                self._notify_full()
            else:
                self.rerun()
        else:
            self._notify_full()

    def _grid_array(self) -> np.ndarray | None:
        if self._grid_buffer is not None:
            return self._grid_buffer
        if self.sim.grid is not None:
            return self.sim.grid.grid
        return None

    def apply_cell_paint(self, row: int, col: int, brush_size: int = 1) -> bool:
        """Paint a square brush centered on ``(row, col)``.

        The brush is clipped to the grid.  A wall brush never paints over the
        robot's current cell, even when that cell is only part of a larger
        brush stamp.
        """
        if self.is_terrain_locked():
            return False
        grid = self._grid_array()
        if grid is None:
            return False
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            return False
        brush_size = max(1, int(brush_size))
        half = brush_size // 2
        row_start = max(0, row - half)
        col_start = max(0, col - half)
        row_stop = min(grid.shape[0], row + half + 1)
        col_stop = min(grid.shape[1], col + half + 1)

        val = {"obstacle": 1, "water": 2, "erase": 0}[self.edit_mode]
        region = grid[row_start:row_stop, col_start:col_stop]
        changed = region != val
        robot_cell = self._robot_cell() if val == 1 else None
        if robot_cell is not None:
            robot_row, robot_col = robot_cell
            if row_start <= robot_row < row_stop and col_start <= robot_col < col_stop:
                changed[robot_row - row_start, robot_col - col_start] = False
        if not np.any(changed):
            return False
        self._pause_for_map_edit()
        region[changed] = val
        self._occupancy_dirty = True
        self._plan_stale = True
        self._notify_grid_fast()
        self.schedule_live_replan()
        return True

    def apply_marker(self, row: int, col: int) -> None:
        grid = self._grid_array()
        if grid is None:
            return
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            return
        if self.is_pathfinding_only() and grid[row, col] == 1 and self.sim.grid is not None:
            snapped = self.sim.grid.nearest_walkable((row, col), max_radius=12)
            if snapped is None:
                return
            row, col = snapped
        if self.edit_mode == "start" and grid[row, col] != 1:
            self.config = self.config.update(start=(row, col))
            self.sim.config = self.config
        elif self.edit_mode == "goal" and grid[row, col] != 1:
            self.config = self.config.update(goal=(row, col))
            self.sim.config = self.config
        elif self.edit_mode == "target" and grid[row, col] != 1:
            targets = list(self.config.targets)
            if (row, col) not in targets:
                targets.append((row, col))
            self.config = self.config.update(targets=targets)
            self.sim.config = self.config
        else:
            return
        self._plan_stale = True
        if not self.schedule_live_replan():
            # No replan will redraw the marker, so do it now.
            self._notify_full()

    def _align_start_with_path(self) -> None:
        if not self.sim.raw_path:
            return
        first = self.sim.raw_path[0]
        if self.config.start != first:
            self.config = self.config.update(start=first)
            self.sim.config = self.config

    def clear_targets(self) -> None:
        self.config = self.config.update(targets=[])
        self.sim.config = self.config
        self.replan()

    def apply_random_maze(self) -> None:
        """Replace the current map with a new randomly generated perfect maze."""
        if self.is_terrain_locked():
            return
        rows, cols = self.config.grid_rows, self.config.grid_cols
        grid = self._grid_array()
        if grid is not None:
            rows, cols = int(grid.shape[0]), int(grid.shape[1])
        r, c = max(3, rows), max(3, cols)
        seed = int(np.random.default_rng().integers(0, 2**31))
        from pathfinding_sim.maps.grid_builder import GridBuilder

        gmap = GridBuilder.empty(r, c).maze(seed=seed).build()
        self.config = self.config.update(grid=gmap.grid.copy(), grid_rows=r, grid_cols=c)
        self.sim.config = self.config
        cfg, gmap = self.config.resolve_grid_map()
        self.config = cfg
        self._bind_grid_map(gmap)
        self._plan_from_start()
        self._notify_full()

    def apply_random_obstacles(self) -> None:
        """Rebuild the preset base grid, then scatter a fresh set of random obstacles.

        The base is rebuilt first so repeated clicks replace the previous random
        scatter instead of piling new walls on top of the old ones.
        """
        if self.is_terrain_locked():
            return
        self.config = self.config.copy()
        self.config.grid = None
        self.sim.config = self.config
        cfg, gmap = self.config.resolve_grid_map()
        self.config = cfg
        grid = gmap.grid.copy()
        rng = np.random.default_rng()
        density = self.config.random_obstacle_density
        free = grid == 0
        hits = (rng.random(grid.shape) < density) & free
        grid[hits] = 1
        self._bind_grid_buffer(grid)
        self.reset_robot()

    def clear_obstacles(self) -> None:
        if self.is_terrain_locked():
            return
        grid = self._grid_array()
        if grid is None:
            return
        grid.fill(0)
        self._bind_grid_buffer(grid)
        self.reset_robot()

    def _restore_frame(self, frame: SimulationFrame) -> None:
        self.sim.restore_frame(frame)
        self._last_plan_ok = self.sim.plan_report.path_found

    def step_forward(self) -> None:
        if not self.sim.history.at_end():
            frame = self.sim.history.step_forward_replay()
            if frame:
                self._restore_frame(frame)
            self._notify_full()
        elif self._last_plan_ok:
            self.sim.step()
            self._notify_playback()

    def step_backward(self) -> None:
        frame = self.sim.history.step_back()
        if frame:
            self._restore_frame(frame)
        self._notify_full()

    def seek_frame(self, index: int) -> None:
        frame = self.sim.history.seek(index)
        if frame:
            self._restore_frame(frame)
        self._notify_full()

    def jump_to_start(self) -> None:
        self.seek_frame(0)

    def jump_to_end(self) -> None:
        if self.sim.history.frames:
            self.seek_frame(len(self.sim.history.frames) - 1)

    def toggle_play(self) -> None:
        if self.is_pathfinding_only():
            self._playing = False
            return
        self._playing = not self._playing

    def pause(self) -> None:
        self._playing = False

    def is_playing(self) -> bool:
        return self._playing

    def tick_playback(self) -> bool:
        if self.is_pathfinding_only():
            self._playing = False
            return False
        if not self._playing or not self._last_plan_ok:
            return False
        if self.sim.history.at_end():
            sr = self.sim.step()
            if sr.finished:
                self._playing = False
                return False
        else:
            frame = self.sim.history.step_forward_replay()
            if frame:
                self._restore_frame(frame)
        return self._playing

    def initial_setup(self) -> None:
        cfg, gmap = self.config.resolve_grid_map()
        self.config = cfg
        self._bind_grid_map(gmap)
        self._plan_from_start()
        self._notify_full()
