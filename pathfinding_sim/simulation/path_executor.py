"""Runs path planning according to config mode."""

from __future__ import annotations

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner


class PathExecutor:
    @staticmethod
    def plan(
        planner: BasePlanner,
        grid: GridMap,
        config: SimulationConfig,
    ) -> tuple[list[Cell] | None, Cell | None]:
        """
        Returns (path, selected_goal) for nearest-goal mode.
        selected_goal is None unless goals list is used.
        """
        start = config.start
        if config.goals:
            result = planner.find_path_to_nearest_goal(grid, start, config.goals)
            if result is None:
                return None, None
            goal, path, _ = result
            return path, goal
        if config.targets:
            path = planner.find_path_through_targets(
                grid, start, config.targets, config.goal
            )
            return path, config.goal
        path = planner.find_path(grid, start, config.goal)
        return path, config.goal
