"""Greedy best-first search (heuristic only)."""

from __future__ import annotations

import math

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner
from pathfinding_sim.utils.priority_queue import PriorityQueue


class GreedyBestFirstPlanner(BasePlanner):
    name = "greedy"

    def find_path(self, grid: GridMap, start: Cell, goal: Cell) -> list[Cell] | None:
        self._start_search(start)
        if not grid.is_walkable(start) or not grid.is_walkable(goal):
            return None
        if start == goal:
            return self._finish_search(grid, [start])

        def h(a: Cell, b: Cell) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1])

        frontier = PriorityQueue[Cell]()
        frontier.push(h(start, goal), start)
        came_from: dict[Cell, Cell] = {}
        visited = {start}

        while not frontier.empty():
            current = frontier.pop()
            self._expanded(current)
            if current == goal:
                return self._finish_search(grid, self._reconstruct_path(came_from, goal))
            for neighbor, _ in grid.get_neighbors(current):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                came_from[neighbor] = current
                frontier.push(h(neighbor, goal), neighbor)
                self._discovered(len(frontier))
        return None
