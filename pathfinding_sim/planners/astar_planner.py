"""A* planner with configurable heuristic."""

from __future__ import annotations

import math

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner
from pathfinding_sim.utils.priority_queue import PriorityQueue


class AStarPlanner(BasePlanner):
    name = "astar"

    def __init__(
        self,
        heuristic: str = "euclidean",
        weight: float = 1.0,
        record_trace: bool = True,
    ) -> None:
        super().__init__(record_trace=record_trace)
        self.heuristic_name = heuristic
        self.weight = float(weight)
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError("A* weight must be a finite, non-negative number")

    def _heuristic(self, a: Cell, b: Cell, allow_diagonal: bool) -> float:
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        # Manhattan only stays admissible on 4-connected grids; with diagonals
        # it overestimates (e.g. h=2 for a √2 step), so fall back to octile.
        if self.heuristic_name == "octile" or (self.heuristic_name == "manhattan" and allow_diagonal):
            return (dr + dc) + (math.sqrt(2) - 2.0) * min(dr, dc)
        if self.heuristic_name == "manhattan":
            return float(dr + dc)
        return math.hypot(dr, dc)

    def find_path(self, grid: GridMap, start: Cell, goal: Cell) -> list[Cell] | None:
        self._start_search(start)
        if not grid.is_walkable(start) or not grid.is_walkable(goal):
            return None
        if start == goal:
            return self._finish_search(grid, [start])

        diag = grid.allow_diagonal
        frontier = PriorityQueue[Cell]()
        frontier.push(self.weight * self._heuristic(start, goal, diag), start)
        came_from: dict[Cell, Cell] = {}
        g_score: dict[Cell, float] = {start: 0.0}
        closed: set[Cell] = set()
        open_cells: set[Cell] = {start}

        while not frontier.empty():
            current = frontier.pop()
            # Lazy deletion: skip stale entries left behind by cheaper relaxations.
            if current in closed:
                continue
            open_cells.discard(current)
            closed.add(current)
            self._expanded(current)
            if current == goal:
                return self._finish_search(grid, self._reconstruct_path(came_from, goal))
            for neighbor, move_cost in grid.get_neighbors(current):
                tentative = g_score[current] + move_cost
                first_discovery = neighbor not in g_score
                if first_discovery or tentative < g_score[neighbor]:
                    g_score[neighbor] = tentative
                    came_from[neighbor] = current
                    f = tentative + self.weight * self._heuristic(neighbor, goal, diag)
                    frontier.push(f, neighbor)
                    if neighbor not in closed:
                        open_cells.add(neighbor)
                        if first_discovery:
                            self._discovered(len(open_cells))
                        else:
                            self._frontier_size(len(open_cells))
        return None
