"""Breadth-first search planner (unweighted shortest path in steps)."""

from __future__ import annotations

from collections import deque

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner


class BFSPlanner(BasePlanner):
    name = "bfs"

    def find_path(self, grid: GridMap, start: Cell, goal: Cell) -> list[Cell] | None:
        self._start_search(start)
        if not grid.is_walkable(start) or not grid.is_walkable(goal):
            return None
        if start == goal:
            return self._finish_search(grid, [start])

        q: deque[Cell] = deque([start])
        came_from: dict[Cell, Cell] = {}
        visited = {start}

        while q:
            current = q.popleft()
            self._expanded(current)
            if current == goal:
                return self._finish_search(grid, self._reconstruct_path(came_from, goal))
            for neighbor, _ in grid.get_neighbors(current):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                came_from[neighbor] = current
                q.append(neighbor)
                self._discovered(len(q))
        return None
