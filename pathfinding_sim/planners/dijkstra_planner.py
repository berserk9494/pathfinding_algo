"""Dijkstra shortest-path planner."""

from __future__ import annotations

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner
from pathfinding_sim.utils.priority_queue import PriorityQueue


class DijkstraPlanner(BasePlanner):
    name = "dijkstra"

    def find_path(self, grid: GridMap, start: Cell, goal: Cell) -> list[Cell] | None:
        self._start_search(start)
        if not grid.is_walkable(start) or not grid.is_walkable(goal):
            return None
        if start == goal:
            return self._finish_search(grid, [start])

        frontier = PriorityQueue[Cell]()
        frontier.push(0.0, start)
        came_from: dict[Cell, Cell] = {}
        cost: dict[Cell, float] = {start: 0.0}
        visited: set[Cell] = set()
        open_cells: set[Cell] = {start}

        while not frontier.empty():
            current = frontier.pop()
            # Lazy deletion: skip stale entries left behind by cheaper relaxations.
            if current in visited:
                continue
            open_cells.discard(current)
            visited.add(current)
            self._expanded(current)
            if current == goal:
                return self._finish_search(grid, self._reconstruct_path(came_from, goal))
            for neighbor, move_cost in grid.get_neighbors(current):
                new_cost = cost[current] + move_cost
                first_discovery = neighbor not in cost
                if first_discovery or new_cost < cost[neighbor]:
                    cost[neighbor] = new_cost
                    came_from[neighbor] = current
                    frontier.push(new_cost, neighbor)
                    if neighbor not in visited:
                        open_cells.add(neighbor)
                        if first_discovery:
                            self._discovered(len(open_cells))
                        else:
                            self._frontier_size(len(open_cells))
        return None
