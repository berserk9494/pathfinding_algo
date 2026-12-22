"""Abstract base class for path planners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.utils.path_utils import path_cost


@dataclass
class PlannerMetrics:
    expanded_count: int = 0
    generated_count: int = 0
    max_frontier_size: int = 0
    path_cost: float = float("inf")
    expanded_order: list[Cell] = field(default_factory=list)


class BasePlanner(ABC):
    name: str = "base"

    def __init__(self, record_trace: bool = True) -> None:
        self.metrics = PlannerMetrics()
        self.record_trace = record_trace

    def _start_search(self, start: Cell) -> None:
        self.metrics = PlannerMetrics(generated_count=1, max_frontier_size=1)

    def _discovered(self, frontier_size: int) -> None:
        self.metrics.generated_count += 1
        self.metrics.max_frontier_size = max(self.metrics.max_frontier_size, frontier_size)

    def _frontier_size(self, frontier_size: int) -> None:
        self.metrics.max_frontier_size = max(self.metrics.max_frontier_size, frontier_size)

    def _expanded(self, cell: Cell) -> None:
        self.metrics.expanded_count += 1
        if self.record_trace:
            self.metrics.expanded_order.append(cell)

    def _finish_search(self, grid: GridMap, path: list[Cell] | None) -> list[Cell] | None:
        self.metrics.path_cost = path_cost(grid, path) if path else float("inf")
        return path

    @abstractmethod
    def find_path(self, grid: GridMap, start: Cell, goal: Cell) -> list[Cell] | None:
        raise NotImplementedError

    def find_path_through_targets(
        self,
        grid: GridMap,
        start: Cell,
        targets: list[Cell],
        goal: Cell,
    ) -> list[Cell] | None:
        path: list[Cell] = []
        expanded: list[Cell] = []
        expanded_count = 0
        generated_count = 0
        max_frontier = 0
        current = start
        for waypoint in list(targets) + [goal]:
            segment = self.find_path(grid, current, waypoint)
            if segment is None:
                return None
            expanded.extend(self.metrics.expanded_order)
            expanded_count += self.metrics.expanded_count
            generated_count += self.metrics.generated_count
            max_frontier = max(max_frontier, self.metrics.max_frontier_size)
            if path:
                path.extend(segment[1:])
            else:
                path.extend(segment)
            current = waypoint
        self.metrics = PlannerMetrics(
            expanded_count=expanded_count,
            generated_count=generated_count,
            expanded_order=expanded,
            max_frontier_size=max_frontier,
            path_cost=path_cost(grid, path),
        )
        return path

    def find_path_to_nearest_goal(
        self,
        grid: GridMap,
        start: Cell,
        goals: list[Cell],
    ) -> tuple[Cell, list[Cell], float] | None:
        best: tuple[Cell, list[Cell], float] | None = None
        best_metrics: PlannerMetrics | None = None
        for g in goals:
            p = self.find_path(grid, start, g)
            if p is None:
                continue
            cost = path_cost(grid, p)
            if best is None or cost < best[2]:
                best = (g, p, cost)
                best_metrics = PlannerMetrics(
                    expanded_count=self.metrics.expanded_count,
                    generated_count=self.metrics.generated_count,
                    expanded_order=list(self.metrics.expanded_order),
                    max_frontier_size=self.metrics.max_frontier_size,
                    path_cost=cost,
                )
        if best_metrics is not None:
            self.metrics = best_metrics
        return best

    @staticmethod
    def _reconstruct_path(came_from: dict[Cell, Cell], goal: Cell) -> list[Cell]:
        path = [goal]
        while path[-1] in came_from:
            path.append(came_from[path[-1]])
        path.reverse()
        return path
