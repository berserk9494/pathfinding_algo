"""Traced pathfinding searches for step-by-step notebook visualization."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners.base_planner import BasePlanner
from pathfinding_sim.utils.priority_queue import PriorityQueue


@dataclass
class SearchSnapshot:
    visited: set[Cell] = field(default_factory=set)
    frontier: set[Cell] = field(default_factory=set)
    current: Cell | None = None
    path: list[Cell] | None = None


@dataclass
class SearchTraceResult:
    path: list[Cell] | None
    steps: list[SearchSnapshot]
    expanded_count: int


def _reconstruct(came_from: dict[Cell, Cell], goal: Cell) -> list[Cell]:
    return BasePlanner._reconstruct_path(came_from, goal)


def _frontier_cells_bfs(q: deque[Cell]) -> set[Cell]:
    return set(q)


def _frontier_cells_pq(pq: PriorityQueue[Cell]) -> set[Cell]:
    return {item for _, _, item in pq._heap}


def trace_bfs(grid: GridMap, start: Cell, goal: Cell) -> SearchTraceResult:
    steps: list[SearchSnapshot] = []
    expanded = 0
    if start == goal:
        return SearchTraceResult([start], [SearchSnapshot(current=start, path=[start])], 0)
    if not grid.is_walkable(start) or not grid.is_walkable(goal):
        return SearchTraceResult(None, steps, 0)

    q: deque[Cell] = deque([start])
    came_from: dict[Cell, Cell] = {}
    visited = {start}
    steps.append(SearchSnapshot(visited=set(visited), frontier=_frontier_cells_bfs(q), current=start))

    while q:
        current = q.popleft()
        expanded += 1
        if current == goal:
            path = _reconstruct(came_from, goal)
            steps.append(
                SearchSnapshot(visited=set(visited), frontier=set(), current=current, path=path)
            )
            return SearchTraceResult(path, steps, expanded)
        for neighbor, _ in grid.get_neighbors(current):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            came_from[neighbor] = current
            q.append(neighbor)
        steps.append(
            SearchSnapshot(
                visited=set(visited),
                frontier=_frontier_cells_bfs(q),
                current=current,
            )
        )
    return SearchTraceResult(None, steps, expanded)


def trace_dijkstra(grid: GridMap, start: Cell, goal: Cell) -> SearchTraceResult:
    steps: list[SearchSnapshot] = []
    expanded = 0
    if start == goal:
        return SearchTraceResult([start], [SearchSnapshot(current=start, path=[start])], 0)
    if not grid.is_walkable(start) or not grid.is_walkable(goal):
        return SearchTraceResult(None, steps, 0)

    frontier = PriorityQueue[Cell]()
    frontier.push(0.0, start)
    came_from: dict[Cell, Cell] = {}
    cost: dict[Cell, float] = {start: 0.0}
    visited: set[Cell] = set()
    steps.append(
        SearchSnapshot(visited=set(), frontier=_frontier_cells_pq(frontier), current=start)
    )

    while not frontier.empty():
        current = frontier.pop()
        if current in visited:
            continue
        visited.add(current)
        expanded += 1
        if current == goal:
            path = _reconstruct(came_from, goal)
            steps.append(
                SearchSnapshot(visited=set(visited), frontier=set(), current=current, path=path)
            )
            return SearchTraceResult(path, steps, expanded)
        for neighbor, move_cost in grid.get_neighbors(current):
            new_cost = cost[current] + move_cost
            if neighbor not in cost or new_cost < cost[neighbor]:
                cost[neighbor] = new_cost
                came_from[neighbor] = current
                frontier.push(new_cost, neighbor)
        steps.append(
            SearchSnapshot(
                visited=set(visited),
                frontier=_frontier_cells_pq(frontier),
                current=current,
            )
        )
    return SearchTraceResult(None, steps, expanded)


def _heuristic(name: str, a: Cell, b: Cell) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    if name == "manhattan":
        return float(dr + dc)
    return math.hypot(dr, dc)


def trace_astar(
    grid: GridMap, start: Cell, goal: Cell, heuristic: str = "euclidean"
) -> SearchTraceResult:
    steps: list[SearchSnapshot] = []
    expanded = 0
    if start == goal:
        return SearchTraceResult([start], [SearchSnapshot(current=start, path=[start])], 0)
    if not grid.is_walkable(start) or not grid.is_walkable(goal):
        return SearchTraceResult(None, steps, 0)

    frontier = PriorityQueue[Cell]()
    frontier.push(_heuristic(heuristic, start, goal), start)
    came_from: dict[Cell, Cell] = {}
    g_score: dict[Cell, float] = {start: 0.0}
    closed: set[Cell] = set()
    steps.append(
        SearchSnapshot(visited=set(), frontier=_frontier_cells_pq(frontier), current=start)
    )

    while not frontier.empty():
        current = frontier.pop()
        if current in closed:
            continue
        closed.add(current)
        expanded += 1
        if current == goal:
            path = _reconstruct(came_from, goal)
            steps.append(
                SearchSnapshot(visited=set(closed), frontier=set(), current=current, path=path)
            )
            return SearchTraceResult(path, steps, expanded)
        for neighbor, move_cost in grid.get_neighbors(current):
            tentative = g_score[current] + move_cost
            if neighbor not in g_score or tentative < g_score[neighbor]:
                g_score[neighbor] = tentative
                came_from[neighbor] = current
                f = tentative + _heuristic(heuristic, neighbor, goal)
                frontier.push(f, neighbor)
        steps.append(
            SearchSnapshot(
                visited=set(closed),
                frontier=_frontier_cells_pq(frontier),
                current=current,
            )
        )
    return SearchTraceResult(None, steps, expanded)


def trace_greedy(grid: GridMap, start: Cell, goal: Cell) -> SearchTraceResult:
    steps: list[SearchSnapshot] = []
    expanded = 0
    if start == goal:
        return SearchTraceResult([start], [SearchSnapshot(current=start, path=[start])], 0)
    if not grid.is_walkable(start) or not grid.is_walkable(goal):
        return SearchTraceResult(None, steps, 0)

    def h(a: Cell, b: Cell) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    frontier = PriorityQueue[Cell]()
    frontier.push(h(start, goal), start)
    came_from: dict[Cell, Cell] = {}
    visited = {start}
    steps.append(
        SearchSnapshot(visited=set(visited), frontier=_frontier_cells_pq(frontier), current=start)
    )

    while not frontier.empty():
        current = frontier.pop()
        expanded += 1
        if current == goal:
            path = _reconstruct(came_from, goal)
            steps.append(
                SearchSnapshot(visited=set(visited), frontier=set(), current=current, path=path)
            )
            return SearchTraceResult(path, steps, expanded)
        for neighbor, _ in grid.get_neighbors(current):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            came_from[neighbor] = current
            frontier.push(h(neighbor, goal), neighbor)
        steps.append(
            SearchSnapshot(
                visited=set(visited),
                frontier=_frontier_cells_pq(frontier),
                current=current,
            )
        )
    return SearchTraceResult(None, steps, expanded)


TRACE_REGISTRY = {
    "bfs": trace_bfs,
    "dijkstra": trace_dijkstra,
    "astar": trace_astar,
    "greedy": trace_greedy,
}


def trace_search(
    name: str,
    grid: GridMap,
    start: Cell,
    goal: Cell,
    **kwargs,
) -> SearchTraceResult:
    if name == "astar":
        return trace_astar(grid, start, goal, heuristic=kwargs.get("heuristic", "euclidean"))
    if name not in TRACE_REGISTRY:
        raise ValueError(f"Unknown trace algorithm: {name}")
    return TRACE_REGISTRY[name](grid, start, goal)
