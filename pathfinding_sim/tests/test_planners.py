"""Tests for the grid pathfinding planners."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pathfinding_sim.maps.grid_map import Cell, GridMap
from pathfinding_sim.planners import PLANNER_REGISTRY, create_planner

OPTIMAL_PLANNERS = ["bfs", "dijkstra", "astar"]
ALL_PLANNERS = list(PLANNER_REGISTRY)


def _open_grid(rows: int, cols: int, allow_diagonal: bool = False) -> GridMap:
    return GridMap(np.zeros((rows, cols), dtype=np.uint8), allow_diagonal=allow_diagonal)


def _path_cost(grid: GridMap, path: list[Cell]) -> float:
    total = 0.0
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        total += math.hypot(r1 - r0, c1 - c0)
    return total


@pytest.mark.parametrize("name", OPTIMAL_PLANNERS)
def test_orthogonal_shortest_path_length(name: str) -> None:
    grid = _open_grid(1, 5)
    path = create_planner(name).find_path(grid, (0, 0), (0, 4))
    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (0, 4)
    # Five collinear cells on an open row.
    assert len(path) == 5


@pytest.mark.parametrize("name", ALL_PLANNERS)
def test_trivial_start_equals_goal(name: str) -> None:
    grid = _open_grid(5, 5)
    assert create_planner(name).find_path(grid, (2, 2), (2, 2)) == [(2, 2)]


@pytest.mark.parametrize("name", ALL_PLANNERS)
def test_start_or_goal_on_obstacle_returns_none(name: str) -> None:
    arr = np.zeros((3, 3), dtype=np.uint8)
    arr[1, 1] = 1
    grid = GridMap(arr)
    # start == goal but on a wall must not return a path through the wall.
    assert create_planner(name).find_path(grid, (1, 1), (1, 1)) is None
    assert create_planner(name).find_path(grid, (1, 1), (0, 0)) is None


@pytest.mark.parametrize("name", OPTIMAL_PLANNERS)
def test_no_path_when_goal_enclosed(name: str) -> None:
    # (0,0) is walled off from the rest of the grid.
    arr = np.array(
        [
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )
    grid = GridMap(arr)
    assert create_planner(name).find_path(grid, (0, 0), (2, 2)) is None


def test_astar_optimal_with_diagonals_matches_dijkstra() -> None:
    grid = _open_grid(6, 6, allow_diagonal=True)
    dij = create_planner("dijkstra").find_path(grid, (0, 0), (5, 5))
    # Manhattan would be inadmissible with diagonals; octile keeps A* optimal.
    astar = create_planner("astar")
    astar.heuristic_name = "manhattan"
    a_path = astar.find_path(grid, (0, 0), (5, 5))
    assert dij is not None and a_path is not None
    assert _path_cost(grid, a_path) == pytest.approx(_path_cost(grid, dij))


def test_diagonal_does_not_cut_corners() -> None:
    arr = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    grid = GridMap(arr, allow_diagonal=True)
    neighbors = {cell for cell, _ in grid.get_neighbors((0, 0))}
    assert (1, 1) not in neighbors
    assert create_planner("astar").find_path(grid, (0, 0), (1, 1)) is None


def test_astar_and_dijkstra_match_on_weighted_grid() -> None:
    arr = np.zeros((7, 9), dtype=np.uint8)
    arr[1:6, 4] = 1
    arr[3, 4] = 0
    terrain = GridMap.obstacle_proximity_costs(arr, radius=2, max_penalty=8.0)
    grid = GridMap(arr, traversal_costs=terrain)
    dijkstra = create_planner("dijkstra")
    astar = create_planner("astar")
    d_path = dijkstra.find_path(grid, (3, 0), (3, 8))
    a_path = astar.find_path(grid, (3, 0), (3, 8))
    assert d_path is not None and a_path is not None
    from pathfinding_sim.utils.path_utils import path_cost
    assert path_cost(grid, a_path) == pytest.approx(path_cost(grid, d_path))
    assert astar.metrics.expanded_count <= dijkstra.metrics.expanded_count


def test_astar_heuristic_weight_is_configurable() -> None:
    default_astar = create_planner("astar")
    weighted_astar = create_planner("astar", weight=1.2)
    assert default_astar.weight == 1.0
    assert weighted_astar.weight == 1.2


@pytest.mark.parametrize("weight", [-1.0, math.inf, math.nan])
def test_astar_rejects_invalid_heuristic_weight(weight: float) -> None:
    with pytest.raises(ValueError, match="weight"):
        create_planner("astar", weight=weight)


def test_weight_penalty_can_prefer_more_steps_with_lower_cost() -> None:
    arr = np.zeros((5, 7), dtype=np.uint8)
    costs = np.ones_like(arr, dtype=float)
    costs[2, 1:6] = 10.0
    grid = GridMap(arr, traversal_costs=costs)
    dijkstra_path = create_planner("dijkstra").find_path(grid, (2, 0), (2, 6))
    bfs_path = create_planner("bfs").find_path(grid, (2, 0), (2, 6))
    assert dijkstra_path is not None and bfs_path is not None
    from pathfinding_sim.utils.path_utils import path_cost
    assert len(dijkstra_path) > len(bfs_path)
    assert path_cost(grid, dijkstra_path) < path_cost(grid, bfs_path)


@pytest.mark.parametrize("name", ["dijkstra", "astar"])
def test_weighted_planner_avoids_expensive_water(name: str) -> None:
    arr = np.zeros((3, 5), dtype=np.uint8)
    arr[1, 1:4] = 2
    grid = GridMap(arr)
    grid.refresh_traversal_costs(True, radius=1, max_penalty=0.0, water_cost=8.0)
    path = create_planner(name).find_path(grid, (1, 0), (1, 4))
    assert path is not None
    assert all(grid.grid[cell] != 2 for cell in path)


def test_trace_can_be_disabled_without_losing_counts() -> None:
    grid = _open_grid(8, 8)
    planner = create_planner("astar", record_trace=False)
    path = planner.find_path(grid, (0, 0), (7, 7))
    assert path is not None
    assert planner.metrics.expanded_count > 0
    assert planner.metrics.generated_count > 0
    assert planner.metrics.expanded_order == []
