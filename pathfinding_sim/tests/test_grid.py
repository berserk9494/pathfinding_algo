"""Tests for grid construction, walkability, and start/goal fixing."""

from __future__ import annotations

import numpy as np
import pytest

from pathfinding_sim.maps.grid_builder import GridBuilder
from pathfinding_sim.maps.grid_io import load_grid_file, save_grid_file
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.maps.presets import build_grid_from_preset, get_grid_preset_metadata
from pathfinding_sim.maps.san_francisco import (
    SAN_FRANCISCO_DEFAULT_GOAL,
    SAN_FRANCISCO_DEFAULT_START,
)
from pathfinding_sim.planners import create_planner


def test_border_walls_and_walkability() -> None:
    grid = GridBuilder.empty(5, 5).border_walls().build()
    assert not grid.is_walkable((0, 0))
    assert not grid.is_walkable((0, 2))
    assert grid.is_walkable((2, 2))
    # Out-of-bounds is never walkable.
    assert not grid.is_walkable((-1, 0))
    assert not grid.is_walkable((5, 5))


def test_fix_start_goal_moves_off_walls() -> None:
    grid = GridBuilder.empty(6, 6).border_walls().build()
    s, g = grid.fix_start_goal((0, 0), (5, 5))
    assert grid.is_walkable(s)
    assert grid.is_walkable(g)
    assert s != g


def test_blocked_start_corner_does_not_move_a_free_goal_corner() -> None:
    arr = np.zeros((6, 6), dtype=np.uint8)
    arr[:2, :2] = 1
    assert GridMap(arr).corner_start_goal() == ((0, 2), (4, 4))


@pytest.mark.parametrize("extension", [".npy", ".txt", ".csv"])
def test_grid_file_round_trip(tmp_path, extension: str) -> None:
    grid = np.array([[0, 1, 2], [2, 0, 1]], dtype=np.uint8)
    path = tmp_path / f"grid{extension}"
    save_grid_file(grid, path)
    assert path.is_file()
    assert np.array_equal(load_grid_file(path), grid)


def test_saving_to_an_unsupported_format_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        save_grid_file(np.zeros((2, 2), dtype=np.uint8), tmp_path / "grid.png")


@pytest.mark.parametrize(("text", "message"), [
    ("00x0\n0110\n", "line 1"),
    ("000\n00\n", "same length"),
    ("# only a comment\n", "No grid rows"),
])
def test_malformed_text_grid_is_reported(tmp_path, text: str, message: str) -> None:
    path = tmp_path / "grid.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_grid_file(path)


def test_fix_start_goal_separates_coincident_cells() -> None:
    grid = GridBuilder.empty(6, 6).build()
    s, g = grid.fix_start_goal((2, 2), (2, 2))
    assert s != g
    assert grid.is_walkable(g)


def test_nearest_walkable_snaps_to_closest_free_cell() -> None:
    arr = np.ones((7, 7), dtype=np.uint8)
    arr[2, 4] = 0
    arr[5, 5] = 0
    grid = GridMap(arr)
    assert grid.nearest_walkable((2, 2), max_radius=3) == (2, 4)
    assert grid.nearest_walkable((0, 0), max_radius=1) is None


def test_maze_is_deterministic_with_seed() -> None:
    a = GridBuilder.empty(21, 21).maze(seed=7).numpy()
    b = GridBuilder.empty(21, 21).maze(seed=7).numpy()
    c = GridBuilder.empty(21, 21).maze(seed=8).numpy()
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_even_maze_keeps_requested_dimensions() -> None:
    maze = build_grid_from_preset("maze", rows=20, cols=20)
    assert maze.grid.shape == (20, 20)


@pytest.mark.parametrize("preset", ["demo_10x10", "random_large", "maze"])
def test_standard_preset_default_size_is_20x20(preset: str) -> None:
    metadata = get_grid_preset_metadata(preset)
    grid = build_grid_from_preset(preset, rows=20, cols=20)
    assert metadata.default_size == (20, 20)
    assert grid.grid.shape == (20, 20)


def test_large_maze_avoids_recursion_limit_and_connects_every_cell() -> None:
    rows = cols = 201
    maze = GridBuilder.empty(rows, cols).maze(seed=11).numpy()
    logical_cells = ((rows - 1) // 2) * ((cols - 1) // 2)

    # A perfect maze contains every logical cell and exactly one connecting
    # passage for each cell after the first.
    assert int(np.sum(maze == 0)) == 2 * logical_cells - 1
    assert np.all(maze[0, :] == 1)
    assert np.all(maze[-1, :] == 1)
    assert np.all(maze[:, 0] == 1)
    assert np.all(maze[:, -1] == 1)


def test_random_obstacles_reproducible_with_seed() -> None:
    a = GridBuilder.empty(20, 20).random_obstacles(density=0.3, seed=1).numpy()
    b = GridBuilder.empty(20, 20).random_obstacles(density=0.3, seed=1).numpy()
    assert np.array_equal(a, b)


def test_diagonal_cost_is_sqrt2() -> None:
    grid = GridMap(np.zeros((3, 3), dtype=np.uint8), allow_diagonal=True)
    costs = {cell: cost for cell, cost in grid.get_neighbors((1, 1))}
    assert costs[(0, 0)] == grid.diagonal_cost
    assert costs[(0, 1)] == grid.orthogonal_cost


def test_obstacle_proximity_costs_form_decreasing_safety_band() -> None:
    arr = np.zeros((7, 7), dtype=np.uint8)
    arr[3, 3] = 1
    costs = GridMap.obstacle_proximity_costs(arr, radius=2, max_penalty=4.0)
    assert costs[3, 2] == pytest.approx(5.0)
    assert costs[3, 1] == pytest.approx(3.0)
    assert costs[3, 0] == pytest.approx(1.0)


def test_clearance_distance_map_is_cached_until_occupancy_changes() -> None:
    arr = np.zeros((5, 5), dtype=np.uint8)
    arr[2, 2] = 1
    grid = GridMap(arr)
    first = grid.obstacle_distances()
    assert grid.obstacle_distances() is first
    grid.grid[1, 1] = 1
    grid.refresh_traversal_costs(False, occupancy_changed=True)
    assert grid.obstacle_distances() is not first


def test_water_is_walkable_and_weighted_only_when_enabled() -> None:
    arr = np.zeros((3, 4), dtype=np.uint8)
    arr[1, 2] = 2
    grid = GridMap(arr)
    assert grid.is_walkable((1, 2))
    assert np.isinf(grid.obstacle_distances()[1, 2])

    grid.refresh_traversal_costs(False, water_cost=8.0)
    assert grid.traversal_costs[1, 2] == pytest.approx(1.0)
    grid.refresh_traversal_costs(True, radius=1, max_penalty=0.0, water_cost=8.0)
    assert grid.traversal_costs[1, 2] == pytest.approx(8.0)


def test_ascii_grid_supports_water() -> None:
    grid = GridBuilder.from_ascii(".#~\n..2").build()
    assert not grid.is_walkable((0, 1))
    assert grid.grid[0, 2] == 2
    assert grid.grid[1, 2] == 2


def test_san_francisco_preset_is_a_connected_locked_road_map() -> None:
    grid = build_grid_from_preset("san_francisco")
    metadata = get_grid_preset_metadata("san_francisco")

    assert grid.grid.shape == (512, 512)
    assert set(np.unique(grid.grid).tolist()) == {0, 1}
    assert metadata.pathfinding_only is True
    assert metadata.terrain_locked is True
    assert metadata.background_resource is not None
    assert metadata.background_resource.is_file()
    assert grid.is_walkable(SAN_FRANCISCO_DEFAULT_START)
    assert grid.is_walkable(SAN_FRANCISCO_DEFAULT_GOAL)

    path = create_planner("astar").find_path(
        grid,
        SAN_FRANCISCO_DEFAULT_START,
        SAN_FRANCISCO_DEFAULT_GOAL,
    )
    assert path is not None
    assert path[0] == SAN_FRANCISCO_DEFAULT_START
    assert path[-1] == SAN_FRANCISCO_DEFAULT_GOAL
