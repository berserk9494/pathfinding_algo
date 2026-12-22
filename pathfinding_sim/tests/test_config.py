"""Tests for SimulationConfig YAML round-trip and grid resolution."""

from __future__ import annotations

import numpy as np
import pytest

from pathfinding_sim.config import SimulationConfig


def test_yaml_round_trip_preserves_fields(tmp_path) -> None:
    cfg = SimulationConfig(
        grid_preset="random_large",
        grid_rows=30,
        grid_cols=30,
        planner_name="astar",
        astar_weight=2.5,
        controller_name="pid",
        allow_diagonal=True,
        targets=[(2, 2), (5, 5)],
        max_linear_speed=2.0,
        path_lookahead_cells=9,
    )
    path = tmp_path / "cfg.yaml"
    cfg.to_yaml(path)
    loaded = SimulationConfig.from_yaml(path)

    assert loaded.grid_preset == cfg.grid_preset
    assert loaded.planner_name == cfg.planner_name
    assert loaded.astar_weight == cfg.astar_weight
    assert loaded.allow_diagonal is True
    assert loaded.targets == [(2, 2), (5, 5)]
    assert loaded.max_linear_speed == 2.0
    assert loaded.path_lookahead_cells == 9
    assert loaded.create_planner().weight == 2.5


def test_yaml_grid_round_trip(tmp_path) -> None:
    arr = np.array([[0, 2], [1, 0]], dtype=np.uint8)
    cfg = SimulationConfig(grid=arr)
    path = tmp_path / "grid_cfg.yaml"
    cfg.to_yaml(path)
    loaded = SimulationConfig.from_yaml(path)
    assert loaded.grid is not None
    assert np.array_equal(loaded.grid, arr)


def test_resolve_grid_map_fixes_out_of_bounds_goal() -> None:
    cfg = SimulationConfig(
        grid=None,
        grid_preset="demo_10x10",
        grid_rows=10,
        grid_cols=10,
        start=(1, 1),
        goal=(99, 99),
    )
    resolved, gmap = cfg.resolve_grid_map()
    assert gmap.is_walkable(resolved.start)
    assert gmap.is_walkable(resolved.goal)


def test_default_config_resolves() -> None:
    cfg = SimulationConfig.default()
    resolved, gmap = cfg.resolve_grid_map()
    assert gmap.rows == 20 and gmap.cols == 20
    assert gmap.is_walkable(resolved.start)


def test_legacy_empty_preset_migrates_to_demo(tmp_path) -> None:
    path = tmp_path / "legacy.yaml"
    path.write_text("grid_preset: empty_bordered\n", encoding="utf-8")
    assert SimulationConfig.from_yaml(path).grid_preset == "demo_10x10"


def test_bfs_is_replaced_when_weighted() -> None:
    cfg = SimulationConfig.default().update(
        planner_name="bfs", allow_diagonal=False, obstacle_proximity_weighting=True,
    )
    resolved, _ = cfg.resolve_grid_map()
    assert resolved.planner_name == "dijkstra"


def test_san_francisco_config_uses_fixed_dimensions_and_valid_defaults() -> None:
    cfg = SimulationConfig(grid=None, grid_preset="san_francisco")
    resolved, grid = cfg.resolve_grid_map()

    assert (resolved.grid_rows, resolved.grid_cols) == (512, 512)
    assert grid.is_walkable(resolved.start)
    assert grid.is_walkable(resolved.goal)
    assert resolved.start != resolved.goal


def test_preset_kwargs_can_override_density() -> None:
    cfg = SimulationConfig(
        grid_preset="random_large",
        grid_rows=20,
        grid_cols=20,
        grid_preset_kwargs={"density": 0.0},
    )
    _, grid = cfg.resolve_grid_map()
    assert (grid.grid[1:-1, 1:-1] == 0).all()


@pytest.mark.parametrize(("name", "value"), [
    ("dt", 0),
    ("dt", float("nan")),
    ("dt", "fast"),
    ("waypoint_tolerance", -0.1),
    ("sensor_noise_std", -1.0),
    ("grid_rows", 0),
    ("random_obstacle_density", 1.5),
    ("planner_name", "dijkstar"),
    ("grid_preset", "missing"),
])
def test_invalid_settings_are_rejected(name: str, value) -> None:
    with pytest.raises(ValueError, match=name):
        SimulationConfig(**{name: value})


def test_unknown_yaml_setting_warns_with_suggestion(tmp_path) -> None:
    path = tmp_path / "typo.yaml"
    path.write_text("planer_name: bfs\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="Did you mean 'planner_name'"):
        SimulationConfig.from_yaml(path)


def test_retired_yaml_settings_are_ignored_quietly(tmp_path, recwarn) -> None:
    path = tmp_path / "old.yaml"
    path.write_text("auto_replan: true\nstuck_patience_steps: 5\n", encoding="utf-8")
    SimulationConfig.from_yaml(path)
    assert len(recwarn) == 0
