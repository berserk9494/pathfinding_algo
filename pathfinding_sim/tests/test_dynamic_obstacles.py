"""Robot-aware replanning after live map edits."""

from __future__ import annotations

import numpy as np

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.robot.robot_state import RobotState
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


def _traveling_bridge(weighted: bool = False) -> SimulationBridge:
    grid = np.zeros((7, 9), dtype=np.uint8)
    cfg = SimulationConfig(
        grid=grid,
        start=(3, 1),
        goal=(3, 7),
        allow_diagonal=False,
        planner_name="astar",
        obstacle_proximity_weighting=weighted,
        obstacle_weight_radius=2,
        obstacle_max_penalty=4.0,
    )
    bridge = SimulationBridge(cfg)
    bridge.initial_setup()
    bridge.sim.robot.reset(RobotState(x=3.5, y=3.5, theta=0.0))
    bridge.sim.time = 1.0
    return bridge


def test_live_obstacle_replans_from_robot_and_preserves_pose() -> None:
    bridge = _traveling_bridge(weighted=True)
    before = bridge.sim.robot.get_state()
    bridge._playing = True

    assert bridge.apply_cell_paint(3, 4)
    assert not bridge.is_playing()
    bridge._run_live_replan()

    after = bridge.sim.robot.get_state()
    assert (after.x, after.y, after.theta) == (before.x, before.y, before.theta)
    assert bridge.sim.raw_path[0] == (3, 3)
    assert (3, 4) not in bridge.sim.raw_path
    assert bridge.sim.grid.traversal_costs[2, 4] > 1.0
    assert bridge.is_playing()


def test_live_obstacle_cannot_replace_robot_cell() -> None:
    bridge = _traveling_bridge()
    assert not bridge.apply_cell_paint(3, 3)
    assert bridge.sim.grid.grid[3, 3] == 0


def test_large_brush_paints_area_but_skips_robot_cell() -> None:
    bridge = _traveling_bridge()

    assert bridge.apply_cell_paint(3, 3, brush_size=3)
    expected = np.ones((3, 3), dtype=np.uint8)
    expected[1, 1] = 0
    np.testing.assert_array_equal(bridge.sim.grid.grid[2:5, 2:5], expected)


def test_large_brush_is_clipped_at_grid_edge() -> None:
    bridge = _traveling_bridge()
    bridge.edit_mode = "water"

    assert bridge.apply_cell_paint(0, 0, brush_size=5)
    assert np.all(bridge.sim.grid.grid[0:3, 0:3] == 2)
    assert bridge.sim.grid.grid[3, 3] == 0


def test_live_water_is_walkable_and_receives_cost() -> None:
    bridge = _traveling_bridge(weighted=True)
    bridge.edit_mode = "water"
    assert bridge.apply_cell_paint(2, 4)
    bridge._run_live_replan()
    assert bridge.sim.grid.is_walkable((2, 4))
    assert bridge.sim.grid.traversal_costs[2, 4] == bridge.config.water_cost


def test_selecting_greedy_disables_unused_terrain_costs() -> None:
    bridge = _traveling_bridge(weighted=True)

    bridge.apply_parameter("planner_name", "greedy")

    assert bridge.config.planner_name == "greedy"
    assert not bridge.config.obstacle_proximity_weighting
    assert np.all(bridge.sim.grid.traversal_costs[bridge.sim.grid.grid == 0] == 1.0)


def test_live_obstacle_stops_robot_when_no_path_remains() -> None:
    bridge = _traveling_bridge()
    bridge._playing = True
    for row in range(7):
        assert bridge.apply_cell_paint(row, 4)
    bridge._run_live_replan()

    assert not bridge._last_plan_ok
    assert bridge.sim.raw_path == []
    assert not bridge.is_playing()

    bridge.edit_mode = "erase"
    assert bridge.apply_cell_paint(3, 4)
    bridge._run_live_replan()
    assert bridge._last_plan_ok
    assert bridge.sim.raw_path[0] == (3, 3)
