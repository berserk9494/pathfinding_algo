"""Robot lookahead and speed regression tests."""

from __future__ import annotations

import numpy as np
import pytest

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.simulation.path_progress import straight_lookahead_target
from pathfinding_sim.simulation.simulator import Simulator


def test_lookahead_reaches_along_straight_run_but_stops_before_turn() -> None:
    grid = GridMap(np.zeros((6, 8), dtype=np.uint8))
    path = [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)]

    target, index = straight_lookahead_target(
        grid, path, x=1.5, y=1.5, start_index=1, lookahead_cells=20,
    )

    assert index == 2
    assert target == (3.5, 1.5)

    target, index = straight_lookahead_target(
        grid, path, x=1.5, y=1.5, start_index=0, lookahead_cells=20,
    )
    assert index == 2
    assert target == (3.5, 1.5)


def test_robot_can_reach_configured_speed_on_long_straight_path() -> None:
    grid = np.zeros((5, 30), dtype=np.uint8)
    config = SimulationConfig(
        grid=grid,
        start=(2, 1),
        goal=(2, 28),
        planner_name="astar",
        controller_name="pid",
        allow_diagonal=False,
        sensor_noise_std=0.0,
        max_linear_speed=10.0,
        path_lookahead_cells=15,
    )
    simulator = Simulator(config)
    assert simulator.replan()
    simulator.reset_simulation()

    result = simulator.step()

    assert not result.collided
    assert simulator._last_control.v == 10.0
    assert simulator.robot.get_state().x > 1.5


def test_history_restores_the_single_path_progress_index() -> None:
    grid = np.zeros((5, 20), dtype=np.uint8)
    simulator = Simulator(SimulationConfig(
        grid=grid,
        start=(2, 1),
        goal=(2, 18),
        allow_diagonal=False,
        sensor_noise_std=0.0,
        max_linear_speed=2.0,
        history_record_stride=1,
    ))
    assert simulator.replan()
    simulator.reset_simulation()
    first_frame = simulator.history.frames[0]
    for _ in range(20):
        simulator.step()

    assert simulator.path_index > first_frame.path_index
    simulator.restore_frame(first_frame)
    assert simulator.path_index == first_frame.path_index


@pytest.mark.parametrize("controller_name", ["pid", "pure_pursuit"])
def test_high_speed_lookahead_safely_follows_right_angle_corridor(controller_name: str) -> None:
    grid = np.ones((7, 21), dtype=np.uint8)
    grid[1, 1:19] = 0
    grid[1:6, 18] = 0
    config = SimulationConfig(
        grid=grid,
        start=(1, 1),
        goal=(5, 18),
        planner_name="astar",
        controller_name=controller_name,
        allow_diagonal=False,
        sensor_noise_std=0.0,
        max_linear_speed=10.0,
        max_angular_speed=3.0,
        path_lookahead_cells=15,
        max_simulation_time=90.0,
    )

    result = Simulator(config).run()

    assert result.reached_goal
    assert not result.collision_stopped
