"""Path progress, targets, markers, and history across replans."""

from __future__ import annotations

import random

import numpy as np
import pytest

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.simulation.simulator import Simulator
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


def _open_config(**overrides) -> SimulationConfig:
    settings = dict(
        grid=np.zeros((10, 20), dtype=np.uint8),
        start=(5, 2),
        goal=(5, 17),
        sensor_noise_std=0.0,
        max_linear_speed=2.0,
        history_record_stride=1,
    )
    settings.update(overrides)
    return SimulationConfig(**settings)


def _bridge(steps: int = 0, **overrides) -> SimulationBridge:
    bridge = SimulationBridge(_open_config(**overrides))
    bridge.initial_setup()
    for _ in range(steps):
        bridge.sim.step()
    return bridge


def _run_visiting(config: SimulationConfig) -> tuple[Simulator, bool, set]:
    simulator = Simulator(config, record_history=False)
    assert simulator.replan()
    simulator.reset_simulation()
    cells = set()
    while not simulator.step().finished:
        state = simulator.robot.get_state()
        cells.add(simulator.grid.from_continuous(state.x, state.y))
    return simulator, not simulator.time_limit_reached, cells


def test_robot_returns_from_dead_end_target() -> None:
    grid = np.ones((5, 14), dtype=np.uint8)
    grid[2, 1:13] = 0
    grid[1, 4] = 0
    _, reached, cells = _run_visiting(_open_config(
        grid=grid, start=(2, 4), targets=[(2, 11)], goal=(1, 4), allow_diagonal=False,
    ))
    assert reached
    assert (2, 11) in cells


def test_passing_the_goal_on_the_way_to_a_target_does_not_finish_the_run() -> None:
    simulator, reached, cells = _run_visiting(_open_config(targets=[(5, 15)], goal=(5, 5)))
    assert reached
    assert (5, 15) in cells
    assert simulator.time < 60.0


def test_moving_goal_mid_run_changes_the_path() -> None:
    bridge = _bridge(steps=40)
    bridge.edit_mode = "goal"
    bridge.apply_marker(1, 10)
    bridge._run_live_replan()
    assert bridge.sim.raw_path[-1] == (1, 10)
    assert bridge.sim.selected_goal == (1, 10)


def test_mid_run_replan_keeps_unvisited_targets_only() -> None:
    bridge = _bridge(targets=[(5, 5), (1, 12)])
    while (5, 5) not in bridge.sim.visited_targets():
        bridge.sim.step()
    for _ in range(2):  # Visited targets must also survive a second replan.
        bridge.replan()
        assert (1, 12) in bridge.sim.raw_path
        # The robot is standing on the visited target, so the path may begin there.
        assert (5, 5) not in bridge.sim.raw_path[1:]
        assert bridge.sim.visited_targets() == [(5, 5)]
    assert bridge.config.targets == [(5, 5), (1, 12)]


def test_reset_robot_returns_to_start_mid_run() -> None:
    bridge = _bridge(steps=40)
    assert bridge.sim.robot.get_state().x > 3.0
    bridge.reset_robot()
    state = bridge.sim.robot.get_state()
    assert (state.x, state.y) == (2.5, 5.5)
    assert bridge.sim.time == 0.0


def test_reset_simulation_after_live_replan_starts_at_start_marker() -> None:
    bridge = _bridge(steps=40)
    bridge.replan()
    assert bridge.sim.raw_path[0] != (5, 2)
    bridge.reset_simulation()
    assert bridge.sim.raw_path[0] == (5, 2)
    assert bridge.sim.robot.get_state().x == 2.5


def test_moving_start_before_the_run_moves_the_robot() -> None:
    bridge = _bridge()
    bridge.edit_mode = "start"
    bridge.apply_marker(8, 3)
    bridge._run_live_replan()
    state = bridge.sim.robot.get_state()
    assert (state.x, state.y) == (3.5, 8.5)


def test_clear_targets_replans_without_them() -> None:
    bridge = _bridge(targets=[(1, 10)])
    assert (1, 10) in bridge.sim.raw_path
    bridge.clear_targets()
    assert (1, 10) not in bridge.sim.raw_path


def test_auto_start_goal_applies_immediately() -> None:
    bridge = _bridge()
    bridge.apply_parameter("auto_place_start_goal", True)
    assert (bridge.config.start, bridge.config.goal) == ((1, 1), (8, 18))
    assert (bridge.sim.raw_path[0], bridge.sim.raw_path[-1]) == ((1, 1), (8, 18))


def test_marker_is_redrawn_when_live_replan_is_off() -> None:
    bridge = _bridge()
    redraws = []
    bridge.on_update(lambda: redraws.append(1))
    bridge.auto_live_replan = False
    bridge.edit_mode = "goal"
    bridge.apply_marker(1, 1)
    assert redraws


def test_scrubbing_across_a_replan_restores_the_matching_path() -> None:
    bridge = _bridge(steps=60)
    old_path = bridge.sim.raw_path
    assert bridge.apply_cell_paint(5, 15)
    bridge._run_live_replan()
    new_path = bridge.sim.raw_path
    assert new_path != old_path

    bridge.seek_frame(30)
    assert bridge.sim.raw_path == old_path
    bridge.jump_to_end()
    assert bridge.sim.raw_path == new_path
    assert (5, 15) not in new_path

    # Restarting from an old frame must not reuse the path through the new wall.
    bridge.seek_frame(30)
    bridge.reset_simulation()
    assert bridge.sim.raw_path[0] == (5, 2)
    assert (5, 15) not in bridge.sim.raw_path


def test_line_of_sight_never_misses_a_wall() -> None:
    rng = random.Random(1)
    clear = 0
    for _ in range(400):
        walls = np.array([[rng.random() < 0.2 for _ in range(8)] for _ in range(8)], dtype=np.uint8)
        grid = GridMap(walls)
        x0, y0, x1, y1 = (rng.uniform(0, 8) for _ in range(4))
        if not grid.segment_is_walkable(x0, y0, x1, y1):
            continue
        clear += 1
        for i in range(1001):
            t = i / 1000
            assert grid.is_position_walkable(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
    assert clear > 50


def test_line_of_sight_ignores_cells_touched_only_at_a_corner() -> None:
    grid = GridMap(np.array([[0, 1], [1, 0]], dtype=np.uint8))
    assert grid.cells_along_segment(0.5, 0.5, 1.5, 1.5) == [(0, 0), (1, 1)]


@pytest.mark.parametrize("process_noise", [0.0, 0.1])
def test_kalman_accepts_a_noise_free_sensor(process_noise: float) -> None:
    result = Simulator(_open_config(
        estimator_name="kalman", kalman_process_noise=process_noise,
    )).run()
    assert result.reached_goal


def test_sensor_seed_makes_runs_repeatable() -> None:
    def trail(simulator: Simulator) -> list:
        simulator.run()
        return list(simulator._true_trail)

    config = _open_config(sensor_noise_std=0.1, control_state_mode="measured", sensor_seed=3)
    simulator = Simulator(config)
    first = trail(simulator)
    assert trail(simulator) == first
    assert trail(Simulator(config)) == first
    assert trail(Simulator(config.update(sensor_seed=4))) != first
