"""Pure helper tests for visualization behavior."""

from pathfinding_sim.visualization.grid_visualizer import search_animation_counts
from pathfinding_sim.visualization.control_panel import parameter_is_visible
from pathfinding_sim.visualization.app_window import playback_step_budget
from pathfinding_sim.visualization.tabs.main_tab import _line_cells


def test_search_animation_has_expansion_then_path_phases() -> None:
    assert search_animation_counts(0, 5, 3) == (0, 0)
    assert search_animation_counts(4, 5, 3) == (4, 0)
    assert search_animation_counts(6, 5, 3) == (5, 1)
    assert search_animation_counts(99, 5, 3) == (5, 3)


def test_drag_line_fills_cells_between_mouse_events() -> None:
    assert list(_line_cells((1, 1), (1, 5))) == [
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
    ]


def test_planner_specific_controls_only_show_when_relevant() -> None:
    assert parameter_is_visible("astar_weight", "astar", False)
    assert not parameter_is_visible("astar_weight", "dijkstra", False)
    assert parameter_is_visible("obstacle_proximity_weighting", "dijkstra", False)
    assert not parameter_is_visible("obstacle_proximity_weighting", "greedy", False)
    assert not parameter_is_visible("water_cost", "astar", False)
    assert parameter_is_visible("water_cost", "astar", True)
    assert not parameter_is_visible("show_cost_heatmap", "bfs", True)


def test_controller_estimator_and_control_state_visibility() -> None:
    assert parameter_is_visible("kp_heading", "astar", False, controller_name="pid")
    assert not parameter_is_visible("kp_heading", "astar", False, controller_name="pure_pursuit")
    assert not parameter_is_visible("show_estimate", "astar", False, estimator_name="none")
    assert parameter_is_visible("show_estimate", "astar", False, estimator_name="kalman")
    assert not parameter_is_visible(
        "sensor_noise_std", "astar", False,
        estimator_name="none", control_state_mode="true",
        show_measurements=False, show_estimate=False,
    )
    assert parameter_is_visible(
        "sensor_noise_std", "astar", False,
        estimator_name="none", control_state_mode="measured",
        show_measurements=False, show_estimate=False,
    )


def test_pathfinding_only_mode_hides_robot_and_fixed_map_controls() -> None:
    for key in (
        "grid_rows", "random_obstacle_density", "controller_name",
        "sensor_noise_std", "show_trail", "sim_speed",
    ):
        assert not parameter_is_visible(
            key, "astar", False, pathfinding_only=True,
        )
    assert parameter_is_visible(
        "planner_name", "astar", False, pathfinding_only=True,
    )
    assert parameter_is_visible(
        "show_search_trace", "astar", False, pathfinding_only=True,
    )


def test_playback_multiplier_is_applied_once() -> None:
    steps, credit = playback_step_budget(0.1, 2.0, 0.05)
    assert steps == 4
    assert credit == 0.0


def test_playback_budget_accumulates_fractional_steps() -> None:
    steps, credit = playback_step_budget(0.025, 1.0, 0.05)
    assert steps == 0
    steps, credit = playback_step_budget(0.025, 1.0, 0.05, credit)
    assert steps == 1
    assert credit == 0.0
