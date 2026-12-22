"""Declarative parameter specs for auto-built control panel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

OnChange = Literal["replan", "reset_sim", "redraw", "hot_update", "rebuild_grid"]
WidgetType = Literal["slider", "spinbox", "combobox", "checkbox"]


@dataclass
class ParameterSpec:
    key: str
    label: str
    widget: WidgetType
    group: str
    on_change: OnChange = "redraw"
    min_val: float = 0.0
    max_val: float = 100.0
    step: float = 0.01
    choices: list[str] | None = None
    is_int: bool = False
    format_str: str = "{:.3f}"
    help: str = ""


GRID_PRESET_CHOICES = ["demo_10x10", "random_large", "maze", "san_francisco"]

PARAMETER_SPECS: list[ParameterSpec] = [
    ParameterSpec("grid_preset", "Grid preset", "combobox", "Map", "rebuild_grid",
                  choices=GRID_PRESET_CHOICES,
                  help="Starting map template used when you click Build Grid. "
                       "San Francisco shows the city's streets as a locked, road-only pathfinding view. "
                       "When 'maze' is selected the Main-tab toolbar button generates a new maze; "
                       "for every other preset it scatters random obstacles."),
    ParameterSpec("grid_rows", "Rows N", "spinbox", "Map", "rebuild_grid", 5, 500, 1, is_int=True, format_str="{}",
                  help="Number of grid rows (N), 5 to 500. Press Enter or click Build Grid to apply a typed value."),
    ParameterSpec("grid_cols", "Cols M", "spinbox", "Map", "rebuild_grid", 5, 500, 1, is_int=True, format_str="{}",
                  help="Number of grid columns (M), 5 to 500. Press Enter or click Build Grid to apply a typed value."),
    ParameterSpec("random_obstacle_density", "Obstacle density", "slider", "Map", "rebuild_grid", 0, 0.6, 0.05,
                  help="Fraction of free cells turned into walls by Random obstacles "
                       "and the random_large preset (0 = none, 0.6 = very dense)."),
    ParameterSpec("auto_place_start_goal", "Auto start/goal", "checkbox", "Map", "replan",
                  help="Move start and goal to opposite free corners now and each time "
                       "a grid is built. You can still place them elsewhere afterwards."),
    ParameterSpec(
        "allow_diagonal",
        "8-way motion",
        "checkbox",
        "Planning",
        "replan",
        help="Allow 8-direction (diagonal) movement for both the planner and the robot. "
             "Off = 4-direction (up/down/left/right) only.",
    ),
    ParameterSpec("planner_name", "Planner", "combobox", "Planning", "replan",
                  choices=["bfs", "dijkstra", "astar", "greedy"],
                  help="BFS is available only for 4-way, equal-cost movement. Dijkstra and A* "
                       "support weights; Greedy is fast but not optimal."),
    ParameterSpec("astar_weight", "A* heuristic weight", "slider", "Planning", "replan", 0, 1.4, 0.1,
                  format_str="{:.1f}",
                  help="Multiplier in f(n) = g(n) + weight * h(n). 1 is standard A*; "
                       "larger values favor speed over optimality, and 0 behaves like Dijkstra."),
    ParameterSpec("obstacle_proximity_weighting", "Weighted terrain costs", "checkbox", "Planning", "replan",
                  help="Penalize cells close to walls and make water expensive. Available for Dijkstra and A*; enabling it automatically replaces BFS with Dijkstra."),
    ParameterSpec("obstacle_weight_radius", "Safety radius", "spinbox", "Planning", "replan", 1, 20, 1,
                  is_int=True, format_str="{}", help="Number of cells around obstacles that receive an added cost."),
    ParameterSpec("obstacle_max_penalty", "Maximum wall penalty", "slider", "Planning", "replan", 0, 20, 0.25,
                  help="Extra traversal multiplier on cells closest to an obstacle."),
    ParameterSpec("water_cost", "Water traversal cost", "slider", "Planning", "replan", 1, 30, 0.5,
                  help="Cost of entering a blue water cell when weighted terrain costs are enabled."),
    ParameterSpec("show_cost_heatmap", "Show cost heatmap", "checkbox", "Display", "redraw",
                  help="Overlay wall-proximity and water traversal costs on the grid."),
    ParameterSpec("show_search_trace", "Show search expansion", "checkbox", "Display", "redraw",
                  help="Color cells in the order the selected planner expanded them."),
    ParameterSpec("search_progress_percent", "Search progress", "slider", "Display", "redraw", 0, 100, 1,
                  format_str="{:.0f}%", help="Show the search expansion up to this percentage."),
    ParameterSpec("controller_name", "Controller", "combobox", "Advanced", "reset_sim",
                  choices=["pid", "pure_pursuit"],
                  help="Steering controller that converts the path into velocity commands. "
                       "PID tracks heading error; Pure Pursuit chases a look-ahead point."),
    ParameterSpec("estimator_name", "Estimator", "combobox", "Advanced", "reset_sim",
                  choices=["none", "kalman"],
                  help="State estimator for the noisy position sensor. "
                       "none = use raw measurements; kalman = smooth them with a Kalman filter."),
    ParameterSpec("control_state_mode", "Control state", "combobox", "Advanced", "redraw",
                  choices=["true", "measured", "estimated"],
                  help="Which position the controller steers from: true (perfect), "
                       "measured (raw noisy sensor), or estimated (estimator output). "
                       "Heading is assumed known in all three modes."),
    ParameterSpec("max_linear_speed", "Robot max speed v", "slider", "Advanced", "hot_update", 0.1, 15.0, 0.05,
                  format_str="{:.2f} m/s",
                  help="Maximum physical forward speed. Actual speed is lower near turns, walls, and the goal."),
    ParameterSpec("max_angular_speed", "Robot max turn ω", "slider", "Advanced", "hot_update", 0.1, 6.0, 0.05,
                  format_str="{:.2f} rad/s",
                  help="Hard cap on the robot's turning rate in radians per second (physics)."),
    ParameterSpec("path_lookahead_cells", "Path lookahead", "spinbox", "Advanced", "redraw", 1, 50, 1,
                  is_int=True, format_str="{} cells",
                  help="Number of straight, collision-free path cells the robot may target ahead. Higher values let it reach maximum speed on open paths."),
    ParameterSpec("sim_speed", "Playback multiplier", "slider", "Advanced", "redraw", 0.25, 12.0, 0.25,
                  format_str="{:.2f}×",
                  help="How fast the GUI replays the simulation. Affects playback only, "
                       "not the robot's physical speed."),
    ParameterSpec("dt", "Sim timestep dt", "slider", "Advanced", "reset_sim", 0.01, 0.2, 0.01, format_str="{:.3f}s",
                  help="Simulation timestep in seconds. Smaller = more accurate but slower to run."),
    ParameterSpec("max_simulation_time", "Max run time", "slider", "Advanced", "reset_sim", 10, 800, 1,
                  format_str="{:.0f}s",
                  help="Time budget after which a run is force-stopped if the goal hasn't been "
                       "reached (status shows TIME LIMIT). The effective cap is the larger of this "
                       "value and the estimated time needed to traverse the path."),
    ParameterSpec("waypoint_tolerance", "Path tolerance", "slider", "Advanced", "reset_sim", 0.05, 0.5, 0.01,
                  help="Distance in metres within which the next path cell counts as reached."),
    ParameterSpec("kp_heading", "PID Kp heading", "slider", "Advanced", "hot_update", 0, 15, 0.1,
                  help="PID proportional gain on heading error. Higher = snappier turning, "
                       "but too high oscillates."),
    ParameterSpec("ki_heading", "PID Ki heading", "slider", "Advanced", "hot_update", 0, 5, 0.01,
                  help="PID integral gain on heading error. Removes steady bias; "
                       "too high causes overshoot."),
    ParameterSpec("kd_heading", "PID Kd heading", "slider", "Advanced", "hot_update", 0, 5, 0.1,
                  help="PID derivative gain on heading error. Damps oscillation."),
    ParameterSpec("sensor_noise_std", "Sensor noise σ", "slider", "Advanced", "hot_update", 0, 0.5, 0.01,
                  help="Standard deviation of the Gaussian noise added to position measurements."),
    ParameterSpec("show_measurements", "Show measurements", "checkbox", "Display", "redraw",
                  help="Show the noisy measurement markers and trail on the grid (purple)."),
    ParameterSpec("show_estimate", "Show estimate", "checkbox", "Display", "redraw",
                  help="Show the estimator's position estimate on the grid (green +)."),
    ParameterSpec("show_trail", "Show trail", "checkbox", "Display", "redraw",
                  help="Show the robot's true path trail on the grid (gray)."),
    # Performance / rendering knobs — collapsed by default in the panel.
    ParameterSpec("graphs_refresh_stride", "Graph refresh stride", "slider", "Advanced", "redraw", 1, 20, 1,
                  format_str="every {:.0f}", is_int=True,
                  help="Redraw the Graphs tab once every N playback ticks. "
                       "Higher = smoother/faster playback but choppier graphs."),
    ParameterSpec("history_record_stride", "History record stride", "spinbox", "Advanced", "redraw", 1, 50, 1,
                  is_int=True, format_str="{}",
                  help="Record one playback frame every N simulation steps. Higher = less memory "
                       "and faster long runs, but coarser timeline scrubbing."),
    ParameterSpec("live_replan_delay_ms", "Live replan delay", "slider", "Advanced", "redraw", 50, 800, 50,
                  format_str="{:.0f} ms", is_int=True,
                  help="Pause after the last edit before the path is recomputed while you draw "
                       "obstacles. Higher = fewer recomputes on big grids."),
]


MARKER_LEGEND: list[tuple[str, str, str]] = [
    ("\u25a0", "#2f9ed8", "Water (traversable)"),
    ("\u25cf", "green", "Start"),
    ("\u2605", "red", "Goal"),
    ("\u25cf", "darkorange", "Target"),
    ("\u25cf", "dodgerblue", "Robot (navy line = heading)"),
    ("\u2715", "goldenrod", "Current path cell"),
    ("+", "#2ca02c", "Estimated position"),
    ("\u2501", "#0099aa", "Planned path"),
    ("\u25a0", "#440154", "Search expansion (early to late)"),
    ("\u25a1", "cyan", "Current search cell"),
    ("\u2501", "gray", "True trail"),
    ("\u2715", "purple", "Noisy measurements"),
]

PATHFINDING_MARKER_LEGEND: list[tuple[str, str, str]] = [
    ("\u2501", "black", "Road (walkable)"),
    ("\u25cf", "green", "Start"),
    ("\u2605", "red", "Goal"),
    ("\u25cf", "darkorange", "Target"),
    ("\u2501", "#ff2bd6", "Planned path"),
    ("\u25a0", "#440154", "Search expansion (early to late)"),
    ("\u25a1", "cyan", "Current search cell"),
]
