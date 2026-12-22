"""Main tab: interactive grid editor + simulation overlay."""

from __future__ import annotations

from functools import lru_cache
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pathfinding_sim.maps.presets import get_grid_preset_metadata
from pathfinding_sim.utils.path_utils import grid_path_to_waypoints
from pathfinding_sim.visualization.grid_visualizer import (
    GridDrawState,
    display_to_cell,
    draw_grid,
    search_animation_counts,
    update_grid_image,
)
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


@lru_cache(maxsize=4)
def _load_background_image(path: str) -> np.ndarray:
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB")).copy()


def _line_cells(start: tuple[int, int], end: tuple[int, int]):
    """Yield every grid cell touched by a drag segment (Bresenham line)."""
    row, col = start
    end_row, end_col = end
    delta_col = abs(end_col - col)
    step_col = 1 if col < end_col else -1
    delta_row = -abs(end_row - row)
    step_row = 1 if row < end_row else -1
    error = delta_col + delta_row
    while True:
        yield row, col
        if (row, col) == (end_row, end_col):
            break
        doubled = 2 * error
        if doubled >= delta_row:
            error += delta_row
            col += step_col
        if doubled <= delta_col:
            error += delta_col
            row += step_row


class MainTab(ttk.Frame):
    def __init__(self, parent, bridge: SimulationBridge) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._rows = 0
        self._cols = 0
        self._dragging = False
        self._paint_mode: str | None = None
        self._last_cell: tuple[int, int] | None = None
        self._draw_state = GridDrawState()
        self._grid_image = None
        self._static_artists: list = []
        self._dynamic_artists: list = []
        self._static_cache_key: tuple | None = None
        self._search_animation_step: int | None = None
        self._search_animation_job: str | None = None
        self._search_animation_planner_id: int | None = None
        self._search_animating = False
        self._mode_var = tk.StringVar(value="obstacle")
        self._brush_size_var = tk.StringVar(value="1x1")
        self._live_replan_var = tk.BooleanVar(value=True)
        self._toolbar_pathfinding_only: bool | None = None
        self._random_btn: ttk.Button | None = None

        self._build_toolbar()
        self._build_legend()
        self.figure = Figure(figsize=(12, 12), dpi=90)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

        bridge.on_grid_update(self.refresh_fast)

    def _build_toolbar(self) -> None:
        self._toolbar = ttk.Frame(self)
        self._toolbar.pack(fill=tk.X, padx=4, pady=4)
        self._populate_toolbar()

    def _populate_toolbar(self) -> None:
        bar = self._toolbar
        for child in bar.winfo_children():
            child.destroy()
        pathfinding_only = self.bridge.is_pathfinding_only()
        self._toolbar_pathfinding_only = pathfinding_only
        allowed_modes = {"start", "goal", "target"} if pathfinding_only else {
            "obstacle", "water", "erase", "start", "goal", "target",
        }
        if self._mode_var.get() not in allowed_modes:
            self._mode_var.set("start" if pathfinding_only else "obstacle")

        ttk.Label(bar, text="Mouse mode:").pack(side=tk.LEFT, padx=(0, 4))
        mode_choices = [
            ("Draw wall", "obstacle"),
            ("Draw water", "water"),
            ("Erase", "erase"),
            ("Start", "start"),
            ("Goal", "goal"),
            ("Target+", "target"),
        ]
        if pathfinding_only:
            mode_choices = mode_choices[-3:]
        for text, mode in mode_choices:
            ttk.Radiobutton(
                bar, text=text, value=mode, variable=self._mode_var,
                command=self._on_mode_change,
            ).pack(side=tk.LEFT, padx=2)
        if not pathfinding_only:
            ttk.Label(bar, text="Brush:").pack(side=tk.LEFT, padx=(8, 2))
            ttk.Combobox(
                bar,
                textvariable=self._brush_size_var,
                values=("1x1", "3x3", "5x5", "7x7"),
                width=4,
                state="readonly",
            ).pack(side=tk.LEFT, padx=(0, 2))
            ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
            self._random_btn = ttk.Button(bar, text="Random obstacles", command=self._on_random)
            self._random_btn.pack(side=tk.LEFT, padx=2)
        else:
            self._random_btn = None
        self._search_btn = ttk.Button(bar, text="Animate search", command=self._toggle_search_animation)
        self._search_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Clear targets", command=self.bridge.clear_targets).pack(side=tk.LEFT, padx=2)
        if not pathfinding_only:
            ttk.Button(bar, text="Clear terrain", command=self._on_clear).pack(side=tk.LEFT, padx=2)
            ttk.Button(bar, text="Reset robot", command=self.bridge.reset_robot).pack(side=tk.LEFT, padx=2)
            ttk.Checkbutton(
                bar, text="Live replan", variable=self._live_replan_var,
                command=self._on_live_toggle,
            ).pack(side=tk.LEFT, padx=4)
            ttk.Label(
                bar,
                text="Path updates while drawing",
                foreground="gray",
            ).pack(side=tk.RIGHT, padx=4)
        else:
            ttk.Label(
                bar,
                text="Click a road to move markers",
                foreground="gray",
            ).pack(side=tk.RIGHT, padx=4)

    def _build_legend(self) -> None:
        self._legend = ttk.LabelFrame(self, text="Legend (markers & colors)")
        self._legend.pack(fill=tk.X, padx=4, pady=(0, 4))
        self._populate_legend()

    def _populate_legend(self) -> None:
        from pathfinding_sim.visualization.parameter_schema import (
            MARKER_LEGEND,
            PATHFINDING_MARKER_LEGEND,
        )

        for child in self._legend.winfo_children():
            child.destroy()
        row = ttk.Frame(self._legend)
        row.pack(fill=tk.X, padx=4, pady=2)
        items = PATHFINDING_MARKER_LEGEND if self.bridge.is_pathfinding_only() else MARKER_LEGEND
        for symbol, color, text in items:
            item = ttk.Frame(row)
            item.pack(side=tk.LEFT, padx=(0, 12))
            tk.Label(item, text=symbol, foreground=color, font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)
            tk.Label(item, text=text).pack(side=tk.LEFT, padx=(2, 0))

    def _sync_mode_ui(self) -> None:
        pathfinding_only = self.bridge.is_pathfinding_only()
        if pathfinding_only == self._toolbar_pathfinding_only:
            return
        self._stop_search_animation(reset=True)
        self._populate_toolbar()
        self._populate_legend()

    def _on_live_toggle(self) -> None:
        self.bridge.auto_live_replan = self._live_replan_var.get()

    def _on_mode_change(self) -> None:
        self.bridge.edit_mode = self._mode_var.get()
        self.refresh(full=True)

    def _on_random(self) -> None:
        self._stop_search_animation(reset=True)
        if self.bridge.config.grid_preset == "maze":
            self.bridge.apply_random_maze()
        else:
            self.bridge.apply_random_obstacles()

    def _sync_random_button(self) -> None:
        if self._random_btn is None:
            return
        is_maze = self.bridge.config.grid_preset == "maze"
        self._random_btn.config(text="Random maze" if is_maze else "Random obstacles")

    def _on_clear(self) -> None:
        self._stop_search_animation(reset=True)
        self.bridge.clear_obstacles()

    def _stop_search_animation(self, reset: bool = False) -> None:
        if self._search_animation_job is not None:
            self.after_cancel(self._search_animation_job)
            self._search_animation_job = None
        self._search_animating = False
        if reset:
            self._search_animation_step = None
            self._search_animation_planner_id = None
            self._search_btn.config(text="Animate search")
        elif self._search_animation_step is not None:
            self._search_btn.config(text="Resume search")

    def _toggle_search_animation(self) -> None:
        if self._search_animating:
            self._stop_search_animation()
            return

        sim = self.bridge.sim
        metrics = getattr(sim.planner, "metrics", None)
        if not metrics or not metrics.expanded_order:
            self.bridge.config = self.bridge.config.update(show_search_trace=True)
            self.bridge.sim.config = self.bridge.config
            self.bridge.replan()
            sim = self.bridge.sim
            metrics = getattr(sim.planner, "metrics", None)
        if not metrics or not metrics.expanded_order:
            return

        self.bridge.pause()
        self.bridge.config = self.bridge.config.update(show_search_trace=True)
        self.bridge.sim.config = self.bridge.config
        total = len(metrics.expanded_order) + len(sim.raw_path)
        planner_id = id(sim.planner)
        if (
            self._search_animation_step is None
            or self._search_animation_step >= total
            or self._search_animation_planner_id != planner_id
        ):
            self._search_animation_step = 0
        self._search_animation_planner_id = planner_id
        self._search_animating = True
        self._search_btn.config(text="Pause search")
        self._advance_search_animation()

    def _advance_search_animation(self) -> None:
        if not self._search_animating:
            return
        sim = self.bridge.sim
        metrics = getattr(sim.planner, "metrics", None)
        if not metrics or id(sim.planner) != self._search_animation_planner_id:
            self._stop_search_animation(reset=True)
            self.refresh(full=True)
            return
        total = len(metrics.expanded_order) + len(sim.raw_path)
        assert self._search_animation_step is not None
        if self._search_animation_step >= total:
            self._search_animating = False
            self._search_animation_job = None
            self._search_btn.config(text="Replay search")
            self.refresh(full=True)
            return
        # Aim for roughly four seconds even on large grids.
        self._search_animation_step = min(
            total,
            self._search_animation_step + max(1, total // 160),
        )
        self.refresh(full=True)
        self._search_animation_job = self.after(25, self._advance_search_animation)

    def _cell_at_event(self, event) -> tuple[int, int] | None:
        if event.inaxes != self.ax or self._rows == 0:
            return None
        return display_to_cell(event.xdata, event.ydata, self._rows, self._cols)

    def _paint_cell(self, cell: tuple[int, int]) -> None:
        brush_size = int(self._brush_size_var.get().split("x", maxsplit=1)[0])
        self.bridge.apply_cell_paint(*cell, brush_size=brush_size)

    def _on_press(self, event) -> None:
        if event.button != 1:
            return
        cell = self._cell_at_event(event)
        if cell is None:
            return
        self._stop_search_animation(reset=True)
        self._dragging = True
        self._last_cell = cell
        self.bridge.edit_mode = self._mode_var.get()
        mode = self.bridge.edit_mode
        if mode in ("obstacle", "water", "erase"):
            self._paint_mode = mode
            self._paint_cell(cell)
        else:
            self.bridge.apply_marker(*cell)

    def _on_motion(self, event) -> None:
        if not self._dragging or self._paint_mode is None:
            return
        cell = self._cell_at_event(event)
        if cell is None or cell == self._last_cell:
            return
        previous = self._last_cell
        self._last_cell = cell
        for stroke_cell in _line_cells(previous, cell):
            if stroke_cell != previous:
                self._paint_cell(stroke_cell)

    def _on_release(self, event) -> None:
        if not self._dragging:
            return
        self._dragging = False
        self._last_cell = None
        if self._paint_mode:
            self._paint_mode = None
            self.bridge.schedule_live_replan()
        elif self.bridge.edit_mode in ("start", "goal", "target"):
            self.bridge.schedule_live_replan()

    def refresh_fast(self) -> None:
        sim = self.bridge.sim
        if sim.grid is None or self._grid_image is None:
            self.refresh(full=True)
            return
        cfg = self.bridge.config
        self._draw_state = update_grid_image(
            self._grid_image,
            self._draw_state,
            sim.grid.grid,
            cfg.max_display_cells,
        )
        self.canvas.draw_idle()

    @staticmethod
    def _goal_marker(sim, cfg) -> tuple[int, int]:
        """The goal as configured; with several goals, the one the planner chose."""
        return sim.selected_goal if cfg.goals and sim.selected_goal else cfg.goal

    def _cache_key(self, sim, cfg) -> tuple:
        path = tuple(sim.raw_path) if sim.raw_path else ()
        return (
            id(sim.grid.grid) if sim.grid is not None else 0,
            cfg.grid_preset,
            path,
            cfg.start,
            self._goal_marker(sim, cfg),
            tuple(cfg.targets),
            self.bridge._last_plan_ok,
            self._mode_var.get(),
            cfg.show_cost_heatmap,
            cfg.show_search_trace,
            int(cfg.search_progress_percent),
            cfg.obstacle_proximity_weighting,
            cfg.water_cost,
            self._search_animation_step,
        )

    @staticmethod
    def _clear_artists(artists: list) -> None:
        for art in artists:
            try:
                art.remove()
            except Exception:
                pass
        artists.clear()

    def _plot_overlays(self, sim, cfg, frame, rebuild_static: bool) -> None:
        import math

        from pathfinding_sim.visualization.grid_visualizer import cell_center

        self._clear_artists(self._dynamic_artists)
        if rebuild_static:
            self._clear_artists(self._static_artists)
        ax = self.ax

        def add_plot(artists, *args, **kwargs):
            lines = ax.plot(*args, **kwargs)
            artists.extend(lines)
            return lines

        metrics = getattr(sim.planner, "metrics", None)
        goal = self._goal_marker(sim, cfg)
        animation_active = (
            self._search_animation_step is not None
            and self._search_animation_planner_id == id(sim.planner)
            and metrics is not None
        )
        shown_expanded = 0
        shown_path = len(sim.raw_path)
        if animation_active:
            shown_expanded, shown_path = search_animation_counts(
                self._search_animation_step,
                len(metrics.expanded_order),
                len(sim.raw_path),
            )
        if rebuild_static and cfg.show_cost_heatmap and cfg.obstacle_proximity_weighting:
            import numpy as np
            costs = np.ma.masked_where(
                (sim.grid.grid == 1) | (sim.grid.traversal_costs <= 1.0),
                sim.grid.traversal_costs,
            )
            image = ax.imshow(
                costs, cmap="YlOrRd", alpha=0.45, interpolation="nearest",
                origin="upper", extent=[0, self._cols, self._rows, 0], zorder=2,
            )
            self._static_artists.append(image)

        if rebuild_static and cfg.show_search_trace and metrics and metrics.expanded_order:
            count = (
                shown_expanded
                if animation_active
                else int(len(metrics.expanded_order) * cfg.search_progress_percent / 100.0)
            )
            indices = list(range(count))
            if len(indices) > 50000:
                stride = max(1, len(indices) // 50000)
                indices = indices[::stride]
            cells = [metrics.expanded_order[index] for index in indices]
            if cells:
                xs = [cell_center(r, c)[0] for r, c in cells]
                ys = [cell_center(r, c)[1] for r, c in cells]
                scatter = ax.scatter(
                    xs, ys, c=indices, cmap="viridis", s=12, alpha=0.55,
                    vmin=0, vmax=max(1, len(metrics.expanded_order) - 1), zorder=5,
                )
                self._static_artists.append(scatter)
                if animation_active and count:
                    x, y = cell_center(*metrics.expanded_order[count - 1])
                    current = ax.scatter(
                        [x], [y], marker="s", s=55, facecolors="none",
                        edgecolors="cyan", linewidths=1.8, zorder=7,
                    )
                    self._static_artists.append(current)

        if rebuild_static and sim.raw_path and self.bridge._last_plan_ok:
            visible_path = sim.raw_path[-shown_path:] if animation_active else sim.raw_path
            if visible_path:
                xs = [cell_center(r, c)[0] for r, c in visible_path]
                ys = [cell_center(r, c)[1] for r, c in visible_path]
                pathfinding_only = self.bridge.is_pathfinding_only()
                add_plot(
                    self._static_artists,
                    xs,
                    ys,
                    color="#ff2bd6" if pathfinding_only else "cyan",
                    linestyle="-",
                    linewidth=2.5 if pathfinding_only else 2,
                    marker="o",
                    markersize=3 if pathfinding_only else 4,
                    zorder=8,
                )
        if rebuild_static and not self.bridge._last_plan_ok and self._rows:
            text = ax.text(
                self._cols / 2, self._rows / 2, "No path",
                ha="center", va="center", color="red", fontsize=12, zorder=9,
            )
            self._static_artists.append(text)
        if rebuild_static and cfg.start:
            x, y = cell_center(*cfg.start)
            add_plot(self._static_artists, x, y, "go", markersize=14, zorder=9)
        if rebuild_static:
            for target in cfg.targets or []:
                x, y = cell_center(*target)
                add_plot(self._static_artists, x, y, "o", color="orange", markersize=11, zorder=9)
            if goal:
                x, y = cell_center(*goal)
                add_plot(self._static_artists, x, y, "r*", markersize=16, zorder=9)

        if not self.bridge.is_pathfinding_only():
            cur = None
            if sim.raw_path:
                index = min(sim.path_index, len(sim.raw_path) - 1)
                cur = grid_path_to_waypoints([sim.raw_path[index]])[0]
            if cur is not None:
                add_plot(self._dynamic_artists, cur[0], cur[1], "x", color="gold", markersize=12, markeredgewidth=2, zorder=12)

            trail = sim._true_trail if cfg.show_trail else None
            meas_trail = sim._meas_trail if cfg.show_measurements else None
            if trail and len(trail) > 1:
                add_plot(self._dynamic_artists, [p[0] for p in trail], [p[1] for p in trail], color="gray", alpha=0.6, linewidth=1.5, zorder=7)
            if cfg.show_measurements and meas_trail:
                add_plot(self._dynamic_artists,
                    [p[0] for p in meas_trail], [p[1] for p in meas_trail],
                    "x", color="purple", alpha=0.5, markersize=5, zorder=7,
                )

            robot_xy = None
            robot_theta = 0.0
            est_xy = None
            # During live play the head of history may lag the robot by up to
            # history_record_stride steps; draw the live pose so it tracks the trail.
            live = self.bridge.is_playing() and sim.history.at_end()
            if live:
                rs = sim.robot.get_state()
                robot_xy = (rs.x, rs.y)
                robot_theta = rs.theta
                if cfg.show_estimate and cfg.estimator_name != "none" and sim.estimator is not None:
                    es = sim.estimator.get_state()
                    est_xy = (es.x, es.y)
            elif frame:
                robot_xy = (frame.robot_true.x, frame.robot_true.y)
                robot_theta = frame.robot_true.theta
                if cfg.show_estimate and cfg.estimator_name != "none":
                    est_xy = (frame.estimate_x, frame.estimate_y)
            elif sim.raw_path:
                robot_xy = grid_path_to_waypoints([sim.raw_path[0]])[0]
                from pathfinding_sim.utils.path_tracking import initial_path_heading

                if len(sim.raw_path) > 1:
                    nx, ny = grid_path_to_waypoints([sim.raw_path[1]])[0]
                    robot_theta = initial_path_heading(
                        robot_xy, (nx, ny), eight_way=cfg.allow_diagonal,
                    )
                else:
                    gx, gy = grid_path_to_waypoints([goal])[0]
                    robot_theta = initial_path_heading(
                        robot_xy, (gx, gy), eight_way=cfg.allow_diagonal,
                    )
            elif cfg.start:
                robot_xy = grid_path_to_waypoints([cfg.start])[0]

            if robot_xy is not None:
                x, y, th = robot_xy[0], robot_xy[1], robot_theta
                length = 0.75
                hx = x + length * math.cos(th)
                hy = y + length * math.sin(th)
                add_plot(self._dynamic_artists, x, y, "o", color="dodgerblue", markersize=14,
                         markeredgecolor="navy", markeredgewidth=2, zorder=15)
                add_plot(self._dynamic_artists, [x, hx], [y, hy], color="navy", linewidth=3.5, zorder=15)
            if cfg.show_estimate and cfg.estimator_name != "none" and est_xy:
                add_plot(self._dynamic_artists, est_xy[0], est_xy[1], "+", color="lime", markersize=14, markeredgewidth=2, zorder=9)

        n = len(sim.raw_path) if sim.raw_path else 0
        title = "San Francisco route" if self.bridge.is_pathfinding_only() else f"Grid {self._rows}×{self._cols}"
        if n:
            title += f"  |  {n - 1} moves"
        if metrics:
            title += f"  |  expanded {sim.plan_report.expanded_count}  |  {sim.plan_report.planning_time_ms:.2f} ms"
        if animation_active:
            title += f"  |  search {shown_expanded}/{len(metrics.expanded_order)}  path {shown_path}/{len(sim.raw_path)}"
        ax.set_title(title)

    def refresh(self, full: bool = True) -> None:
        sim = self.bridge.sim
        cfg = self.bridge.config
        self._sync_mode_ui()
        self.bridge.edit_mode = self._mode_var.get()
        self._sync_random_button()
        if sim.grid is None:
            self._rows = self._cols = 0
            self._grid_image = None
            self.ax.clear()
            self.ax.set_title("Build a grid (sidebar: N×M → Build Grid)")
            self.canvas.draw_idle()
            return

        frame = sim.history.current()
        cache_key = self._cache_key(sim, cfg)
        if not full and self._grid_image is not None and cache_key == self._static_cache_key:
            self._plot_overlays(sim, cfg, frame, rebuild_static=False)
            self.canvas.draw_idle()
            return

        self._static_cache_key = cache_key
        self._static_artists.clear()
        self._dynamic_artists.clear()

        metadata = get_grid_preset_metadata(cfg.grid_preset)
        background = None
        if metadata.background_resource is not None:
            background = _load_background_image(str(metadata.background_resource))
        self._rows, self._cols, _, _, self._draw_state, self._grid_image = draw_grid(
            self.ax,
            sim.grid.grid,
            max_display_cells=cfg.max_display_cells,
            background=background,
        )
        self._plot_overlays(sim, cfg, frame, rebuild_static=True)
        self.canvas.draw_idle()
