"""Main tabbed application window."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.visualization.control_panel import ControlPanel
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge
from pathfinding_sim.visualization.tabs.graphs_tab import GraphsTab
from pathfinding_sim.visualization.tabs.main_tab import MainTab
from pathfinding_sim.visualization.tabs.summary_tab import SummaryTab


def playback_step_budget(
    elapsed_seconds: float,
    playback_multiplier: float,
    simulation_dt: float,
    credit: float = 0.0,
) -> tuple[int, float]:
    """Convert wall time to simulation steps, applying speed exactly once."""
    earned = max(0.0, elapsed_seconds) * max(0.0, playback_multiplier) / max(1e-9, simulation_dt)
    total = max(0.0, credit) + earned
    steps = int(total)
    return steps, total - steps


class AppWindow:
    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.root = tk.Tk()
        self.root.title("Pathfinding Simulation")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = min(1600, max(1200, int(screen_width * 0.92)))
        window_height = min(1000, max(780, int(screen_height * 0.90)))
        self.root.geometry(f"{window_width}x{window_height}")
        self.root.minsize(1100, 700)
        self.bridge = SimulationBridge(config)
        self._timeline_var = tk.IntVar(value=0)
        self._play_tick = 0
        self._playback_credit = 0.0
        self._last_tick_wall_time = time.perf_counter()
        self._pathfinding_only_ui: bool | None = None
        self._build_ui()
        self.bridge.attach_ui(self.root)
        self.bridge.on_update(self._refresh_all)
        self.bridge.on_playback(self._refresh_playback)
        self.bridge.initial_setup()
        self.notebook.bind("<<NotebookTabChanged>>", lambda _event: self._refresh_visible_tab())
        self._schedule_tick()

    def _build_ui(self) -> None:
        main = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main, width=320)
        main.add(left, weight=0)
        self.control_panel = ControlPanel(left, self.bridge)
        self.control_panel.pack(fill=tk.BOTH, expand=True)

        right = ttk.Frame(main)
        main.add(right, weight=1)

        toolbar = ttk.Frame(right)
        self.playback_toolbar = toolbar
        toolbar.pack(fill=tk.X, padx=4, pady=4)
        ttk.Button(toolbar, text="Play", command=self._on_play).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Pause", command=self.bridge.pause).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Step Fwd", command=self._on_step_fwd).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Step Back", command=self._on_step_back).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Start", command=self.bridge.jump_to_start).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="End", command=self.bridge.jump_to_end).pack(side=tk.LEFT, padx=2)

        self.timeline = ttk.Scale(
            toolbar, from_=0, to=0, orient=tk.HORIZONTAL, variable=self._timeline_var,
            command=self._on_scrub,
        )
        self.timeline.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(right, textvariable=self.status_var)
        self.status_label.pack(fill=tk.X, padx=4)

        notebook = ttk.Notebook(right)
        self.notebook = notebook
        notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.main_tab = MainTab(notebook, self.bridge)
        self.graphs_tab = GraphsTab(notebook, self.bridge)
        f_sum = ttk.Frame(notebook)
        self.summary_frame = f_sum
        self.summary_tab = SummaryTab(f_sum, self.bridge)
        notebook.add(self.main_tab, text="Main (grid)")
        notebook.add(self.graphs_tab, text="Graphs")
        notebook.add(f_sum, text="Summary")

    def _sync_mode_ui(self) -> None:
        pathfinding_only = self.bridge.is_pathfinding_only()
        if pathfinding_only == self._pathfinding_only_ui:
            return
        self._pathfinding_only_ui = pathfinding_only
        if pathfinding_only:
            self.bridge.pause()
            self.playback_toolbar.pack_forget()
            self.notebook.hide(self.graphs_tab)
            self.notebook.hide(self.summary_frame)
            self.root.title("San Francisco Pathfinding")
        else:
            self.playback_toolbar.pack(
                fill=tk.X,
                padx=4,
                pady=4,
                before=self.status_label,
            )
            self.notebook.add(self.graphs_tab, text="Graphs")
            self.notebook.add(self.summary_frame, text="Summary")
            self.root.title("Pathfinding Simulation")

    def _on_play(self) -> None:
        self.bridge.toggle_play()

    def _on_step_fwd(self) -> None:
        self.bridge.pause()
        self.bridge.step_forward()

    def _on_step_back(self) -> None:
        self.bridge.pause()
        self.bridge.step_backward()

    def _on_scrub(self, _value: str) -> None:
        idx = int(float(self._timeline_var.get()))
        self.bridge.pause()
        self.bridge.seek_frame(idx)

    def _update_status(self) -> None:
        snap = self.bridge.get_snapshot()
        cfg = self.bridge.config
        path_len = len(self.bridge.sim.raw_path)
        extra = ""
        if not snap.path_found:
            extra = " | NO PATH"
        elif self.bridge.sim.recovering:
            extra = " | RECOVERING"
        elif self.bridge.sim.collision_stopped:
            extra = " | COLLISION"
        elif self.bridge.sim.time_limit_reached:
            extra = " | TIME LIMIT"
        path = self.bridge.sim.raw_path
        wp_i = min(self.bridge.sim.path_index + 1, len(path)) if path else 0
        wp_n = len(path)
        report = self.bridge.sim.plan_report
        if self.bridge.is_pathfinding_only():
            result = "PATH FOUND" if snap.path_found else "NO PATH"
            moves = max(0, path_len - 1)
            cost = f"{report.path_cost:.2f}" if snap.path_found else "—"
            self.status_var.set(
                f"{cfg.planner_name.upper()} | {result} | moves={moves} | cost={cost} | "
                f"expanded={report.expanded_count} | plan={report.planning_time_ms:.2f}ms"
            )
            return
        planner_info = ""
        if self.bridge.sim.raw_path:
            planner_info = f" | cost={report.path_cost:.2f}"
        planner_info += f" | expanded={report.expanded_count} | plan={report.planning_time_ms:.2f}ms"
        self.status_var.set(
            f"Frame {snap.frame_index + 1}/{snap.frame_count} | t={snap.sim_time:.2f}s | "
            f"err={snap.goal_distance:.3f} | progress {wp_i}/{wp_n} | path={path_len} | "
            f"{'PLAY' if snap.playing else 'PAUSE'}{planner_info}{extra}"
        )

    def _refresh_visible_tab(self, full: bool = True) -> None:
        """Redraw the selected tab only; the others redraw when they are opened."""
        selected = self.notebook.select()
        if selected == str(self.main_tab):
            self.main_tab.refresh(full=full)
        elif selected == str(self.graphs_tab):
            stride = max(1, int(self.bridge.config.graphs_refresh_stride))
            if full or self._play_tick % stride == 0:
                self.graphs_tab.refresh()
        elif selected == str(self.summary_frame):
            self.summary_tab.refresh()

    def _refresh_playback(self) -> None:
        """Light refresh during Play."""
        self._play_tick += 1
        n = max(0, len(self.bridge.sim.history.frames) - 1)
        self.timeline.configure(to=max(0, n))
        self._timeline_var.set(self.bridge.sim.history.cursor)
        self._update_status()
        self._refresh_visible_tab(full=False)

    def _refresh_all(self) -> None:
        if self.bridge.consume_light_refresh():
            return
        self._sync_mode_ui()
        n = max(0, len(self.bridge.sim.history.frames) - 1)
        self.timeline.configure(to=max(0, n))
        if not self.bridge.is_playing():
            self._timeline_var.set(self.bridge.sim.history.cursor)
        self._update_status()
        self._refresh_visible_tab()

    def _schedule_tick(self) -> None:
        now = time.perf_counter()
        elapsed = min(0.25, now - self._last_tick_wall_time)
        self._last_tick_wall_time = now
        if self.bridge.is_playing():
            steps, self._playback_credit = playback_step_budget(
                elapsed,
                self.bridge.config.sim_speed,
                self.bridge.config.dt,
                self._playback_credit,
            )
            # Bound catch-up work so a temporarily blocked GUI stays responsive.
            steps = min(steps, 200)
            for _ in range(steps):
                if not self.bridge.tick_playback():
                    break
            if steps and not self.bridge.consume_light_refresh():
                self._refresh_playback()
        else:
            self._playback_credit = 0.0
        self.root.after(16, self._schedule_tick)

    def run(self) -> None:
        self.root.mainloop()
