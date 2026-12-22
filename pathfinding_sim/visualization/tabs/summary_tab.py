"""Text summary tab with robot location/status log."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import scrolledtext, ttk

from pathfinding_sim.simulation.history_buffer import SimulationFrame
from pathfinding_sim.utils.path_utils import grid_path_to_waypoints
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


class SummaryTab:
    _LOG_LIMIT = 200

    _COLUMNS = ("frame", "time", "x", "y", "cell", "theta", "status", "wp", "goal_err")

    def __init__(self, parent, bridge: SimulationBridge) -> None:
        self.bridge = bridge

        self.text = scrolledtext.ScrolledText(parent, wrap=tk.WORD, font=("Consolas", 10), height=12)
        self.text.pack(fill=tk.X, padx=4, pady=(4, 2))

        log_frame = ttk.LabelFrame(parent, text="Robot location log")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=(2, 4))

        tree_wrap = ttk.Frame(log_frame)
        tree_wrap.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.tree = ttk.Treeview(
            tree_wrap,
            columns=self._COLUMNS,
            show="headings",
            height=14,
        )
        yscroll = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=yscroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)

        headings = {
            "frame": ("Frame", 52),
            "time": ("Time", 60),
            "x": ("X", 56),
            "y": ("Y", 56),
            "cell": ("Cell", 72),
            "theta": ("θ", 52),
            "status": ("Status", 88),
            "wp": ("Path", 44),
            "goal_err": ("Goal err", 72),
        }
        for col, (label, width) in headings.items():
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width, anchor=tk.CENTER if col != "status" else tk.W)

    def refresh(self) -> None:
        cfg = self.bridge.config
        sim = self.bridge.sim
        snap = self.bridge.get_snapshot()
        lines = [
            "=== Simulation Summary ===",
            f"Planner:      {cfg.planner_name}",
            f"Controller:   {cfg.controller_name}",
            f"Estimator:    {cfg.estimator_name}",
            f"Control mode: {cfg.control_state_mode}",
            f"Path found:   {snap.path_found}",
            f"Path cells:   {len(sim.raw_path)}",
            f"Path moves:   {max(0, len(sim.raw_path) - 1)}",
            f"Path cost:    {sim.plan_report.path_cost:.3f}" if sim.raw_path else "Path cost:    N/A",
            f"Planning:     {sim.plan_report.planning_time_ms:.3f} ms",
            f"Sim time:     {snap.sim_time:.2f}s",
            f"Frame:        {snap.frame_index + 1} / {snap.frame_count}",
            f"Goal error:   {snap.goal_distance:.3f}",
            f"Grid:         {sim.grid.rows}x{sim.grid.cols}" if sim.grid else "Grid: N/A",
            f"Weighted:     {cfg.obstacle_proximity_weighting}",
            f"Water cells:  {int((sim.grid.grid == 2).sum())}" if sim.grid else "Water cells:  N/A",
            f"Start:        {cfg.start}",
            f"Goal:         {sim.selected_goal if cfg.goals and sim.selected_goal else cfg.goal}",
            f"Collision:    {sim.collision_stopped}",
            f"Time limit:   {sim.time_limit_reached}",
            f"Run limit:    {sim._run_time_limit:.1f}s",
        ]
        report = sim.plan_report
        lines.extend([
            f"Expanded:     {report.expanded_count}",
            f"Generated:    {report.generated_count}",
            f"Max frontier: {report.max_frontier_size}",
        ])
        if math.isfinite(report.minimum_clearance):
            lines.extend([
                f"Min clearance: {report.minimum_clearance:.1f} cells",
                f"Avg clearance: {report.average_clearance:.1f} cells",
            ])
        if sim.history.current():
            f = sim.history.current()
            lines.append(f"Path index:   {f.path_index}")
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, "\n".join(lines))

        self._refresh_log_table()

    def _refresh_log_table(self) -> None:
        sim = self.bridge.sim
        cursor = sim.history.cursor
        frames = sim.history.frames

        self.tree.delete(*self.tree.get_children())
        if cursor < 0 or not frames:
            true = sim.robot.get_state()
            cell = sim.grid.from_continuous(true.x, true.y) if sim.grid else None
            cell_text = f"({cell[0]}, {cell[1]})" if cell else "—"
            self.tree.insert(
                "",
                tk.END,
                values=(
                    "—",
                    f"{sim.time:.2f}",
                    f"{true.x:.2f}",
                    f"{true.y:.2f}",
                    cell_text,
                    f"{true.theta:.2f}",
                    self._live_status(),
                    sim.path_index,
                    f"{_goal_distance(sim):.3f}",
                ),
            )
            return

        start = max(0, cursor + 1 - self._LOG_LIMIT)
        visible = frames[start : cursor + 1]
        for i, frame in enumerate(visible):
            is_current = i == len(visible) - 1
            self.tree.insert("", tk.END, values=self._row_values(frame, is_current))

        current_id = self.tree.get_children()[-1] if self.tree.get_children() else None
        if current_id is not None:
            self.tree.selection_set(current_id)
            self.tree.see(current_id)

    def _row_values(self, frame: SimulationFrame, is_current: bool) -> tuple:
        sim = self.bridge.sim
        true = frame.robot_true
        if sim.grid:
            row, col = sim.grid.from_continuous(true.x, true.y)
            cell_text = f"({row}, {col})"
        else:
            cell_text = "—"
        return (
            frame.index + 1,
            f"{frame.time:.2f}",
            f"{true.x:.2f}",
            f"{true.y:.2f}",
            cell_text,
            f"{true.theta:.2f}",
            self._frame_status(frame, is_current),
            frame.path_index,
            f"{frame.goal_distance:.3f}",
        )

    def _live_status(self) -> str:
        sim = self.bridge.sim
        cfg = self.bridge.config
        snap = self.bridge.get_snapshot()
        if not sim.raw_path:
            return "Idle"
        if sim.recovering:
            return "Recovering"
        if sim.collision_stopped:
            return "Collision"
        if sim.time_limit_reached:
            return "Time limit"
        if snap.goal_distance < cfg.waypoint_tolerance * 2:
            return "At goal"
        return "Playing" if snap.playing else "Paused"

    def _frame_status(self, frame: SimulationFrame, is_current: bool) -> str:
        if is_current:
            return self._live_status()
        cfg = self.bridge.config
        if frame.goal_distance < cfg.waypoint_tolerance * 2:
            return "At goal"
        if abs(frame.control.v) > 0.05 or abs(frame.control.omega) > 0.05:
            return "Moving"
        return "Stopped"


def _goal_distance(sim) -> float:
    f = sim.history.current()
    if f is not None:
        return f.goal_distance
    goal_cell = sim.selected_goal or sim.config.goal
    gx, gy = grid_path_to_waypoints([goal_cell])[0]
    true = sim.robot.get_state()
    return math.hypot(true.x - gx, true.y - gy)
