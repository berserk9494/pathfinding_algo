"""Simulation graphs tab."""

from __future__ import annotations

import math
import tkinter as tk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


class GraphsTab(tk.Frame):
    def __init__(self, parent, bridge: SimulationBridge) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self.figure = Figure(figsize=(11, 9), dpi=90)
        axes = []
        for i in range(9):
            axes.append(self.figure.add_subplot(3, 3, i + 1))
        (
            self.ax_err,
            self.ax_v,
            self.ax_omega,
            self.ax_xy,
            self.ax_est_err,
            self.ax_goal,
            self.ax_wp,
            self.ax_meas_err,
            self.ax_effort,
        ) = axes
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def refresh(self) -> None:
        sim = self.bridge.sim
        cursor = max(0, sim.history.cursor)
        frames = sim.history.frames[: cursor + 1]

        for ax in (
            self.ax_err, self.ax_v, self.ax_omega, self.ax_xy, self.ax_est_err,
            self.ax_goal, self.ax_wp, self.ax_meas_err, self.ax_effort,
        ):
            ax.clear()

        if frames:
            times = [f.time for f in frames]
            t_end = times[-1]

            self.ax_err.plot(times, [f.heading_error for f in frames], "r-")
            self.ax_v.plot(times, [f.control.v for f in frames], "b-")
            self.ax_omega.plot(times, [f.control.omega for f in frames], "g-")
            self.ax_effort.plot(
                times,
                [f.control.v ** 2 + f.control.omega ** 2 for f in frames],
                color="teal",
            )
            for ax in (self.ax_err, self.ax_v, self.ax_omega, self.ax_effort):
                ax.axvline(t_end, color="gray", linestyle="--", alpha=0.4)

            self.ax_xy.plot(
                [f.robot_true.x for f in frames],
                [f.robot_true.y for f in frames],
                "b-", label="true",
            )
            self.ax_xy.plot(
                [f.measurement_x for f in frames],
                [f.measurement_y for f in frames],
                "m.", alpha=0.5, label="meas",
            )
            self.ax_xy.plot(
                [f.estimate_x for f in frames],
                [f.estimate_y for f in frames],
                "g--", label="est",
            )
            if sim.raw_path:
                from pathfinding_sim.visualization.grid_visualizer import cell_center
                px = [cell_center(r, c)[0] for r, c in sim.raw_path]
                py = [cell_center(r, c)[1] for r, c in sim.raw_path]
                self.ax_xy.plot(px, py, "c--", alpha=0.5, label="plan")
            self.ax_xy.legend(fontsize=6)

            est_errs = [
                math.hypot(f.estimate_x - f.robot_true.x, f.estimate_y - f.robot_true.y)
                for f in frames
            ]
            meas_errs = [
                math.hypot(f.measurement_x - f.robot_true.x, f.measurement_y - f.robot_true.y)
                for f in frames
            ]
            self.ax_est_err.plot(times, est_errs, "g-", label="est")
            self.ax_meas_err.plot(times, meas_errs, "m-", label="meas")
            self.ax_est_err.legend(fontsize=6)
            self.ax_meas_err.legend(fontsize=6)
            self.ax_goal.plot(times, [f.goal_distance for f in frames], color="orange")
            self.ax_wp.plot(times, [f.path_index for f in frames], color="brown")

        self.ax_err.set_title("Heading error [rad]")
        self.ax_v.set_title("Velocity v [m/s]")
        self.ax_omega.set_title("Angular velocity [rad/s]")
        self.ax_xy.set_title("XY + planned path")
        self.ax_est_err.set_title("Estimate error [m]")
        self.ax_meas_err.set_title("Measurement error [m]")
        self.ax_goal.set_title("Distance to goal [m]")
        self.ax_wp.set_title("Path index")
        self.ax_effort.set_title("Squared command v² + ω²")
        for ax in (
            self.ax_err, self.ax_v, self.ax_omega, self.ax_xy, self.ax_est_err,
            self.ax_goal, self.ax_wp, self.ax_meas_err, self.ax_effort,
        ):
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
        self.figure.tight_layout()
        self.canvas.draw_idle()
