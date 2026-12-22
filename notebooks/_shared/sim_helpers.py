"""Simulation helpers for control and pipeline notebooks."""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.simulation.history_buffer import SimulationFrame
from pathfinding_sim.simulation.simulator import SimulationResult, Simulator
from pathfinding_sim.utils.path_utils import path_cost


def make_config(**kwargs) -> SimulationConfig:
    """Build a SimulationConfig with demo grid and sensible notebook defaults."""
    base = SimulationConfig.default()
    kwargs.setdefault("max_simulation_time", 30.0)
    kwargs.setdefault("history_record_stride", 1)
    kwargs.setdefault("sensor_noise_std", 0.05)
    return replace(base, **kwargs)


def run_simulation(config: SimulationConfig) -> tuple[Simulator, SimulationResult]:
    sim = Simulator(config, record_history=True)
    result = sim.run()
    return sim, result


def plot_sim_history(
    frames: list[SimulationFrame],
    *,
    figsize: tuple[float, float] = (12, 8),
) -> plt.Figure:
    if not frames:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No history frames", ha="center", va="center")
        return fig
    times = [f.time for f in frames]
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax_he, ax_v, ax_xy, ax_gd = axes.ravel()
    ax_he.plot(times, [f.heading_error for f in frames], color="#e74c3c")
    ax_he.set_title("Heading error (rad)")
    ax_he.set_xlabel("time (s)")
    ax_he.grid(True, alpha=0.3)

    ax_v.plot(times, [f.control.v for f in frames], label="v", color="#2980b9")
    ax_v.plot(times, [f.control.omega for f in frames], label="ω", color="#8e44ad")
    ax_v.set_title("Control commands")
    ax_v.set_xlabel("time (s)")
    ax_v.legend()
    ax_v.grid(True, alpha=0.3)

    ax_xy.plot([f.robot_true.x for f in frames], [f.robot_true.y for f in frames], label="true", color="#27ae60")
    ax_xy.plot(
        [f.measurement_x for f in frames],
        [f.measurement_y for f in frames],
        label="measured",
        color="#e67e22",
        alpha=0.6,
    )
    ax_xy.plot(
        [f.estimate_x for f in frames],
        [f.estimate_y for f in frames],
        label="estimated",
        color="#3498db",
        alpha=0.6,
    )
    ax_xy.set_title("XY trajectories")
    ax_xy.set_aspect("equal")
    ax_xy.legend()
    ax_xy.grid(True, alpha=0.3)

    ax_gd.plot(times, [f.goal_distance for f in frames], color="#16a085")
    ax_gd.set_title("Distance to goal")
    ax_gd.set_xlabel("time (s)")
    ax_gd.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def compare_controllers(
    config: SimulationConfig,
    controllers: list[str],
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for name in controllers:
        cfg = replace(config, controller_name=name)
        sim, res = run_simulation(cfg)
        results[name] = {
            "result": res,
            "sim": sim,
            "path_cost": path_cost(sim.grid, sim.raw_path) if sim.raw_path and sim.grid else None,
            "frames": len(sim.history.frames),
        }
    return results
