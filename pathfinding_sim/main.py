"""Entry point for pathfinding simulation."""

from __future__ import annotations

import argparse
import sys

def print_summary(result) -> None:
    print("\n=== Simulation Summary ===")
    print(f"Planner:           {result.planner_name}")
    print(f"Controller:        {result.controller_name}")
    print(f"Estimator:         {result.estimator_name}")
    print(f"Path found:        {result.path_found}")
    print(f"Path cells:        {len(result.raw_path)}")
    print(f"Path moves:        {max(0, len(result.raw_path) - 1)}")
    print(f"Weighted cost:     {result.path_cost:.3f}")
    print(f"Planning time:     {result.planning_time_ms:.3f} ms")
    print(f"Expanded cells:    {result.expanded_count}")
    print(f"Generated cells:   {result.generated_count}")
    print(f"Max frontier:      {result.max_frontier_size}")
    print(f"Min clearance:     {result.minimum_clearance:.1f} cells")
    print(f"Total sim time:    {result.simulation_time:.2f}s")
    print(f"Reached goal:      {result.reached_goal}")
    print(f"Final error:       {result.final_error:.4f}")
    print(f"Collision stop:    {result.collision_stopped}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pathfinding & robot following simulation")
    parser.add_argument("--headless", action="store_true", help="Run without GUI")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    args = parser.parse_args(argv)

    from pathfinding_sim.config import SimulationConfig

    if args.config:
        import yaml

        try:
            config = SimulationConfig.from_yaml(args.config)
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(f"cannot load config: {error}")
    else:
        config = SimulationConfig.default()

    if args.headless:
        from pathfinding_sim.simulation.simulator import Simulator

        result = Simulator(config, record_history=False).run()
        print_summary(result)
        return 0

    from pathfinding_sim.visualization.app_window import AppWindow

    app = AppWindow(config)
    app.run()
    return 0


if __name__ == "__main__":
    # Running `python pathfinding_sim/main.py` puts the package dir on sys.path,
    # not the project root — fix that so `import pathfinding_sim` works.
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    sys.exit(main())
