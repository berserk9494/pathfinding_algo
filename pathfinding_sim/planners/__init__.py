from pathfinding_sim.planners.astar_planner import AStarPlanner
from pathfinding_sim.planners.base_planner import BasePlanner
from pathfinding_sim.planners.bfs_planner import BFSPlanner
from pathfinding_sim.planners.dijkstra_planner import DijkstraPlanner
from pathfinding_sim.planners.greedy_best_first_planner import GreedyBestFirstPlanner

PLANNER_REGISTRY: dict[str, type[BasePlanner]] = {
    "bfs": BFSPlanner,
    "dijkstra": DijkstraPlanner,
    "astar": AStarPlanner,
    "greedy": GreedyBestFirstPlanner,
}


def create_planner(name: str, **kwargs) -> BasePlanner:
    if name not in PLANNER_REGISTRY:
        available = ", ".join(sorted(PLANNER_REGISTRY))
        raise ValueError(f"Unknown planner '{name}'. Available: {available}")
    return PLANNER_REGISTRY[name](**kwargs)

__all__ = [
    "BasePlanner",
    "BFSPlanner",
    "DijkstraPlanner",
    "AStarPlanner",
    "GreedyBestFirstPlanner",
    "PLANNER_REGISTRY",
    "create_planner",
]
