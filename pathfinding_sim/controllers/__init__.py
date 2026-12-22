from pathfinding_sim.controllers.base_controller import BaseController
from pathfinding_sim.controllers.pid_controller import PIDController
from pathfinding_sim.controllers.pure_pursuit_controller import PurePursuitController

CONTROLLER_REGISTRY: dict[str, type[BaseController]] = {
    "pid": PIDController,
    "pure_pursuit": PurePursuitController,
}


def create_controller(name: str, **kwargs) -> BaseController:
    if name not in CONTROLLER_REGISTRY:
        available = ", ".join(sorted(CONTROLLER_REGISTRY))
        raise ValueError(f"Unknown controller '{name}'. Available: {available}")
    return CONTROLLER_REGISTRY[name](**kwargs)

__all__ = [
    "BaseController",
    "PIDController",
    "PurePursuitController",
    "CONTROLLER_REGISTRY",
    "create_controller",
]
