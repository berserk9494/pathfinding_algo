from pathfinding_sim.estimators.base_estimator import BaseEstimator
from pathfinding_sim.estimators.kalman_filter import KalmanFilter2D
from pathfinding_sim.estimators.no_estimator import NoEstimator

ESTIMATOR_REGISTRY: dict[str, type[BaseEstimator]] = {
    "none": NoEstimator,
    "kalman": KalmanFilter2D,
}


def create_estimator(name: str, **kwargs) -> BaseEstimator:
    if name not in ESTIMATOR_REGISTRY:
        available = ", ".join(sorted(ESTIMATOR_REGISTRY))
        raise ValueError(f"Unknown estimator '{name}'. Available: {available}")
    return ESTIMATOR_REGISTRY[name](**kwargs)

__all__ = [
    "BaseEstimator",
    "NoEstimator",
    "KalmanFilter2D",
    "ESTIMATOR_REGISTRY",
    "create_estimator",
]
