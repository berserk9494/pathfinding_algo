"""Playback history for step back and timeline scrubbing."""

from __future__ import annotations

from dataclasses import dataclass, field

from pathfinding_sim.maps.grid_map import Cell
from pathfinding_sim.robot.robot_state import ControlCommand, RobotState
from pathfinding_sim.simulation.stuck_recovery import RecoveryState


@dataclass
class PlanReport:
    path_found: bool = False
    planning_time_ms: float = 0.0
    path_cost: float = float("inf")
    expanded_count: int = 0
    generated_count: int = 0
    max_frontier_size: int = 0
    minimum_clearance: float = float("inf")
    average_clearance: float = float("inf")


@dataclass(frozen=True)
class Plan:
    """One planning result; ``path_index`` values only have meaning within a plan."""

    path: list[Cell] = field(default_factory=list)
    goal: Cell | None = None
    report: PlanReport = field(default_factory=PlanReport)
    # (path index, cell) of every target this plan visits, in order.
    targets: tuple[tuple[int, Cell], ...] = ()
    # Targets already visited under earlier plans of the same run.
    visited: tuple[Cell, ...] = ()
    from_robot: bool = False


@dataclass
class SimulationFrame:
    index: int
    time: float
    robot_true: RobotState
    measurement_x: float
    measurement_y: float
    estimate_x: float
    estimate_y: float
    control: ControlCommand
    path_index: int
    heading_error: float
    goal_distance: float
    collision_stopped: bool = False
    recovering: bool = False
    time_limit_reached: bool = False
    plan: Plan | None = None
    recovery: RecoveryState = field(default_factory=RecoveryState)


class HistoryBuffer:
    def __init__(self, max_frames: int = 10000) -> None:
        self.max_frames = max_frames
        self.frames: list[SimulationFrame] = []
        self.cursor: int = -1

    def clear(self) -> None:
        self.frames.clear()
        self.cursor = -1

    def __len__(self) -> int:
        return len(self.frames)

    def record(self, frame: SimulationFrame) -> None:
        # Truncate future branch if we stepped back
        if self.cursor < len(self.frames) - 1:
            self.frames = self.frames[: self.cursor + 1]
        self.frames.append(frame)
        if len(self.frames) > self.max_frames:
            self.frames.pop(0)
        self.cursor = len(self.frames) - 1

    def step_back(self) -> SimulationFrame | None:
        if self.cursor <= 0:
            self.cursor = 0
            return self.frames[0] if self.frames else None
        self.cursor -= 1
        return self.frames[self.cursor]

    def step_forward_replay(self) -> SimulationFrame | None:
        if self.cursor >= len(self.frames) - 1:
            return None
        self.cursor += 1
        return self.frames[self.cursor]

    def seek(self, index: int) -> SimulationFrame | None:
        if not self.frames:
            return None
        index = max(0, min(index, len(self.frames) - 1))
        self.cursor = index
        return self.frames[self.cursor]

    def current(self) -> SimulationFrame | None:
        if not self.frames or self.cursor < 0:
            return None
        return self.frames[self.cursor]

    def at_end(self) -> bool:
        return not self.frames or self.cursor >= len(self.frames) - 1
