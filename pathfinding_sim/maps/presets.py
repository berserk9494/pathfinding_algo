"""Named grid presets for GUI and YAML config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pathfinding_sim.maps.grid_builder import GridBuilder
from pathfinding_sim.maps.grid_map import GridMap
from pathfinding_sim.maps.san_francisco import (
    SAN_FRANCISCO_DEFAULT_GOAL,
    SAN_FRANCISCO_DEFAULT_START,
    SAN_FRANCISCO_GRID_SIZE,
    SAN_FRANCISCO_MAP_PATH,
    build_san_francisco_grid,
)


@dataclass(frozen=True)
class GridPresetMetadata:
    """Presentation and interaction behavior for a named grid preset."""

    display_name: str
    default_size: tuple[int, int] | None = None
    fixed_size: tuple[int, int] | None = None
    background_resource: Path | None = None
    pathfinding_only: bool = False
    terrain_locked: bool = False
    default_start: tuple[int, int] | None = None
    default_goal: tuple[int, int] | None = None


def _demo_10x10(rows: int = 20, cols: int = 20, **_: Any) -> GridMap:
    rows, cols = max(5, int(rows)), max(5, int(cols))
    g = (
        GridBuilder.empty(rows, cols)
        .border_walls()
        .rectangle(
            max(2, rows // 2 - 1),
            max(2, cols // 3),
            min(rows - 3, rows // 2 + 1),
            min(cols - 3, (2 * cols) // 3),
            value=1,
        )
        .build()
    )
    return g


def _random_large(rows: int = 20, cols: int = 20, density: float = 0.25, seed: int = 42, **_: Any) -> GridMap:
    return (
        GridBuilder.empty(rows, cols)
        .border_walls()
        .random_obstacles(density=density, seed=seed)
        .build()
    )


def _maze(rows: int = 20, cols: int = 20, seed: int = 0, **_: Any) -> GridMap:
    return GridBuilder.empty(rows, cols).border_walls().maze(seed=seed).build()


def _san_francisco(**_: Any) -> GridMap:
    return GridMap(build_san_francisco_grid())


GridPresetFunc = Callable[..., GridMap]

GRID_PRESET_REGISTRY: dict[str, GridPresetFunc] = {
    "demo_10x10": _demo_10x10,
    "random_large": _random_large,
    "maze": _maze,
    "san_francisco": _san_francisco,
}

GRID_PRESET_METADATA: dict[str, GridPresetMetadata] = {
    "demo_10x10": GridPresetMetadata("Demo", default_size=(20, 20)),
    "random_large": GridPresetMetadata("Random", default_size=(20, 20)),
    "maze": GridPresetMetadata("Maze", default_size=(20, 20)),
    "san_francisco": GridPresetMetadata(
        "San Francisco — Pathfinding",
        default_size=SAN_FRANCISCO_GRID_SIZE,
        fixed_size=SAN_FRANCISCO_GRID_SIZE,
        background_resource=SAN_FRANCISCO_MAP_PATH,
        pathfinding_only=True,
        terrain_locked=True,
        default_start=SAN_FRANCISCO_DEFAULT_START,
        default_goal=SAN_FRANCISCO_DEFAULT_GOAL,
    ),
}


def get_grid_preset_metadata(name: str) -> GridPresetMetadata:
    """Return metadata for a preset, with safe defaults for custom presets."""
    return GRID_PRESET_METADATA.get(name, GridPresetMetadata(name))


def build_grid_from_preset(
    name: str,
    rows: int = 20,
    cols: int = 20,
    **kwargs: Any,
) -> GridMap:
    if name not in GRID_PRESET_REGISTRY:
        available = ", ".join(sorted(GRID_PRESET_REGISTRY))
        raise ValueError(f"Unknown grid preset '{name}'. Available: {available}")
    return GRID_PRESET_REGISTRY[name](rows=rows, cols=cols, **kwargs)


def default_demo_grid() -> np.ndarray:
    return _demo_10x10(rows=20, cols=20).grid
