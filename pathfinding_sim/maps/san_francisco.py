"""San Francisco road network, extracted from the bundled map image.

The image was drawn for this project from public US Census Bureau road and water
data (2024 TIGER/Line Shapefiles, county 06075).
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


SAN_FRANCISCO_GRID_SIZE = (512, 512)
SAN_FRANCISCO_DEFAULT_START = (50, 113)  # Golden Gate Bridge
SAN_FRANCISCO_DEFAULT_GOAL = (464, 479)  # Hunters Point
SAN_FRANCISCO_MAP_PATH = Path(__file__).resolve().with_name("san_francisco.png")

_DARK_PIXEL_THRESHOLD = 50
_ROAD_DENSITY_THRESHOLD = 0.22


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 4-connected component in a boolean mask."""
    rows, cols = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    best: list[tuple[int, int]] = []

    for row, col in zip(*np.where(mask)):
        row, col = int(row), int(col)
        if seen[row, col]:
            continue
        component: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([(row, col)])
        seen[row, col] = True
        while queue:
            current_row, current_col = queue.popleft()
            component.append((current_row, current_col))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                next_row, next_col = current_row + dr, current_col + dc
                if not (0 <= next_row < rows and 0 <= next_col < cols):
                    continue
                if mask[next_row, next_col] and not seen[next_row, next_col]:
                    seen[next_row, next_col] = True
                    queue.append((next_row, next_col))

        if len(component) > len(best):
            best = component

    result = np.zeros(mask.shape, dtype=bool)
    if best:
        component_rows, component_cols = zip(*best)
        result[component_rows, component_cols] = True
    return result


@lru_cache(maxsize=1)
def _cached_road_grid() -> np.ndarray:
    """Build a stable occupancy grid aligned with the 1536px map."""
    if not SAN_FRANCISCO_MAP_PATH.is_file():
        raise FileNotFoundError(f"San Francisco map asset not found: {SAN_FRANCISCO_MAP_PATH}")

    grid_rows, grid_cols = SAN_FRANCISCO_GRID_SIZE
    with Image.open(SAN_FRANCISCO_MAP_PATH) as source:
        rgb = source.convert("RGB")
        dark_pixels = np.max(np.asarray(rgb), axis=2) < _DARK_PIXEL_THRESHOLD
        density_image = Image.fromarray((dark_pixels * 255).astype(np.uint8))
        density_image = density_image.resize((grid_cols, grid_rows), Image.Resampling.BOX)
        dark_density = np.asarray(density_image, dtype=np.float32) / 255.0

    candidates = dark_density >= _ROAD_DENSITY_THRESHOLD
    road_network = _largest_component(candidates)

    grid = np.ones(SAN_FRANCISCO_GRID_SIZE, dtype=np.uint8)
    grid[road_network] = 0
    grid.setflags(write=False)
    return grid


def build_san_francisco_grid() -> np.ndarray:
    """Return a writable copy of the map-aligned San Francisco road grid."""
    return _cached_road_grid().copy()
