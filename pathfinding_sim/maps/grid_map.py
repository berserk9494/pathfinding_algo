"""2D occupancy grid for pathfinding."""

from __future__ import annotations

import math

import numpy as np

Cell = tuple[int, int]
FREE = 0
WALL = 1
WATER = 2

_ORTHOGONAL = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DIAGONAL = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


class GridMap:
    """Terrain grid where 0=ground, 1=wall, and 2=traversable water."""

    def __init__(
        self,
        grid: np.ndarray,
        allow_diagonal: bool = False,
        orthogonal_cost: float = 1.0,
        diagonal_cost: float = 1.4142135623730951,
        traversal_costs: np.ndarray | None = None,
        copy: bool = True,
    ) -> None:
        arr = np.asarray(grid, dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"Grid must be 2D, got shape {arr.shape}")
        values = set(np.unique(arr).tolist())
        if not values.issubset({FREE, WALL, WATER}):
            raise ValueError(f"Grid values must be 0 (ground), 1 (wall), or 2 (water), got {values}")
        self.grid = arr.copy() if copy else arr
        self.rows, self.cols = int(arr.shape[0]), int(arr.shape[1])
        self.allow_diagonal = allow_diagonal
        self.orthogonal_cost = orthogonal_cost
        self.diagonal_cost = diagonal_cost
        self._obstacle_distances: np.ndarray | None = None
        if traversal_costs is None:
            self.traversal_costs = np.ones(arr.shape, dtype=float)
        else:
            costs = np.asarray(traversal_costs, dtype=float)
            if costs.shape != arr.shape:
                raise ValueError("Traversal costs must match the occupancy grid shape")
            if np.any(costs < 1.0) or not np.all(np.isfinite(costs)):
                raise ValueError("Traversal costs must be finite and >= 1.0")
            self.traversal_costs = costs.copy() if copy else costs

    @staticmethod
    def obstacle_distance_map(grid: np.ndarray) -> np.ndarray:
        """Chebyshev distance to the nearest obstacle, or infinity if none."""
        arr = np.asarray(grid, dtype=np.uint8)
        if not np.any(arr == WALL):
            return np.full(arr.shape, np.inf, dtype=float)
        from collections import deque

        rows, cols = arr.shape
        distance = np.full(arr.shape, -1, dtype=np.int32)
        queue: deque[Cell] = deque()
        for r, c in np.argwhere(arr == WALL):
            cell = (int(r), int(c))
            distance[cell] = 0
            queue.append(cell)
        directions = _ORTHOGONAL + _DIAGONAL
        while queue:
            r, c = queue.popleft()
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and distance[nr, nc] < 0:
                    distance[nr, nc] = distance[r, c] + 1
                    queue.append((nr, nc))
        return distance.astype(float)

    @staticmethod
    def obstacle_proximity_costs(
        grid: np.ndarray,
        radius: int = 2,
        max_penalty: float = 4.0,
        water_cost: float = 8.0,
    ) -> np.ndarray:
        """Return wall-safety costs plus a high traversal cost for water."""
        arr = np.asarray(grid, dtype=np.uint8)
        costs = np.ones(arr.shape, dtype=float)
        radius = max(0, int(radius))
        max_penalty = max(0.0, float(max_penalty))
        costs[arr == WATER] = max(1.0, float(water_cost))
        if radius == 0 or max_penalty == 0.0:
            return costs
        distance = GridMap.obstacle_distance_map(arr)
        mask = (arr != WALL) & (distance >= 1) & (distance <= radius)
        costs[mask] += max_penalty * (radius - distance[mask] + 1) / radius
        return costs

    def obstacle_distances(self) -> np.ndarray:
        if self._obstacle_distances is None:
            self._obstacle_distances = self.obstacle_distance_map(self.grid)
        return self._obstacle_distances

    def refresh_traversal_costs(
        self,
        enabled: bool,
        radius: int = 2,
        max_penalty: float = 4.0,
        water_cost: float = 8.0,
        occupancy_changed: bool = False,
    ) -> None:
        """Refresh derived costs, reusing obstacle distances when possible."""
        if occupancy_changed:
            self._obstacle_distances = None
        self.traversal_costs.fill(1.0)
        radius = max(0, int(radius))
        max_penalty = max(0.0, float(max_penalty))
        if not enabled:
            return
        self.traversal_costs[self.grid == WATER] = max(1.0, float(water_cost))
        if radius == 0 or max_penalty == 0.0:
            return
        distance = self.obstacle_distances()
        mask = (self.grid != WALL) & (distance >= 1) & (distance <= radius)
        self.traversal_costs[mask] += max_penalty * (radius - distance[mask] + 1) / radius

    def is_inside(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_walkable(self, cell: Cell) -> bool:
        if not self.is_inside(cell):
            return False
        return int(self.grid[cell]) != WALL

    def nearest_walkable(self, cell: Cell, max_radius: int | None = None) -> Cell | None:
        """Return the nearest walkable cell, optionally within a radius limit."""
        if self.is_walkable(cell):
            return cell
        row, col = cell
        limit = max(self.rows, self.cols) if max_radius is None else max(0, int(max_radius))
        best: Cell | None = None
        best_distance = float("inf")
        for radius in range(1, limit + 1):
            row_start, row_stop = max(0, row - radius), min(self.rows - 1, row + radius)
            col_start, col_stop = max(0, col - radius), min(self.cols - 1, col + radius)
            candidates: list[Cell] = []
            for candidate_col in range(col_start, col_stop + 1):
                candidates.append((row_start, candidate_col))
                if row_stop != row_start:
                    candidates.append((row_stop, candidate_col))
            for candidate_row in range(row_start + 1, row_stop):
                candidates.append((candidate_row, col_start))
                if col_stop != col_start:
                    candidates.append((candidate_row, col_stop))
            for candidate in candidates:
                if not self.is_walkable(candidate):
                    continue
                distance = (candidate[0] - row) ** 2 + (candidate[1] - col) ** 2
                if distance < best_distance:
                    best, best_distance = candidate, distance
            if best is not None:
                return best
        return None

    def get_neighbors(self, cell: Cell, allow_diagonal: bool | None = None) -> list[tuple[Cell, float]]:
        diag = self.allow_diagonal if allow_diagonal is None else allow_diagonal
        r, c = cell
        neighbors: list[tuple[Cell, float]] = []
        for dr, dc in _ORTHOGONAL:
            nr, nc = r + dr, c + dc
            ncell = (nr, nc)
            if self.is_walkable(ncell):
                neighbors.append((ncell, self.orthogonal_cost * self.traversal_costs[ncell]))
        if diag:
            for dr, dc in _DIAGONAL:
                nr, nc = r + dr, c + dc
                ncell = (nr, nc)
                if not self.is_walkable(ncell):
                    continue
                # Prevent corner-cutting through obstacles
                if not self.is_walkable((r + dr, c)) or not self.is_walkable((r, c + dc)):
                    continue
                neighbors.append((ncell, self.diagonal_cost * self.traversal_costs[ncell]))
        return neighbors

    def from_continuous(self, x: float, y: float) -> Cell:
        """Map continuous (x=col, y=row) at cell center to (row, col)."""
        col = math.floor(x + 1e-9)
        row = math.floor(y + 1e-9)
        return (row, col)

    def is_position_walkable(self, x: float, y: float) -> bool:
        return self.is_walkable(self.from_continuous(x, y))

    def is_near_obstacle(self, x: float, y: float, cell_radius: int = 2) -> bool:
        """True if any obstacle lies within Manhattan radius of the robot cell."""
        r0, c0 = self.from_continuous(x, y)
        for dr in range(-cell_radius, cell_radius + 1):
            for dc in range(-cell_radius, cell_radius + 1):
                if abs(dr) + abs(dc) > cell_radius:
                    continue
                cell = (r0 + dr, c0 + dc)
                if self.is_inside(cell) and not self.is_walkable(cell):
                    return True
        return False

    def cells_along_segment(self, x0: float, y0: float, x1: float, y1: float) -> list[Cell]:
        """Every grid cell the segment passes through, in order.

        The segment is split wherever it crosses a grid line, so no cell can be
        missed. Passing exactly through a cell corner does not count as entering
        the two side cells.
        """
        cells = [self.from_continuous(x0, y0)]
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist > 0.0:
            crossings = [0.0, 1.0]
            for a, b in ((x0, x1), (y0, y1)):
                delta = b - a
                if delta:
                    for line in range(math.floor(min(a, b)) + 1, math.ceil(max(a, b))):
                        crossings.append((line - a) / delta)
            crossings.sort()
            # Rounding can split a corner crossing into two; skip that sliver.
            sliver = 1e-9 / dist
            for t0, t1 in zip(crossings, crossings[1:]):
                if t1 - t0 <= sliver:
                    continue
                t = 0.5 * (t0 + t1)
                cell = self.from_continuous(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                if cell != cells[-1]:
                    cells.append(cell)
            end = self.from_continuous(x1, y1)
            if end != cells[-1]:
                cells.append(end)
        return cells

    def segment_is_walkable(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        for cell in self.cells_along_segment(x0, y0, x1, y1):
            if not self.is_walkable(cell):
                return False
        return True

    def corner_start_goal(self) -> tuple[Cell, Cell]:
        """Walkable cell near top-left and bottom-right."""
        candidates_start = [(1, 1), (0, 0), (1, 0), (0, 1)]
        candidates_goal = [
            (self.rows - 2, self.cols - 2),
            (self.rows - 1, self.cols - 1),
            (self.rows - 2, self.cols - 1),
            (self.rows - 1, self.cols - 2),
        ]
        start = next((c for c in candidates_start if self.is_walkable(c)), None)
        goal = next((c for c in candidates_goal if self.is_walkable(c)), None)
        if start is None or goal is None:
            walkable = np.argwhere(self.grid != WALL)
            if len(walkable) == 0:
                raise ValueError("No walkable cells in grid")
            if start is None:
                start = (int(walkable[0][0]), int(walkable[0][1]))
            if goal is None:
                goal = (int(walkable[-1][0]), int(walkable[-1][1]))
        return start, goal

    def fix_start_goal(self, start: Cell, goal: Cell) -> tuple[Cell, Cell]:
        """Keep start/goal when walkable; otherwise pick valid cells on free space."""
        corner_s, corner_g = self.corner_start_goal()
        s = start if self.is_walkable(start) else corner_s
        g = goal if self.is_walkable(goal) else corner_g
        if s == g:
            g = self._farthest_walkable(s) or corner_g
        return s, g

    def _farthest_walkable(self, origin: Cell) -> Cell | None:
        """BFS: walkable cell with maximum path length from origin."""
        from collections import deque

        if not self.is_walkable(origin):
            return None
        dist: dict[Cell, int] = {origin: 0}
        q: deque[Cell] = deque([origin])
        farthest = origin
        max_d = 0
        while q:
            cur = q.popleft()
            d = dist[cur]
            if d > max_d:
                max_d = d
                farthest = cur
            for n, _ in self.get_neighbors(cur, allow_diagonal=False):
                if n not in dist:
                    dist[n] = d + 1
                    q.append(n)
        return farthest if farthest != origin else None
