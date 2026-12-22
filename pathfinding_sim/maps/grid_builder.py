"""Fluent API for constructing N×M grids easily."""

from __future__ import annotations

import random

import numpy as np

from pathfinding_sim.maps.grid_map import GridMap


class GridBuilder:
  def __init__(self, grid: np.ndarray) -> None:
      self._grid = np.asarray(grid, dtype=np.uint8).copy()

  @property
  def shape(self) -> tuple[int, int]:
      return int(self._grid.shape[0]), int(self._grid.shape[1])

  @classmethod
  def empty(cls, rows: int, cols: int, fill: int = 0) -> GridBuilder:
      if rows < 1 or cols < 1:
          raise ValueError("rows and cols must be positive")
      return cls(np.full((rows, cols), fill, dtype=np.uint8))

  @classmethod
  def from_numpy(cls, arr: np.ndarray) -> GridBuilder:
      g = np.asarray(arr, dtype=np.uint8)
      if g.ndim != 2:
          raise ValueError("Array must be 2D")
      return cls(g)

  @classmethod
  def from_ascii(cls, text: str) -> GridBuilder:
      lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
      rows = []
      symbols = {".": 0, "0": 0, "#": 1, "1": 1, "~": 2, "2": 2}
      for line in lines:
          rows.append([symbols[ch] for ch in line if ch not in " \t"])
      if not rows:
          raise ValueError("Empty ASCII grid")
      width = len(rows[0])
      for i, row in enumerate(rows):
          if len(row) != width:
              raise ValueError(f"Row {i} width {len(row)} != {width}")
      return cls(np.array(rows, dtype=np.uint8))

  def border_walls(self) -> GridBuilder:
      r, c = self.shape
      self._grid[0, :] = 1
      self._grid[-1, :] = 1
      self._grid[:, 0] = 1
      self._grid[:, -1] = 1
      return self

  def rectangle(self, r0: int, c0: int, r1: int, c1: int, value: int = 1) -> GridBuilder:
      """Fill rows ``r0`` to ``r1 - 1`` and columns ``c0`` to ``c1 - 1``, like a slice."""
      r0, r1 = sorted((max(0, r0), min(self.shape[0], r1)))
      c0, c1 = sorted((max(0, c0), min(self.shape[1], c1)))
      self._grid[r0:r1, c0:c1] = value
      return self

  def line(self, r0: int, c0: int, r1: int, c1: int, value: int = 1) -> GridBuilder:
      dr = abs(r1 - r0)
      dc = abs(c1 - c0)
      sr = 1 if r0 < r1 else -1
      sc = 1 if c0 < c1 else -1
      err = dr - dc
      r, c = r0, c0
      while True:
          if 0 <= r < self.shape[0] and 0 <= c < self.shape[1]:
              self._grid[r, c] = value
          if r == r1 and c == c1:
              break
          e2 = 2 * err
          if e2 > -dc:
              err -= dc
              r += sr
          if e2 < dr:
              err += dr
              c += sc
      return self

  def random_obstacles(self, density: float, seed: int | None = None) -> GridBuilder:
      rng = random.Random(seed)
      for r in range(self.shape[0]):
          for c in range(self.shape[1]):
              if self._grid[r, c] == 0 and rng.random() < density:
                  self._grid[r, c] = 1
      return self

  def maze(self, seed: int | None = None) -> GridBuilder:
      """Iterative backtracker maze on an odd-cell interior."""
      rows, cols = self.shape
      grid = np.ones((rows, cols), dtype=np.uint8)
      rng = random.Random(seed)

      def shuffled_directions() -> list[tuple[int, int]]:
          dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]
          rng.shuffle(dirs)
          return dirs

      if rows >= 3 and cols >= 3:
          grid[1, 1] = 0
          # Each frame stores the same state a recursive call would keep:
          # cell, shuffled direction order, and the next direction to try.
          stack: list[tuple[int, int, list[tuple[int, int]], int]] = [
              (1, 1, shuffled_directions(), 0),
          ]
          while stack:
              r, c, dirs, index = stack[-1]
              if index >= len(dirs):
                  stack.pop()
                  continue
              dr, dc = dirs[index]
              stack[-1] = (r, c, dirs, index + 1)
              nr, nc = r + dr, c + dc
              if 1 <= nr < rows - 1 and 1 <= nc < cols - 1 and grid[nr, nc] == 1:
                  grid[r + dr // 2, c + dc // 2] = 0
                  grid[nr, nc] = 0
                  stack.append((nr, nc, shuffled_directions(), 0))
      self._grid = grid
      return self

  def copy(self) -> GridBuilder:
      return GridBuilder(self._grid.copy())

  def build(self, allow_diagonal: bool = False) -> GridMap:
      return GridMap(self._grid.copy(), allow_diagonal=allow_diagonal)

  def numpy(self) -> np.ndarray:
      return self._grid.copy()
