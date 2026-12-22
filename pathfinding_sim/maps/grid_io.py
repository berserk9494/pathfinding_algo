"""Load and save grid maps from files."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_npy(path: str | Path) -> np.ndarray:
    arr = np.load(path)
    return _validate_terrain(arr)


def save_npy(grid: np.ndarray, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(grid, dtype=np.uint8))


def load_txt(path: str | Path) -> np.ndarray:
    """Load ``0``/``1``/``2`` digits or comma-separated values; ``#`` lines are comments."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values = line.split(",") if "," in line else "".join(line.split())
        row = [value.strip() for value in values if value.strip()]
        invalid = [value for value in row if value not in ("0", "1", "2")]
        if invalid:
            raise ValueError(f"{path}, line {number}: expected 0, 1, or 2, got {invalid[0]!r}")
        rows.append([int(value) for value in row])
    return _rows_to_grid(rows, path)


def save_txt(grid: np.ndarray, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = ["".join(str(int(v)) for v in row) for row in grid]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def load_csv(path: str | Path) -> np.ndarray:
    import csv

    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            rows.append([int(float(x)) for x in row])
    return _rows_to_grid(rows, path)


def save_csv(grid: np.ndarray, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(grid, dtype=np.uint8), fmt="%d", delimiter=",")


def load_image(path: str | Path, threshold: int = 128) -> np.ndarray:
    from PIL import Image

    img = Image.open(path).convert("L")
    arr = np.array(img)
    binary = (arr >= threshold).astype(np.uint8)
    return _validate_terrain(binary)


def load_grid_file(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Grid file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".npy":
        return load_npy(p)
    if ext in (".txt", ".asc"):
        return load_txt(p)
    if ext == ".csv":
        return load_csv(p)
    if ext in (".png", ".bmp", ".jpg", ".jpeg", ".gif"):
        return load_image(p)
    raise ValueError(f"Unsupported grid file format: {ext}")


def save_grid_file(grid: np.ndarray, path: str | Path) -> None:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        save_npy(grid, p)
    elif ext in (".txt", ".asc"):
        save_txt(grid, p)
    elif ext == ".csv":
        save_csv(grid, p)
    else:
        raise ValueError(f"Unsupported grid file format for saving: {ext or p.name!r}")


def _rows_to_grid(rows: list[list[int]], path: str | Path) -> np.ndarray:
    if not rows:
        raise ValueError(f"No grid rows found in {path}")
    if len({len(row) for row in rows}) != 1:
        raise ValueError(f"Grid rows in {path} do not all have the same length")
    return _validate_terrain(np.array(rows))


def _validate_terrain(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grid, got {arr.ndim}D")
    unique = set(np.unique(arr).tolist())
    if not unique.issubset({0, 1, 2}):
        raise ValueError(f"Grid values must be 0, 1, or 2, got {unique}")
    return arr.astype(np.uint8)
