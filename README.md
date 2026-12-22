# Path Finder — Pathfinding & Robot Simulation

Modular Python simulation for **grid-based pathfinding** and **differential-drive path following**, with a tabbed interactive GUI.

## Documentation

- **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** — architecture, algorithms, GUI, Kalman tuning
- **[notebooks/00_setup_and_grids.ipynb](notebooks/00_setup_and_grids.ipynb)** — hands-on learning path (BFS, Dijkstra, A*, control, etc.)

## Quick start

```bash
cd pathfinding_algo
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python -m pathfinding_sim.main
```

`requirements.txt` covers the app, the tests, and the notebooks. To install only what the app needs, run `pip install .` instead.

The GUI needs **tkinter**. It ships with the standard Python installers for Windows and macOS; on Debian/Ubuntu run `sudo apt install python3-tk`.

Headless run:

```bash
python -m pathfinding_sim.main --headless
python -m pathfinding_sim.main --headless --config config/example_simulation.yaml
```

### Jupyter notebooks (learning)

```bash
python -m ipykernel install --user --name pathfinder --display-name "Path Finder"
jupyter notebook notebooks/00_setup_and_grids.ipynb
```

### Tests

```bash
python -m pytest
```

Python 3.10 or newer is required. `pip install .` also installs a `pathfinding-sim` command that takes the same options.

## Grid values

- `0` — normal ground
- `1` — blocked wall
- `2` — traversable water (high cost when weighted terrain is enabled)

When loading a grid from an image, **light pixels become walls** and dark pixels become ground.

## Grid presets

| Preset | Description |
|--------|-------------|
| `demo_10x10` | Demo map with a central obstacle block (20×20 by default) |
| `random_large` | Grid with scattered random obstacles (20×20 by default) |
| `maze` | Perfect maze (20×20 by default) |
| `san_francisco` | San Francisco road network (512×512); focused pathfinding visualization only |

**Start and goal** are automatically moved off walls when you build or switch maps (including maze). Enable **Auto start/goal** in the sidebar to move them to the corners now and on every grid build.

## Easy large grids

```python
from pathfinding_sim.maps import GridBuilder

grid = (
    GridBuilder.empty(500, 800)
    .border_walls()
    .random_obstacles(density=0.2, seed=42)
    .build()
)
```

Or in YAML (no huge matrix embedded):

```yaml
grid_preset: random_large
grid_rows: 500
grid_cols: 800
```

## Registries

| Type | Names |
|------|-------|
| Planners | `bfs`, `dijkstra`, `astar`, `greedy` |
| Controllers | `pid`, `pure_pursuit` |
| Estimators | `none`, `kalman` |
| Grid presets | `demo_10x10`, `random_large`, `maze`, `san_francisco` |

## GUI

- **Main tab:** interactive grid — mouse modes (draw wall, draw water, erase, start, goal, targets), random obstacles / maze, clear terrain
- **San Francisco preset:** routes follow the extracted road network; terrain is locked and robot playback, overlays, graphs, and simulation-only controls are hidden
- **Graphs tab:** PID, velocities, XY, estimation error, goal distance  
- **Summary tab:** run statistics  
- **Sidebar:** Map / Planning / Display controls, plus a collapsed Advanced group for robot, controller, and sensor settings  
- **Weighted terrain costs:** optional wall-proximity penalties and high-cost water, shown as a heatmap
- **Search trace:** expansion-order overlay with adjustable progress
- **Live obstacle edits:** pause safely, replan from the robot's current cell, then resume when a route exists
- **Speed controls:** Robot max **v** and **ω** (physical limits), collision-safe **Path lookahead** for acceleration on straight sections, and **Playback multiplier** for display speed only  
- **Playback:** Play / Pause, Step forward / back, timeline scrubber  

### Main tab toolbar

| Button | Action |
|--------|--------|
| **Random obstacles** / **Random maze** | Label depends on the selected preset: rebuilds the preset base then scatters a fresh set of random walls (the previous random scatter is cleared first), or — when the `maze` preset is active — generates a new perfect maze at the current grid size |
| **Animate search** | Play expanded cells as a wavefront, then reconstruct the final path from goal to start |
| **Clear terrain** | Remove all walls and water |
| **Clear targets** | Remove all targets and replan |
| **Reset robot** | Replan from the start marker and return the robot to it |
| **Build Grid** (sidebar) | Rebuild from preset + dimensions |
| **Help** (sidebar) | Open a reference window describing every control variable and grid marker |

A **Legend** strip above the grid shows what each marker and color means (start, goal, targets, robot + heading, planned path, trail, measurements, estimate). Hovering any sidebar control label also shows a tooltip with its purpose.

## Architecture

- **Planners** — where to go  
- **Controllers** — how to move along the path  
- **Estimators** — where the robot is believed to be (Kalman optional)  
- **Collision** — the robot cannot enter obstacle cells  

Add a planner: subclass `BasePlanner`, register in `pathfinding_sim/planners/__init__.py`.

## Project layout

```
pathfinding_sim/   maps, planners, controllers, estimators, simulation, visualization
notebooks/         Jupyter learning notebooks + shared viz/trace helpers
config/            example_simulation.yaml
docs/              HOW_IT_WORKS.md
```

## License

[MIT](LICENSE)

### Map data

The San Francisco map (`pathfinding_sim/maps/san_francisco.png`) was drawn for this project from the U.S. Census Bureau's 2024 TIGER/Line® Shapefiles (roads and area water, county 06075). US government works are not subject to copyright. Areas outside the city limits have no road data, and the map is not suitable for navigation.

TIGER/Line® is a registered trademark of the U.S. Census Bureau. This project is not affiliated with or endorsed by the Census Bureau.
