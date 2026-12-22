# How Path Finder Works

This document explains the **Path Finder** simulation: what each part does, how data flows through the system, and how every built-in algorithm works.

For setup and running the app, see [README.md](../README.md).

---

## Table of contents

1. [Big picture](#big-picture)
2. [Grid and coordinates](#grid-and-coordinates)
3. [Path planning algorithms](#path-planning-algorithms)
4. [Path post-processing](#path-post-processing)
5. [Robot motion and controllers](#robot-motion-and-controllers)
6. [Sensors and state estimation](#sensors-and-state-estimation)
7. [Collision rules](#collision-rules)
8. [Simulation loop](#simulation-loop)
9. [GUI and configuration](#gui-and-configuration)
10. [How to add a new algorithm](#how-to-add-a-new-algorithm)

---

## Big picture

The project splits responsibilities into **four layers** that must not be mixed:

| Layer | Question it answers | Examples in this project |
|-------|---------------------|---------------------------|
| **Planning** | *Where should the robot go?* | BFS, Dijkstra, A*, Greedy |
| **Control** | *How should it move along that route?* | PID, Pure Pursuit |
| **Estimation** | *Where does the robot think it is?* | None (truth/noise), Kalman filter |
| **Physics / collision** | *What motion is actually allowed?* | Unicycle model, obstacle cells |

```mermaid
flowchart LR
  GridMap --> Planner
  Planner --> PathCells
  PathCells --> Waypoints
  Waypoints --> Controller
  Sensor --> Estimator
  Estimator --> Controller
  Controller --> Robot
  Robot --> Sensor
  GridMap --> Collision
  Robot --> Collision
```

**Typical session:**

1. Build or load a grid (`0` = free, `1` = obstacle, `2` = water).
2. Set **start**, optional **targets**, and **goal**.
3. Pick a **planner** → get a path on the grid.
4. Convert the path cells to **continuous waypoints**.
5. **Reset** the robot at the path start.
6. Each timestep: controller → robot move with **collision check** → sensor → estimator.
7. GUI shows the grid, path, robot heading, and graphs.

---

## Grid and coordinates

### Cell values

| Value | Meaning |
|-------|---------|
| `0` | Normal ground |
| `1` | Obstacle / wall — not allowed |
| `2` | Traversable water — high cost when weighted terrain is enabled |

### Coordinate convention

- A cell is **`(row, col)`** — row = vertical index (down), col = horizontal index (right).
- For drawing and the robot, continuous position uses:
  - **x = column + 0.5** (center of cell in x)
  - **y = row + 0.5** (center of cell in y)
- Movement between cells can be **4-directional** or **8-directional** (diagonal), with diagonal steps costing √2 in Dijkstra/A*.

### Building grids

- **GridBuilder** — fluent API: `empty(N, M).border_walls().random_obstacles(...).maze(...)`.
- **Presets** — `demo_10x10`, `maze`, `random_large`, `san_francisco`.
- **Files** — set `grid_file` in YAML to a `.npy`, `.txt`, `.csv`, or image file (`0` ground, `1` wall, `2` water; images are thresholded: light pixels = wall, dark = ground).
- **Mouse** in the GUI — paint walls, traversable water, or ground; **live replan** updates the path while you draw.
- **Random obstacles / maze** (Main tab) — the toolbar button rebuilds the preset base grid and scatters a fresh set of random walls on top (so repeated clicks replace the old scatter instead of stacking on it); when the `maze` preset is selected it instead regenerates a new perfect maze at the current grid size (the button label updates to match).
- **San Francisco** — derives a connected 512×512 walkable mask from the map's black road pixels. It is a locked pathfinding-only preset: users place start, goal, and targets on roads while robot playback, robot overlays, graph/summary tabs, and simulation-only controls are hidden. Demo, random, and maze presets default to 20×20.

### Start, goal, and maze maps

Maze cells follow a **wall/path pattern**: many even-index cells are walls. A fixed start like `(1, 1)` is usually free, but `(8, 8)` is often a wall.

Whenever a grid is built or rebuilt, **`resolve_grid_map()`** calls **`GridMap.fix_start_goal()`**:

- Keeps your start/goal if they are on free cells.
- Otherwise moves them to walkable cells (near corners, or farthest reachable cell for goal).
- Drops targets that land on obstacles.

Enable sidebar **Auto start/goal** to move them to the top-left / bottom-right corners at once and again on every grid build. You can still place them elsewhere in between.

---

## Path planning algorithms

All planners inherit **`BasePlanner`** and implement:

- `find_path(grid, start, goal)` → list of cells or `None`
- `find_path_through_targets(grid, start, targets, goal)` — visit waypoints in order
- `find_path_to_nearest_goal(grid, start, goals)` — pick the goal with lowest path cost

They only see the **grid**; they never use robot velocity or Kalman state.

### Common search pattern (graph search)

Most classic planners treat the grid as a **graph**:

- **Nodes** = walkable cells.
- **Edges** = moves to neighbors (cost 1 or √2 for diagonals).
- **Data structures**: queue or priority queue, `came_from` map to rebuild the path.

Path reconstruction walks backward from the goal using `came_from` until the start is reached.

---

### BFS — Breadth-First Search

**Registry key:** `bfs`

**Idea:** Explore cells in “rings” outward from the start. The first time the goal is dequeued, you have found a path with the **fewest number of steps** (each step counts as 1, diagonals = 1 step).

**How it works:**

1. Put `start` in a FIFO queue.
2. While the queue is not empty:
   - Pop a cell `current`.
   - If `current == goal`, rebuild and return the path.
   - For each walkable neighbor not yet visited, record `came_from[neighbor] = current` and enqueue it.
3. If the queue empties without reaching the goal → **no path**.

**Best for:** Small grids, unweighted shortest path in “number of moves.”

**Not optimal for:** Diagonal costs (BFS treats all edges equally when expanding).

---

### Dijkstra — Shortest path with costs

**Registry key:** `dijkstra`

**Idea:** Always expand the cell with the **smallest total cost** from the start. Guarantees a minimum-cost path when edge weights are non-negative (here: 1.0 orthogonal, √2 diagonal).

**How it works:**

1. `g_score[start] = 0`; push `start` into a min-priority queue with priority 0.
2. Pop the lowest-cost cell `current`.
3. If `current == goal`, return reconstructed path.
4. For each neighbor with edge cost `w`:
   - `tentative = g_score[current] + w`
   - If `tentative` improves `g_score[neighbor]`, update `g_score`, set `came_from`, push with priority `tentative`.

**Best for:** Correct shortest **distance cost** on weighted grids.

**Trade-off:** Explores many cells; slower than A* on large maps.

---

### A* — A-star search

**Registry key:** `astar`

**Idea:** Dijkstra + **heuristic** that estimates remaining distance to the goal. Expands fewer cells while still finding an optimal path if the heuristic is **admissible** (never overestimates). This project uses Euclidean distance by default; `AStarPlanner` also accepts `octile` and `manhattan` (which becomes octile when diagonal moves are allowed, to stay admissible).

**Priority:** `f(n) = g(n) + weight * h(n)` (default `weight = 1.0`)

- `g(n)` — cost from start to `n` (same as Dijkstra).
- `h(n)` — heuristic from `n` to goal.
- `weight` — heuristic multiplier. `1.0` is standard A*, `0` behaves like
  Dijkstra, and values above `1.0` search more greedily but may return a
  non-optimal path.

**How it works:** Same as Dijkstra, but the priority queue uses
`f = tentative + weight * heuristic(neighbor, goal)` instead of only
`tentative`.

**Best for:** Default choice — good balance of speed and optimal paths on 2D grids.

---

### Greedy Best-First Search

**Registry key:** `greedy`

**Idea:** Always expand the cell that **looks closest** to the goal (`h` only), ignoring cost paid so far.

**Priority:** `f(n) = h(n)` only.

**Properties:**

- Very fast in open spaces.
- **Not guaranteed optimal** — can zig-zag or take expensive detours.
- Complete on this finite grid implementation, but may explore poor directions and return a costly path.

**Best for:** Quick “good enough” routes when optimality is not required.

---

### Weighted terrain costs

The terrain grid stores ground (`0`), walls (`1`), and water (`2`). An optional
floating-point traversal-cost layer penalizes walkable cells near walls and assigns
water a configurable high entry cost. A move costs its geometric distance multiplied
by the destination cell cost. The wall penalty decreases with Chebyshev distance.

Dijkstra and A* optimize this weighted cost. Greedy ignores it as a deliberately non-optimal baseline. BFS runs only for 4-way equal-cost movement; with `allow_diagonal` (on by default) or weighted terrain, both the GUI and headless runs replace it with Dijkstra.

Planners record expansion order, generated cells, maximum frontier size, final path cost, and planning time. The GUI can reveal the expansion progressively and overlay safety costs as a heatmap.

The Main-tab **Animate search** button plays the recorded expansion order as a
wavefront, highlights the current expanded cell, and then reconstructs the final
path backward from the goal. It can be paused, resumed, or replayed.

When a wall or water cell is drawn while the robot is moving, playback pauses immediately. The edited terrain and cost layers are refreshed, and the selected planner starts from the robot's current cell without resetting its pose. The new path goes through the targets that have not been visited yet. Moving the goal or adding targets during a run works the same way. The robot resumes only when a valid route exists. Its occupied cell cannot be turned into a wall; if the edit blocks every route, the robot remains stopped with a no-path status.

---

### Planning mode summary

| Mode | API | Behavior |
|------|-----|----------|
| Start → goal | `find_path` | Single segment |
| Via targets | `find_path_through_targets` | `start → t1 → t2 → … → goal` (concatenated segments) |
| Nearest goal | `find_path_to_nearest_goal` | Try each goal; pick minimum `path_cost` |

---

## Path post-processing

After planning:

1. The simulator keeps the validated raw cell path as its single path representation. The optional **`simplify_collinear`** helper remains available for notebook visualizations.
2. **`grid_path_to_waypoints`** converts cells to continuous centers `(col+0.5, row+0.5)`.
3. **Collision-safe path lookahead** targets the farthest visible path cell within `path_lookahead_cells` and stops at every turn.
4. A single **path index** records cell-by-cell progress for control, history, and the GUI. It only advances along the current straight run, so paths that visit a cell twice (for example, out to a target and back) are followed in order.

`path_cost` sums edge costs along the cell path (for comparing goals).

---

## Robot motion and controllers

### Kinematic model (unicycle / differential drive)

The true robot state is `(x, y, θ, v, ω)`:

```
x     ← x + v * cos(θ) * dt
y     ← y + v * sin(θ) * dt
θ     ← θ + ω * dt
```

- `v` — linear velocity (forward).
- `ω` — angular velocity (turn rate).

This is implemented in **`DifferentialDriveRobot`**.

---

### PID controller

**Registry key:** `pid`

**Role:** Track the current collision-safe lookahead target by adjusting `v` and `ω`.

**Logic (simplified):**

1. **Heading error** = angle from robot to waypoint minus `θ`.
2. **ω** from PID on heading error (clamped to `max_angular_speed`).
3. **v** from PID on distance to the lookahead target (clamped to `max_linear_speed`). This lets long straight paths reach the configured cap.
4. Before a direction change, lookahead stops at the corner; the robot decelerates and aligns to the new heading before translating.

PID objects are **persistent** so integral terms accumulate correctly. Their set-point
state is reset when a waypoint or replanned path changes, avoiding derivative kicks
and old integral commands. Conditional integration prevents windup at output limits.

**Plots (Graphs tab):** heading error, `v`, `ω` vs time.

---

### Pure Pursuit controller

**Registry key:** `pure_pursuit`

**Role:** Simpler geometric follower — compute curvature toward the waypoint using a **lookahead** distance and set `ω ≈ v * curvature`.

At sharp turns the path follower stops the robot and rotates it in place. The curvature formula has no meaning at zero speed, so Pure Pursuit then turns in proportion to the heading error.

Good baseline; less tuning than PID but less flexible on hard paths.

---

## Sensors and state estimation

### Position sensor

Adds **Gaussian noise** to true `(x, y)`:

```
measured_x = true_x + N(0, σ²)
measured_y = true_y + N(0, σ²)
```

`σ` = `sensor_noise_std` in config. Set `sensor_seed` to an integer to get the same
noise on every run.

---

### No estimator

**Registry key:** `none`

Passes through measurements (or true state depending on `control_state_mode`). Used when you want to see raw noise or perfect localization.

**Control state mode** (sidebar):

| Mode | Controller sees |
|------|-----------------|
| `true` | Perfect robot pose |
| `measured` | Noisy GPS-like position, with known heading |
| `estimated` | Filtered position, with known heading |

The position sensor does not measure heading. This simulator treats heading as a
separate perfect heading/odometry measurement; the Kalman filter estimates position
and velocity, not heading.

---

### Kalman filter 2D

**Registry key:** `kalman`

**Role:** Smooth noisy position and estimate velocity — **not** for path planning.

**State vector:** `[x, y, vx, vy]ᵀ`

**Predict step (constant velocity):**

- Advances position using current velocity over `dt`.
- Adds a white-acceleration `Q` with the standard time-scaled covariance terms.

**Update step:**

- Measurement = noisy `(x, y)`.
- Uses a linear solve for the Kalman gain and Joseph covariance update for stability.

The controller can follow the path using **estimated** position while the GUI still shows **true** pose and trail.

**Tuning:** measurement variance automatically follows the sensor variance by default:

```
kalman_measurement_noise ≈ sensor_noise_std²
```

| `sensor_noise_std` | Suggested `kalman_measurement_noise` |
|--------------------|--------------------------------------|
| 0.05 | 0.0025 |
| 0.15 | 0.0225 |
| 0.30 | 0.09 |

Use **`kalman_process_noise`** (default `0.1`) for maneuver tracking: lower =
smoother but laggier on turns; higher = snappier but noisier. Set
`kalman_measurement_noise` explicitly only when intentionally overriding automatic
sensor-variance synchronization.

Example:

```yaml
estimator_name: kalman
control_state_mode: estimated
sensor_noise_std: 0.15
kalman_process_noise: 0.05
kalman_measurement_noise: 0.0225
```

---

## Collision rules

Path planning avoids obstacle **cells**, but continuous motion could still cut corners or overshoot into walls.

**`apply_control_with_collision`** (each simulation step):

1. Split `dt` into several **substeps**.
2. For each substep, apply velocity integration.
3. Check:
   - Destination cell is walkable.
   - Every cell along the segment from old pose to new pose is walkable (exact grid-line crossings).
4. If blocked: **revert** to the last free pose and zero the velocity.

After a collision the simulator backs up along the path and tries again, up to
`max_stuck_recoveries` times. If it cannot recover, it sets `collision_stopped` and
keeps trying until the time limit.

So the robot **cannot drive over obstacles** even if the controller commands it.

---

## Simulation loop

Each **`step(dt)`**:

```
1. Build control state (true / measured / estimated) from the previous step's readings
2. Pick the lookahead target, or the back-up target while recovering
3. Controller → ControlCommand (v, ω)
4. apply_control_with_collision (respect grid)
5. Noisy measurement from sensor
6. Estimator.predict → estimator.update(measurement)
7. Advance the path index if close enough
8. Record history frame (every history_record_stride steps)
9. Stop if the end of the path is reached or time runs out
```

**Time limit:** the larger of `max_simulation_time` and the time the path length is
estimated to need, so a small value does not cut a long path short.

**Playback:** History buffer supports step forward/back and timeline scrubbing. Each frame remembers the plan it was recorded with, so scrubbing past a replan shows the path that was active then.

**Live replan:** When you paint obstacles, a debounced replan updates the cyan path without resetting the robot until you choose **Reset robot**.

---

## GUI and configuration

| Tab | Content |
|-----|---------|
| **Main (grid)** | Map, path, robot + heading arrow, mouse edit modes, random obstacles / maze |
| **Graphs** | PID, trajectory, errors, waypoint index, control effort |
| **Summary** | Planner, path lengths, collision flag, etc. |

**Sidebar groups:** Map, Planning, Display, and a collapsed Advanced group with the robot, controller, sensor, and performance settings.

Important speed knobs:

- **Robot max speed v / ω** — physical limits for the controller; actual speed is lower near turns and the goal.
- **Path lookahead** — maximum number of straight, visible path cells targeted ahead.
- **Playback multiplier** — GUI playback rate only; it does not change robot physics.

Load a YAML config with `--config` (see `config/example_simulation.yaml`), or use `SimulationConfig.from_yaml` / `to_yaml` from Python. Invalid values are rejected and unknown settings produce a warning.

### Learning notebooks

The **`notebooks/`** folder contains a guided Jupyter course (00–08): graph search theory, live demos using this codebase, PID/Pure Pursuit, Kalman, and the full pipeline. Install with `requirements.txt`.

---

## How to add a new algorithm

### New planner

1. Create `pathfinding_sim/planners/my_planner.py` subclassing `BasePlanner`.
2. Implement `find_path`.
3. Register in `pathfinding_sim/planners/__init__.py`:

   ```python
   PLANNER_REGISTRY["my_algo"] = MyPlanner
   ```

4. Add name to GUI combobox in `parameter_schema.py` if needed.

No changes to `Simulator` or GUI bridge are required.

### New controller or estimator

Same pattern: subclass base class → register in `CONTROLLER_REGISTRY` or `ESTIMATOR_REGISTRY`.

---

## Quick algorithm picker

| Goal | Suggested planner |
|------|-------------------|
| Fewest grid steps | `bfs` |
| Shortest weighted distance | `dijkstra` or `astar` |
| Large maps, optimal path | `astar` |
| Fast, rough path | `greedy` |

| Goal | Suggested controller |
|------|----------------------|
| Tunable, smooth following | `pid` |
| Simple geometric follow | `pure_pursuit` |

| Goal | Suggested estimator |
|------|------------------------|
| Perfect localization | `none` + control mode `true` |
| Noisy sensor demo | `none` + mode `measured` |
| Smoothed noisy pose | `kalman` + mode `estimated` |

---

## File map (where code lives)

```
pathfinding_sim/
  maps/           GridMap, GridBuilder, I/O, presets
  planners/       BFS, Dijkstra, A*, Greedy
  controllers/    PID, Pure Pursuit
  estimators/     None, KalmanFilter2D
  robot/          State, unicycle model, sensor
  simulation/     Simulator, waypoints, history, path executor
  utils/          Geometry, path utils, collision, priority queue
  visualization/  GUI, bridge, tabs, grid drawing
  config.py       SimulationConfig + registries
```

---

## Further reading

- [A* search](https://en.wikipedia.org/wiki/A*_search_algorithm)
- [Dijkstra's algorithm](https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm)
- [Breadth-first search](https://en.wikipedia.org/wiki/Breadth-first_search)
- [Pure pursuit](https://en.wikipedia.org/wiki/Pure_pursuit)
- [Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter)
