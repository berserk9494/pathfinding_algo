"""Auto-built control panel from parameter schema."""

from __future__ import annotations

import tkinter as tk
from tkinter import scrolledtext, ttk
from typing import Any

from pathfinding_sim.visualization.parameter_schema import (
    MARKER_LEGEND,
    PARAMETER_SPECS,
    ParameterSpec,
)
from pathfinding_sim.visualization.simulation_bridge import SimulationBridge


_TERRAIN_DETAIL_KEYS = {
    "obstacle_weight_radius",
    "obstacle_max_penalty",
    "water_cost",
    "show_cost_heatmap",
}
_PID_ONLY_KEYS = {"kp_heading", "ki_heading", "kd_heading"}
_PATHFINDING_ONLY_HIDDEN_KEYS = {
    "grid_rows",
    "grid_cols",
    "random_obstacle_density",
    "obstacle_proximity_weighting",
    "obstacle_weight_radius",
    "obstacle_max_penalty",
    "water_cost",
    "show_cost_heatmap",
    "controller_name",
    "estimator_name",
    "control_state_mode",
    "max_linear_speed",
    "max_angular_speed",
    "path_lookahead_cells",
    "sim_speed",
    "dt",
    "max_simulation_time",
    "waypoint_tolerance",
    "kp_heading",
    "ki_heading",
    "kd_heading",
    "sensor_noise_std",
    "show_measurements",
    "show_estimate",
    "show_trail",
    "graphs_refresh_stride",
    "history_record_stride",
    "live_replan_delay_ms",
}


def parameter_is_visible(
    key: str,
    planner_name: str,
    weighted_terrain: bool,
    controller_name: str = "pid",
    estimator_name: str = "none",
    control_state_mode: str = "true",
    show_measurements: bool = True,
    show_estimate: bool = True,
    pathfinding_only: bool = False,
) -> bool:
    """Return whether a control affects the active configuration."""
    if pathfinding_only and key in _PATHFINDING_ONLY_HIDDEN_KEYS:
        return False
    if key == "astar_weight":
        return planner_name == "astar"
    supports_terrain_costs = planner_name in {"dijkstra", "astar"}
    if key == "obstacle_proximity_weighting":
        return supports_terrain_costs
    if key in _TERRAIN_DETAIL_KEYS:
        return supports_terrain_costs and weighted_terrain
    if key in _PID_ONLY_KEYS:
        return controller_name == "pid"
    if key == "show_estimate":
        return estimator_name != "none"
    if key == "sensor_noise_std":
        return (
            control_state_mode in {"measured", "estimated"}
            or show_measurements
            or (estimator_name != "none" and show_estimate)
        )
    return True


class ControlPanel(ttk.Frame):
    def __init__(self, parent, bridge: SimulationBridge, **kwargs) -> None:
        super().__init__(parent, **kwargs)
        self.bridge = bridge
        self._vars: dict[str, Any] = {}
        self._value_labels: dict[str, ttk.Label] = {}
        self._widgets: dict[str, tk.Widget] = {}
        self._rows: dict[str, ttk.Frame] = {}
        self._debounce_id: str | None = None
        self._pending: dict[str, object] = {}
        self._advanced_group: ttk.LabelFrame | None = None
        self._button_row: ttk.Frame | None = None
        self._build_button: ttk.Button | None = None
        self._reset_button: ttk.Button | None = None
        self._build()
        self.sync_from_config()
        bridge.on_update(self.sync_from_config)

    def sync_from_config(self) -> None:
        """Keep dependent controls consistent after planner compatibility changes."""
        for spec in PARAMETER_SPECS:
            value = getattr(self.bridge.config, spec.key)
            var = self._vars.get(spec.key)
            if spec.key in self._pending:
                continue  # Still being edited; do not overwrite it with the old value.
            if var is not None and self._read_var(spec.key) != value:
                var.set(value)
                self._update_value_label(spec.key)
        planner = self._widgets.get("planner_name")
        if isinstance(planner, ttk.Combobox):
            bfs_invalid = self.bridge.config.obstacle_proximity_weighting or self.bridge.config.allow_diagonal
            choices = ["dijkstra", "astar", "greedy"] if bfs_invalid else ["bfs", "dijkstra", "astar", "greedy"]
            planner.configure(values=choices)
        control_state = self._widgets.get("control_state_mode")
        if isinstance(control_state, ttk.Combobox):
            choices = ["true", "measured"]
            if self.bridge.config.estimator_name != "none":
                choices.append("estimated")
            control_state.configure(values=choices)
        self._sync_parameter_visibility()

    def _sync_parameter_visibility(self) -> None:
        planner = self.bridge.config.planner_name
        weighted = self.bridge.config.obstacle_proximity_weighting
        cfg = self.bridge.config
        for key, row in self._rows.items():
            if parameter_is_visible(
                key,
                planner,
                weighted,
                cfg.controller_name,
                cfg.estimator_name,
                cfg.control_state_mode,
                cfg.show_measurements,
                cfg.show_estimate,
                self.bridge.is_pathfinding_only(),
            ):
                row.grid()
            else:
                row.grid_remove()
        pathfinding_only = self.bridge.is_pathfinding_only()
        if self._advanced_group is not None:
            if pathfinding_only:
                self._advanced_group.pack_forget()
            elif not self._advanced_group.winfo_manager():
                options = {"fill": tk.X, "padx": 4, "pady": 4}
                if self._button_row is not None:
                    options["before"] = self._button_row
                self._advanced_group.pack(**options)
        for button in (self._build_button, self._reset_button):
            if button is None:
                continue
            if pathfinding_only:
                button.pack_forget()
            elif not button.winfo_manager():
                button.pack(side=tk.LEFT, padx=2)

    def _get_val(self, key: str):
        return getattr(self.bridge.config, key)

    def _format_value(self, spec: ParameterSpec, val) -> str:
        if spec.is_int:
            return str(int(val))
        try:
            return spec.format_str.format(float(val))
        except (TypeError, ValueError):
            return str(val)

    def _update_value_label(self, key: str) -> None:
        if key not in self._value_labels:
            return
        spec = next(s for s in PARAMETER_SPECS if s.key == key)
        val = self._vars[key].get()
        self._value_labels[key].config(text=self._format_value(spec, val))

    def _read_var(self, key: str):
        """Current widget value, or None if the typed text is not a number."""
        try:
            return self._vars[key].get()
        except tk.TclError:
            return None

    def _widget_value(self, spec: ParameterSpec):
        """Widget value converted to the config type and limited to the allowed range."""
        val = self._read_var(spec.key)
        if spec.widget in ("checkbox", "combobox"):
            return val
        if val is None:
            val = self._get_val(spec.key)
        val = max(spec.min_val, min(spec.max_val, float(val)))
        return int(val) if spec.is_int else val

    def _commit_typed(self, key: str) -> None:
        """Apply text typed into a spinbox once the user leaves the field."""
        if self._read_var(key) != self._pending.get(key, self._get_val(key)):
            self._set_from_widget(key)

    def _set_from_widget(self, key: str) -> None:
        spec = next(s for s in PARAMETER_SPECS if s.key == key)
        val = self._widget_value(spec)
        if spec.widget == "spinbox":
            self._vars[key].set(val)
        self._update_value_label(key)
        heavy = spec.on_change in ("rebuild_grid", "replan", "reset_sim", "hot_update")
        if heavy:
            self._schedule_apply(key, val, delay_ms=350)
        else:
            self.bridge.apply_parameter(key, val)

    def _schedule_apply(self, key: str, val: object, delay_ms: int) -> None:
        self._pending[key] = val
        if self._debounce_id is not None:
            self.after_cancel(self._debounce_id)
        self._debounce_id = self.after(delay_ms, self._run_pending_apply)

    def _run_pending_apply(self) -> None:
        if self._debounce_id is not None:
            self.after_cancel(self._debounce_id)
            self._debounce_id = None
        while self._pending:
            key = next(iter(self._pending))
            self.bridge.apply_parameter(key, self._pending.pop(key))

    def _build_grid(self) -> None:
        """Build from the sizes shown in the panel, even if they were only typed."""
        for spec in PARAMETER_SPECS:
            if spec.widget == "spinbox":
                self._commit_typed(spec.key)
        rebuilds = any(
            spec.key in self._pending and spec.on_change == "rebuild_grid"
            for spec in PARAMETER_SPECS
        )
        self._run_pending_apply()
        if not rebuilds:
            self.bridge.rebuild_grid()

    def _build(self) -> None:
        canvas = tk.Canvas(self)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._advanced_inner: ttk.Frame | None = None
        self._advanced_visible = tk.BooleanVar(value=False)

        groups: dict[str, ttk.Frame] = {}
        group_row_counts: dict[str, int] = {}
        for spec in PARAMETER_SPECS:
            if spec.group not in groups:
                groups[spec.group] = self._make_group(inner, spec.group)
                groups[spec.group].columnconfigure(0, weight=1)
                group_row_counts[spec.group] = 0
            frame = groups[spec.group]
            row = ttk.Frame(frame)
            row.grid(
                row=group_row_counts[spec.group], column=0,
                sticky="ew", padx=4, pady=2,
            )
            group_row_counts[spec.group] += 1
            lbl = ttk.Label(row, text=spec.label, width=18, anchor=tk.W)
            lbl.pack(side=tk.LEFT)
            if spec.help:
                _Tooltip(lbl, spec.help)

            if spec.widget == "checkbox":
                var = tk.BooleanVar(value=bool(self._get_val(spec.key)))
                cb = ttk.Checkbutton(row, variable=var, command=lambda k=spec.key: self._set_from_widget(k))
                cb.pack(side=tk.LEFT)
                widget = cb
            elif spec.widget == "combobox":
                var = tk.StringVar(value=str(self._get_val(spec.key)))
                cb = ttk.Combobox(row, textvariable=var, values=spec.choices or [], width=14, state="readonly")
                cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
                cb.bind("<<ComboboxSelected>>", lambda e, k=spec.key: self._set_from_widget(k))
                widget = cb
            elif spec.widget == "spinbox":
                var = tk.IntVar(value=int(self._get_val(spec.key)))
                sp = ttk.Spinbox(
                    row, from_=int(spec.min_val), to=int(spec.max_val), textvariable=var, width=6,
                    command=lambda k=spec.key: self._set_from_widget(k),
                )
                sp.pack(side=tk.LEFT)
                sp.bind("<Return>", lambda e, k=spec.key: self._set_from_widget(k))
                sp.bind("<FocusOut>", lambda e, k=spec.key: self._commit_typed(k))
                val_lbl = ttk.Label(row, text=str(int(self._get_val(spec.key))), width=8, anchor=tk.E)
                val_lbl.pack(side=tk.RIGHT)
                self._value_labels[spec.key] = val_lbl
                widget = sp
            else:
                var = tk.DoubleVar(value=float(self._get_val(spec.key)))
                sc = ttk.Scale(
                    row, from_=spec.min_val, to=spec.max_val, variable=var, orient=tk.HORIZONTAL,
                    command=lambda v, k=spec.key: self._set_from_widget(k),
                )
                sc.pack(side=tk.LEFT, fill=tk.X, expand=True)
                val_lbl = ttk.Label(row, text=self._format_value(spec, self._get_val(spec.key)), width=12, anchor=tk.E)
                val_lbl.pack(side=tk.RIGHT)
                self._value_labels[spec.key] = val_lbl
                widget = sc
            self._vars[spec.key] = var
            self._widgets[spec.key] = widget
            self._rows[spec.key] = row

        self._sync_parameter_visibility()

        btn_row = ttk.Frame(inner)
        self._button_row = btn_row
        btn_row.pack(fill=tk.X, padx=4, pady=8)
        self._build_button = ttk.Button(btn_row, text="Build Grid", command=self._build_grid)
        self._build_button.pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Replan", command=self.bridge.replan).pack(side=tk.LEFT, padx=2)
        self._reset_button = ttk.Button(btn_row, text="Reset Sim", command=self.bridge.reset_simulation)
        self._reset_button.pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Help", command=self._open_help).pack(side=tk.RIGHT, padx=2)
        self._sync_parameter_visibility()

    def _make_group(self, parent: tk.Widget, name: str) -> ttk.Frame:
        """Create a labelled group frame; 'Advanced' is collapsible and hidden by default."""
        lf = ttk.LabelFrame(parent, text=name)
        lf.pack(fill=tk.X, padx=4, pady=4)
        if name != "Advanced":
            return lf
        self._advanced_group = lf
        ttk.Checkbutton(
            lf, text="Show robot simulation / performance settings",
            variable=self._advanced_visible, command=self._toggle_advanced,
        ).pack(anchor=tk.W, padx=4, pady=2)
        self._advanced_inner = ttk.Frame(lf)
        return self._advanced_inner

    def _toggle_advanced(self) -> None:
        if self._advanced_inner is None:
            return
        if self._advanced_visible.get():
            self._advanced_inner.pack(fill=tk.X, padx=2, pady=2)
        else:
            self._advanced_inner.pack_forget()

    def _open_help(self) -> None:
        HelpWindow(self.winfo_toplevel())


class _Tooltip:
    """Lightweight hover tooltip for a widget."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 500) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            self.widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self) -> None:
        if self._tip is not None:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self._tip, text=self.text, justify=tk.LEFT, wraplength=320,
            background="#ffffe0", relief=tk.SOLID, borderwidth=1, padx=6, pady=4,
        ).pack()

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


class HelpWindow(tk.Toplevel):
    """Scrollable reference for every control variable and grid marker."""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.title("Help — controls & markers")
        self.geometry("560x640")
        text = scrolledtext.ScrolledText(self, wrap=tk.WORD, font=("Segoe UI", 10), padx=10, pady=10)
        text.pack(fill=tk.BOTH, expand=True)

        text.tag_configure("h1", font=("Segoe UI", 13, "bold"), spacing1=10, spacing3=6)
        text.tag_configure("h2", font=("Segoe UI", 11, "bold"), spacing1=8, spacing3=4)
        text.tag_configure("name", font=("Segoe UI", 10, "bold"))

        text.insert(tk.END, "Grid markers & colors\n", "h1")
        for symbol, _color, desc in MARKER_LEGEND:
            text.insert(tk.END, f"  {symbol}  ", "name")
            text.insert(tk.END, f"{desc}\n")

        text.insert(tk.END, "\nControl variables\n", "h1")
        seen_groups: set[str] = set()
        for spec in PARAMETER_SPECS:
            if spec.group not in seen_groups:
                seen_groups.add(spec.group)
                text.insert(tk.END, f"\n{spec.group}\n", "h2")
            text.insert(tk.END, f"  {spec.label}: ", "name")
            text.insert(tk.END, f"{spec.help or 'No description.'}\n")

        text.insert(tk.END, "\nToolbar buttons\n", "h1")
        for name, desc in (
            ("Brush size", "Sets the wall, water, and eraser brush width in grid cells."),
            ("Random obstacles / Random maze",
             "Scatters fresh random walls on the current grid (clearing the previous "
             "random scatter first). With the 'maze' preset it regenerates a new maze."),
            ("Animate search",
             "Plays expanded cells as a wavefront, then reconstructs the final path backward from the goal."),
            ("Clear terrain", "Removes all walls and water from the grid."),
            ("Clear targets", "Removes all intermediate target markers."),
            ("Reset robot", "Replans from the start marker and returns the robot to it."),
            ("Build Grid", "Rebuilds the grid from the selected preset and dimensions."),
            ("Replan", "Recomputes the path with the current settings. A robot that is under way continues from where it is."),
            ("Reset Sim", "Resets the simulation playback to the start."),
        ):
            text.insert(tk.END, f"  {name}: ", "name")
            text.insert(tk.END, f"{desc}\n")

        text.configure(state=tk.DISABLED)
        ttk.Button(self, text="Close", command=self.destroy).pack(pady=6)
