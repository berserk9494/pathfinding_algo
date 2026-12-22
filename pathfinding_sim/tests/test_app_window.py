"""Tests that drive the real window; skipped where no display is available."""

from __future__ import annotations

import time
import tkinter as tk

import pytest

from pathfinding_sim.config import SimulationConfig
from pathfinding_sim.visualization.app_window import AppWindow


@pytest.fixture
def app():
    try:
        window = AppWindow(SimulationConfig.default())
    except tk.TclError as error:
        pytest.skip(f"no display: {error}")
    window.root.withdraw()
    window.root.update()
    yield window
    window.root.destroy()


def _pump(app: AppWindow, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.root.update()
        time.sleep(0.005)


def _type(app: AppWindow, key: str, text: str) -> None:
    widget = app.control_panel._widgets[key]
    widget.delete(0, "end")
    widget.insert(0, text)


def test_quick_changes_to_two_settings_both_apply(app: AppWindow) -> None:
    panel = app.control_panel
    for key, value in (("kp_heading", 7.0), ("kd_heading", 1.5)):
        panel._vars[key].set(value)
        panel._set_from_widget(key)
    _pump(app, 0.6)
    assert app.bridge.config.kp_heading == 7.0
    assert app.bridge.config.kd_heading == 1.5
    assert panel._vars["kp_heading"].get() == 7.0


def test_build_grid_uses_typed_sizes(app: AppWindow) -> None:
    _type(app, "grid_rows", "12")
    _type(app, "grid_cols", "15")
    app.control_panel._build_button.invoke()
    assert app.bridge.sim.grid.grid.shape == (12, 15)


@pytest.mark.parametrize(("text", "rows"), [("2", 5), ("9999", 500), ("abc", 20)])
def test_typed_size_is_limited_to_the_allowed_range(app: AppWindow, text: str, rows: int) -> None:
    _type(app, "grid_rows", text)
    app.control_panel._set_from_widget("grid_rows")
    assert app.control_panel._pending["grid_rows"] == rows
    assert app.control_panel._widgets["grid_rows"].get() == str(rows)
    app.control_panel._pending.clear()


def test_only_the_visible_tab_is_redrawn(app: AppWindow, monkeypatch) -> None:
    drawn = []
    for name in ("main_tab", "graphs_tab", "summary_tab"):
        monkeypatch.setattr(getattr(app, name), "refresh", lambda name=name, **_: drawn.append(name))
    app._refresh_all()
    assert drawn == ["main_tab"]

    drawn.clear()
    app.notebook.select(app.graphs_tab)
    app.root.update()
    assert set(drawn) == {"graphs_tab"}
