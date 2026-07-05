"""Headless smoke tests for the PySide6 GUI.

These run with the Qt "offscreen" platform plugin so they work in CI / sandboxes
without a real display. They're skipped entirely if PySide6 (or its native
dependencies, e.g. libEGL on Linux) aren't available - GUI correctness is secondary
to the `animal_vision.core` engine tests, which carry the actual colour-science
guarantees.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pyside6_widgets = pytest.importorskip(
    "PySide6.QtWidgets", reason="PySide6 (or a native dependency like libEGL) is not available"
)

from animal_vision.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = pyside6_widgets.QApplication.instance() or pyside6_widgets.QApplication([])
    yield app


def test_main_window_constructs_with_a_default_image(qapp):
    window = MainWindow()
    assert window.windowTitle() == "Animal Vision Simulator"
    assert window.original_rgb is not None
    assert len(window.cone_bar.values()) == 3  # default preset is the human trichromat


@pytest.mark.parametrize("preset_key", ["honeybee", "bird_tetrachromat", "protanopia", "dog"])
def test_selecting_presets_updates_cone_bar(qapp, preset_key):
    window = MainWindow()
    window._select_preset(preset_key)
    from animal_vision.core.presets import PRESETS

    expected = sorted(PRESETS[preset_key].cone_peaks_nm)
    actual = sorted(window.cone_bar.values())
    assert actual == expected
    assert window.current_preset_key == preset_key


def test_moving_a_pin_switches_to_custom(qapp):
    window = MainWindow()
    window._select_preset("human_trichromat")
    values = window.cone_bar.values()
    values[0] = 410
    window.cone_bar.set_values(values)
    window._on_cone_bar_changed()
    assert window.current_preset_key is None


def test_changing_cone_count_resizes_cone_bar(qapp):
    window = MainWindow()
    window.cone_count_spin._spin.setValue(4)
    assert len(window.cone_bar.values()) == 4
    window.cone_count_spin._spin.setValue(1)
    assert len(window.cone_bar.values()) == 1


def test_loading_an_image_and_rendering_end_to_end(qapp, tmp_path):
    window = MainWindow()
    sample_path = window._sample_paths[0]
    array = window._load_image_array(sample_path)
    window._set_original_image(array)
    assert window.original_rgb.shape == array.shape
    assert window.preview_rgb is not None

    from animal_vision.core.simulate import VisionModel

    model = VisionModel(window._current_cone_peaks())
    out = model.simulate_srgb_image(window.original_rgb, quantize_bits=7)
    assert out.shape == array.shape
    assert out.dtype == np.uint8


def test_cone_wavelength_bar_drag_updates_value(qapp):
    from PySide6.QtCore import QEvent, QPointF, Qt as QtCoreQt
    from PySide6.QtGui import QMouseEvent

    window = MainWindow()
    window._select_preset("human_trichromat")
    bar = window.cone_bar
    rect = bar._bar_rect()
    x0 = bar._x_for_wavelength(bar.values()[0], rect)

    press = QMouseEvent(
        QEvent.MouseButtonPress, QPointF(x0, rect.center().y()), QtCoreQt.LeftButton, QtCoreQt.LeftButton, QtCoreQt.NoModifier
    )
    bar.mousePressEvent(press)
    move = QMouseEvent(
        QEvent.MouseMove, QPointF(x0 + 30, rect.center().y()), QtCoreQt.LeftButton, QtCoreQt.LeftButton, QtCoreQt.NoModifier
    )
    bar.mouseMoveEvent(move)
    release = QMouseEvent(
        QEvent.MouseButtonRelease, QPointF(x0 + 30, rect.center().y()), QtCoreQt.LeftButton, QtCoreQt.NoButton, QtCoreQt.NoModifier
    )
    bar.mouseReleaseEvent(release)

    assert bar.values()[0] != 420.0
    assert window.current_preset_key is None  # dragging should have switched to custom
