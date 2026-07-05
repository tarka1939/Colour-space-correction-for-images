"""Small reusable Qt widgets used by the main window."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QSpinBox, QVBoxLayout, QWidget

WAVELENGTH_MIN = 300
WAVELENGTH_MAX = 700


def wavelength_to_rgb(wavelength_nm: float) -> tuple[int, int, int]:
    """Approximate, purely-illustrative RGB colour for a wavelength (for slider handles/labels).

    Visible-range (380-700nm) portion is the well-known public-domain approximation
    commonly attributed to Dan Bruton. Below 380nm (relevant to the UV-sensitive
    presets in this app - honeybee, bird) there is of course no "real" RGB colour at
    all; we fade to a muted violet purely so the near-UV sliders don't look dead/black.
    This function is a UI affordance only and plays no role in the science pipeline.
    """
    wl = float(wavelength_nm)

    if wl < 380:
        t = max(0.0, min(1.0, (wl - WAVELENGTH_MIN) / (380 - WAVELENGTH_MIN)))
        r, g, b = 0.2 + 0.5 * t, 0.0, 0.3 + 0.6 * t
        return tuple(int(round(255 * c)) for c in (r, g, b))

    gamma = 0.8
    if wl < 440:
        r, g, b = -(wl - 440) / (440 - 380), 0.0, 1.0
    elif wl < 490:
        r, g, b = 0.0, (wl - 440) / (490 - 440), 1.0
    elif wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / (510 - 490)
    elif wl < 580:
        r, g, b = (wl - 510) / (580 - 510), 1.0, 0.0
    elif wl < 645:
        r, g, b = 1.0, -(wl - 645) / (645 - 580), 0.0
    elif wl <= 700:
        r, g, b = 1.0, 0.0, 0.0
    else:
        r, g, b = 0.3, 0.3, 0.3

    if wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380)
    elif wl <= 700:
        factor = 1.0
    else:
        factor = 0.3

    def _adjust(c: float) -> int:
        if c <= 0:
            return 0
        return int(round(255 * (c * factor) ** gamma))

    return _adjust(r), _adjust(g), _adjust(b)


def numpy_rgb_to_pixmap(array: np.ndarray) -> QPixmap:
    """uint8 HxWx3 (or HxWx4) numpy array -> QPixmap, safely detached from the numpy buffer."""
    array = np.ascontiguousarray(array)
    height, width = array.shape[:2]
    channels = array.shape[2] if array.ndim == 3 else 1
    if channels == 3:
        qimage = QImage(array.data, width, height, 3 * width, QImage.Format_RGB888)
    elif channels == 4:
        qimage = QImage(array.data, width, height, 4 * width, QImage.Format_RGBA8888)
    else:
        raise ValueError(f"expected 3 or 4 channel image, got shape {array.shape}")
    return QPixmap.fromImage(qimage.copy())  # .copy() detaches from the numpy buffer's lifetime


class ConeSliderRow(QWidget):
    """One labeled slider controlling a single cone's peak wavelength (lambda-max, nm)."""

    valueChanged = Signal()

    def __init__(self, label: str, initial_nm: float, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._swatch = QLabel()
        self._swatch.setFixedSize(18, 18)

        self._name_label = QLabel(label)
        self._name_label.setFixedWidth(64)

        self._slider = QSlider(Qt.Horizontal)
        self._slider.setMinimum(WAVELENGTH_MIN)
        self._slider.setMaximum(WAVELENGTH_MAX)
        self._slider.setValue(int(round(initial_nm)))
        self._slider.setSingleStep(1)
        self._slider.setPageStep(10)

        self._value_label = QLabel(f"{int(round(initial_nm))} nm")
        self._value_label.setFixedWidth(56)

        layout.addWidget(self._swatch)
        layout.addWidget(self._name_label)
        layout.addWidget(self._slider, stretch=1)
        layout.addWidget(self._value_label)

        self._slider.valueChanged.connect(self._on_value_changed)
        self._update_swatch(initial_nm)

    def _on_value_changed(self, value: int) -> None:
        self._value_label.setText(f"{value} nm")
        self._update_swatch(value)
        self.valueChanged.emit()

    def _update_swatch(self, wavelength_nm: float) -> None:
        r, g, b = wavelength_to_rgb(wavelength_nm)
        self._swatch.setStyleSheet(f"background-color: rgb({r},{g},{b}); border: 1px solid #333;")

    def value(self) -> float:
        return float(self._slider.value())

    def set_value(self, wavelength_nm: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(int(round(wavelength_nm)))
        self._slider.blockSignals(False)
        self._value_label.setText(f"{int(round(wavelength_nm))} nm")
        self._update_swatch(wavelength_nm)

    def set_label(self, label: str) -> None:
        self._name_label.setText(label)


class ImagePane(QWidget):
    """A titled panel that displays a numpy image, scaled to fit while preserving aspect ratio."""

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self._title_label = QLabel(title)
        self._title_label.setAlignment(Qt.AlignCenter)
        self._title_label.setStyleSheet("font-weight: bold;")

        self._image_label = QLabel("No image loaded")
        self._image_label.setAlignment(Qt.AlignCenter)
        self._image_label.setMinimumSize(200, 150)
        self._image_label.setStyleSheet("background-color: #222; color: #888;")

        layout.addWidget(self._title_label)
        layout.addWidget(self._image_label, stretch=1)

        self._pixmap: QPixmap | None = None

    def set_image(self, array: np.ndarray | None) -> None:
        if array is None:
            self._pixmap = None
            self._image_label.setText("No image loaded")
            self._image_label.setPixmap(QPixmap())
            return
        self._pixmap = numpy_rgb_to_pixmap(array)
        self._rescale()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self._image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._image_label.setPixmap(scaled)


class ConeCountSpinBox(QWidget):
    """Small labeled spin box for choosing how many cones a custom vision model has."""

    valueChanged = Signal(int)

    def __init__(self, minimum: int, maximum: int, initial: int, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Number of cone types:"))
        self._spin = QSpinBox()
        self._spin.setRange(minimum, maximum)
        self._spin.setValue(initial)
        self._spin.valueChanged.connect(self.valueChanged.emit)
        layout.addWidget(self._spin)
        layout.addStretch(1)

    def value(self) -> int:
        return self._spin.value()

    def set_value(self, value: int) -> None:
        self._spin.blockSignals(True)
        self._spin.setValue(value)
        self._spin.blockSignals(False)
