"""Small reusable Qt widgets used by the main window."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QLinearGradient, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QSpinBox, QVBoxLayout, QWidget

WAVELENGTH_MIN = 300
WAVELENGTH_MAX = 700


def wavelength_to_rgb(wavelength_nm: float) -> tuple[int, int, int]:
    """Approximate, purely-illustrative RGB colour for a wavelength (for the spectrum bar/pins).

    Visible-range (380-700nm) portion is the well-known public-domain approximation
    commonly attributed to Dan Bruton. Below 380nm (relevant to the UV-sensitive
    presets in this app - honeybee, bird) there is of course no "real" RGB colour at
    all; we fade to a muted violet purely so the near-UV part of the bar doesn't look
    dead/black. This function is a UI affordance only and plays no role in the science
    pipeline.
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


class ConeWavelengthBar(QWidget):
    """A single spectrum-gradient bar with one draggable "pin" per cone - like the stop
    markers on a gradient/hue picker in a graphics editor, but positioned by wavelength
    instead of hue.

    This replaces one-slider-per-cone: with several cones it's easier to see at a
    glance how they're spaced across the spectrum, and dragging a pin directly on top
    of the colours it's sensitive to is a more direct manipulation than an abstract
    slider track.
    """

    valuesChanged = Signal()

    _PIN_HALF_WIDTH = 7
    _PIN_HEIGHT = 9
    _HIT_RADIUS_PX = 14
    _BAR_TOP_MARGIN = 26  # room for the "xxx nm" label above each pin
    _BAR_HEIGHT = 26
    _BAR_BOTTOM_MARGIN = 6

    def __init__(self, initial_peaks_nm: list[float], parent: QWidget | None = None):
        super().__init__(parent)
        self._peaks: list[float] = list(initial_peaks_nm)
        self._dragging_index: int | None = None
        self.setMinimumHeight(self._BAR_TOP_MARGIN + self._BAR_HEIGHT + self._BAR_BOTTOM_MARGIN)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)

    # -- public API ----------------------------------------------------------------

    def values(self) -> list[float]:
        return list(self._peaks)

    def set_values(self, peaks_nm: list[float]) -> None:
        self._peaks = [float(p) for p in peaks_nm]
        self.update()

    # -- geometry helpers ------------------------------------------------------------

    def _bar_rect(self) -> QRectF:
        margin = 12
        return QRectF(margin, self._BAR_TOP_MARGIN, max(1, self.width() - 2 * margin), self._BAR_HEIGHT)

    def _x_for_wavelength(self, wavelength_nm: float, rect: QRectF) -> float:
        t = (wavelength_nm - WAVELENGTH_MIN) / (WAVELENGTH_MAX - WAVELENGTH_MIN)
        t = max(0.0, min(1.0, t))
        return rect.left() + t * rect.width()

    def _wavelength_for_x(self, x: float, rect: QRectF) -> float:
        t = (x - rect.left()) / rect.width() if rect.width() else 0.0
        t = max(0.0, min(1.0, t))
        return WAVELENGTH_MIN + t * (WAVELENGTH_MAX - WAVELENGTH_MIN)

    # -- painting --------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self._bar_rect()

        gradient = QLinearGradient(rect.left(), 0, rect.right(), 0)
        steps = 32
        for i in range(steps + 1):
            t = i / steps
            wl = WAVELENGTH_MIN + t * (WAVELENGTH_MAX - WAVELENGTH_MIN)
            r, g, b = wavelength_to_rgb(wl)
            gradient.setColorAt(t, QColor(r, g, b))
        painter.fillRect(rect, gradient)
        painter.setPen(QPen(QColor("#333333"), 1))
        painter.drawRect(rect)

        font_metrics = QFontMetrics(painter.font())
        for index, wavelength in enumerate(self._peaks):
            x = self._x_for_wavelength(wavelength, rect)
            self._draw_pin(painter, x, rect, index, font_metrics)

        painter.end()

    def _draw_pin(self, painter: QPainter, x: float, rect: QRectF, index: int, font_metrics: QFontMetrics) -> None:
        top_y = rect.top()
        triangle = QPolygonF(
            [
                QPointF(x - self._PIN_HALF_WIDTH, top_y - self._PIN_HEIGHT),
                QPointF(x + self._PIN_HALF_WIDTH, top_y - self._PIN_HEIGHT),
                QPointF(x, top_y),
            ]
        )
        painter.setPen(QPen(Qt.white, 1.5))
        painter.setBrush(QColor("#202020"))
        painter.drawPolygon(triangle)

        # A thin line through the bar makes the exact pin position readable even when
        # the triangle handle is small.
        painter.setPen(QPen(Qt.white, 1, Qt.DashLine))
        painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

        label = f"{int(round(self._peaks[index]))}nm"
        text_width = font_metrics.horizontalAdvance(label)
        painter.setPen(QPen(QColor("#111111")))
        painter.drawText(QPointF(x - text_width / 2, top_y - self._PIN_HEIGHT - 4), label)

    # -- mouse interaction -------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        rect = self._bar_rect()
        pos = event.position()
        best_index, best_distance = None, self._HIT_RADIUS_PX
        for index, wavelength in enumerate(self._peaks):
            distance = abs(self._x_for_wavelength(wavelength, rect) - pos.x())
            if distance <= best_distance:
                best_distance = distance
                best_index = index
        self._dragging_index = best_index
        if best_index is not None:
            self._drag_to(pos.x(), rect)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._dragging_index is None:
            return
        self._drag_to(event.position().x(), self._bar_rect())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._dragging_index = None

    def _drag_to(self, x: float, rect: QRectF) -> None:
        wavelength = round(self._wavelength_for_x(x, rect))
        if self._peaks[self._dragging_index] == wavelength:
            return
        self._peaks[self._dragging_index] = wavelength
        self.update()
        self.valuesChanged.emit()


def cone_labels(n: int) -> list[str]:
    """Label text for each cone in a custom vision model, by position (S/M/L, or
    Cone N for larger counts). Shared between any widget that needs to name cones
    consistently by their position in the peaks list.
    """
    if n == 1:
        return ["Rod"]
    if n <= 4:
        return ["Cone " + s for s in ["S", "M", "L", "L2"][:n]]
    return [f"Cone {i + 1}" for i in range(n)]


class ConePeakSpinRow(QWidget):
    """A row of small numeric spin boxes, one per cone peak wavelength.

    This is a type-an-exact-value complement to dragging pins on `ConeWavelengthBar`,
    not a replacement for it - both controls edit the same underlying peaks list and
    are kept in sync by whoever owns them (see `MainWindow`). Useful when you want to
    dial in a precise wavelength (e.g. matching a citation exactly) rather than
    eyeballing a drag.
    """

    valuesChanged = Signal()

    def __init__(self, initial_peaks_nm: list[float], parent: QWidget | None = None):
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._spins: list[QSpinBox] = []
        self.set_values(initial_peaks_nm)

    def _rebuild(self, n: int) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._spins = []

        for label in cone_labels(n):
            wrapper = QWidget()
            column = QVBoxLayout(wrapper)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(1)

            name_label = QLabel(label)
            name_label.setAlignment(Qt.AlignCenter)
            name_label.setStyleSheet("font-size: 10px; color: #666;")

            spin = QSpinBox()
            spin.setRange(WAVELENGTH_MIN, WAVELENGTH_MAX)
            spin.setSuffix(" nm")
            spin.valueChanged.connect(self._on_spin_changed)

            column.addWidget(name_label)
            column.addWidget(spin)
            self._layout.addWidget(wrapper)
            self._spins.append(spin)

        self._layout.addStretch(1)

    def values(self) -> list[float]:
        return [float(spin.value()) for spin in self._spins]

    def set_values(self, peaks_nm: list[float]) -> None:
        if len(peaks_nm) != len(self._spins):
            self._rebuild(len(peaks_nm))
        for spin, peak in zip(self._spins, peaks_nm):
            spin.blockSignals(True)
            spin.setValue(int(round(peak)))
            spin.blockSignals(False)

    def _on_spin_changed(self, _value: int) -> None:
        self.valuesChanged.emit()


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

    def set_title(self, title: str) -> None:
        self._title_label.setText(title)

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
