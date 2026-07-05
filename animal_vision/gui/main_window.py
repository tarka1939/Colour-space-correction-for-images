"""Main application window: preset/slider controls on the left, before/after image panes
on the right.

Design notes
------------
- The colour-science work (everything in `animal_vision.core`) is completely GUI-free;
  this window just wires user input to `VisionModel` and displays the result. That
  separation is what would let a future web front-end reuse the same engine.
- Interactive slider dragging recomputes a *downsampled* preview only (fast); "Save
  Simulated Image As..." re-renders at full resolution once, on demand.
- Moving any slider (or changing the cone count) switches the app into "custom" mode -
  a named preset is just a convenient starting point for the sliders, not a locked mode.
"""

from __future__ import annotations

import glob
import os

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from animal_vision.core.presets import DEFAULT_PRESET_KEY, MAX_CUSTOM_CONES, MIN_CUSTOM_CONES, PRESETS
from animal_vision.core.simulate import VisionModel
from animal_vision.gui.widgets import ConeCountSpinBox, ConeSliderRow, ImagePane

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLES_DIR = os.path.join(REPO_ROOT, "assets", "samples")

PREVIEW_MAX_DIM = 480
PREVIEW_QUANTIZE_BITS = 5
FULL_RENDER_QUANTIZE_BITS = 7
SLIDER_DEBOUNCE_MS = 120


def _downsample_for_preview(image: np.ndarray, max_dim: int = PREVIEW_MAX_DIM) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_dim / max(height, width))
    if scale >= 1.0:
        return image
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return np.array(Image.fromarray(image).resize(new_size, Image.BILINEAR))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Animal Vision Simulator")
        self.resize(1180, 760)

        self.original_rgb: np.ndarray | None = None
        self.preview_rgb: np.ndarray | None = None
        self.current_preset_key: str | None = DEFAULT_PRESET_KEY
        self.cone_sliders: list[ConeSliderRow] = []
        self._sample_paths: list[str] = []

        self._update_timer = QTimer(self)
        self._update_timer.setSingleShot(True)
        self._update_timer.timeout.connect(self._recompute_preview)

        self._build_menu()
        self._build_ui()
        self._select_preset(DEFAULT_PRESET_KEY)
        self._load_startup_image()

    # -- UI construction ---------------------------------------------------------

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        open_action = QAction("&Open Image...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._on_open_image)
        file_menu.addAction(open_action)

        save_action = QAction("&Save Simulated Image As...", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._on_save_image)
        file_menu.addAction(save_action)

        file_menu.addSeparator()
        quit_action = QAction("E&xit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("&Help")
        about_action = QAction("&About / Sources", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_ui(self) -> None:
        central = QWidget()
        root_layout = QHBoxLayout(central)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(340)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_scroll.setWidget(left_panel)

        # -- Vision model selector -------------------------------------------------
        model_group = QGroupBox("Vision model")
        model_layout = QVBoxLayout(model_group)

        self.preset_combo = QComboBox()
        for key, preset in PRESETS.items():
            self.preset_combo.addItem(preset.label, userData=key)
        self.preset_combo.addItem("Custom (drag sliders below)", userData="custom")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        model_layout.addWidget(self.preset_combo)

        self.description_label = QLabel("")
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet("color: #444; font-size: 11px;")
        model_layout.addWidget(self.description_label)

        left_layout.addWidget(model_group)

        # -- Cone sliders ------------------------------------------------------------
        cones_group = QGroupBox("Cone peak wavelengths")
        cones_layout = QVBoxLayout(cones_group)

        self.cone_count_spin = ConeCountSpinBox(MIN_CUSTOM_CONES, MAX_CUSTOM_CONES, 3)
        self.cone_count_spin.valueChanged.connect(self._on_cone_count_changed)
        cones_layout.addWidget(self.cone_count_spin)

        self.sliders_container = QWidget()
        self.sliders_layout = QVBoxLayout(self.sliders_container)
        self.sliders_layout.setContentsMargins(0, 0, 0, 0)
        cones_layout.addWidget(self.sliders_container)

        left_layout.addWidget(cones_group)

        # -- Rendering options ---------------------------------------------------
        options_group = QGroupBox("Rendering")
        options_layout = QVBoxLayout(options_group)
        self.auto_exposure_checkbox = QCheckBox("Auto-exposure (recommended)")
        self.auto_exposure_checkbox.setChecked(True)
        self.auto_exposure_checkbox.toggled.connect(self._schedule_preview_update)
        options_layout.addWidget(self.auto_exposure_checkbox)
        left_layout.addWidget(options_group)

        # -- Image source ---------------------------------------------------------
        image_group = QGroupBox("Image")
        image_layout = QVBoxLayout(image_group)

        open_button = QPushButton("Open Image...")
        open_button.clicked.connect(self._on_open_image)
        image_layout.addWidget(open_button)

        self.sample_combo = QComboBox()
        self._populate_sample_combo()
        self.sample_combo.activated.connect(self._on_sample_combo_activated)
        image_layout.addWidget(self.sample_combo)

        save_button = QPushButton("Save Simulated Image As...")
        save_button.clicked.connect(self._on_save_image)
        image_layout.addWidget(save_button)

        left_layout.addWidget(image_group)
        left_layout.addStretch(1)

        # -- Image panes ------------------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)
        self.original_pane = ImagePane("Original (human-visible)")
        self.simulated_pane = ImagePane("Simulated")
        splitter.addWidget(self.original_pane)
        splitter.addWidget(self.simulated_pane)
        splitter.setSizes([1, 1])

        root_layout.addWidget(left_scroll)
        root_layout.addWidget(splitter, stretch=1)

        self.setCentralWidget(central)
        self.statusBar().showMessage("Open an image or pick a bundled sample to begin.")

    def _populate_sample_combo(self) -> None:
        self.sample_combo.clear()
        self.sample_combo.addItem("Load bundled sample image...")
        self._sample_paths = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.png")))
        for path in self._sample_paths:
            name = os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()
            self.sample_combo.addItem(name)

    # -- Preset / slider wiring ---------------------------------------------------

    def _rebuild_sliders(self, cone_peaks_nm: list[float]) -> None:
        while self.sliders_layout.count():
            item = self.sliders_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self.cone_sliders = []

        labels = self._labels_for(len(cone_peaks_nm))
        for label, peak in zip(labels, cone_peaks_nm):
            row = ConeSliderRow(label, peak)
            row.valueChanged.connect(self._on_slider_changed)
            self.sliders_layout.addWidget(row)
            self.cone_sliders.append(row)

    @staticmethod
    def _labels_for(n: int) -> list[str]:
        if n == 1:
            return ["Rod"]
        if n <= 4:
            return ["Cone " + s for s in ["S", "M", "L", "L2"][:n]]
        return [f"Cone {i + 1}" for i in range(n)]

    def _select_preset(self, key: str) -> None:
        preset = PRESETS[key]
        self.current_preset_key = key
        index = self.preset_combo.findData(key)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(index)
        self.preset_combo.blockSignals(False)

        self.cone_count_spin.set_value(min(len(preset.cone_peaks_nm), MAX_CUSTOM_CONES))
        self._rebuild_sliders(list(preset.cone_peaks_nm))
        self.description_label.setText(f"{preset.description}\n\nSource: {preset.citation}")
        self._schedule_preview_update()

    def _on_preset_combo_changed(self, index: int) -> None:
        key = self.preset_combo.itemData(index)
        if key == "custom":
            self.current_preset_key = None
            self.description_label.setText(
                "Custom vision model: drag the sliders below to place each cone's peak "
                "sensitivity wavelength (300-700nm) wherever you like."
            )
            return
        self._select_preset(key)

    def _on_cone_count_changed(self, n: int) -> None:
        current = [row.value() for row in self.cone_sliders]
        if len(current) < n:
            extra = np.linspace(400, 600, n - len(current)).tolist()
            current = current + extra
        else:
            current = current[:n]
        self.current_preset_key = None
        self._set_custom_combo_selection()
        self.description_label.setText("Custom vision model.")
        self._rebuild_sliders(current)
        self._schedule_preview_update()

    def _on_slider_changed(self) -> None:
        if self.current_preset_key is not None:
            self.current_preset_key = None
            self._set_custom_combo_selection()
            self.description_label.setText("Custom vision model (adjusted from a preset).")
        self._schedule_preview_update()

    def _set_custom_combo_selection(self) -> None:
        index = self.preset_combo.findData("custom")
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(index)
        self.preset_combo.blockSignals(False)

    def _current_cone_peaks(self) -> list[float]:
        return [row.value() for row in self.cone_sliders]

    # -- Image loading & rendering -------------------------------------------------

    def _load_startup_image(self) -> None:
        if self._sample_paths:
            self._set_original_image(self._load_image_array(self._sample_paths[0]))

    @staticmethod
    def _load_image_array(path: str) -> np.ndarray:
        return np.array(Image.open(path).convert("RGB"))

    def _set_original_image(self, array: np.ndarray) -> None:
        self.original_rgb = array
        self.original_pane.set_image(array)
        self.preview_rgb = _downsample_for_preview(array)
        self._recompute_preview()

    def _schedule_preview_update(self) -> None:
        self._update_timer.start(SLIDER_DEBOUNCE_MS)

    def _recompute_preview(self) -> None:
        if self.preview_rgb is None or not self.cone_sliders:
            return
        peaks = self._current_cone_peaks()
        model = VisionModel(peaks)
        out = model.simulate_srgb_image(
            self.preview_rgb,
            auto_exposure=self.auto_exposure_checkbox.isChecked(),
            quantize_bits=PREVIEW_QUANTIZE_BITS,
        )
        self.simulated_pane.set_image(out)
        sorted_peaks = ", ".join(f"{p:.0f}nm" for p in sorted(peaks))
        self.statusBar().showMessage(f"Cone peaks: {sorted_peaks}")

    # -- Actions ------------------------------------------------------------------

    def _on_open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        try:
            array = self._load_image_array(path)
        except Exception as exc:  # noqa: BLE001 - surface any load failure to the user
            QMessageBox.warning(self, "Could not open image", str(exc))
            return
        self.sample_combo.setCurrentIndex(0)
        self._set_original_image(array)

    def _on_sample_combo_activated(self, index: int) -> None:
        if index == 0:
            return
        path = self._sample_paths[index - 1]
        self._set_original_image(self._load_image_array(path))
        self.sample_combo.setCurrentIndex(0)

    def _on_save_image(self) -> None:
        if self.original_rgb is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Simulated Image", "simulated.png", "PNG Image (*.png);;JPEG Image (*.jpg)"
        )
        if not path:
            return

        self.setCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            model = VisionModel(self._current_cone_peaks())
            out = model.simulate_srgb_image(
                self.original_rgb,
                auto_exposure=self.auto_exposure_checkbox.isChecked(),
                quantize_bits=FULL_RENDER_QUANTIZE_BITS,
            )
            Image.fromarray(out).save(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not save image", str(exc))
            return
        finally:
            self.unsetCursor()
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Animal Vision Simulator",
            "<p>Simulates how other animals (and human colour-blindness variants) might "
            "see, based on published cone photoreceptor peak sensitivities.</p>"
            "<p><b>Key methods:</b></p>"
            "<ul>"
            "<li>Cone sensitivity curves: Govardovskii et al. (2000) visual pigment template</li>"
            "<li>Colour matching functions: Wyman, Sloan &amp; Shirley (2013) analytic CIE fit</li>"
            "<li>Reflectance estimation: smoothest-metamer spectral reconstruction</li>"
            "</ul>"
            "<p>See ARCHITECTURE.md in the project repository for full details, citations, "
            "and the scientific caveats (this is an illustrative simulation, not a "
            "colorimetric measurement, especially for the ultraviolet-sensitive presets).</p>",
        )
