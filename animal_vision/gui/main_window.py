"""Main application window: preset controls on the left, before/after image panes on
the right, and a spectrum bar with draggable cone pins running underneath both.

Design notes
------------
- The colour-science work (everything in `animal_vision.core`) is completely GUI-free;
  this window just wires user input to `VisionModel` and displays the result. That
  separation is what would let a future web front-end reuse the same engine.
- Interactive dragging recomputes a *downsampled* preview only (fast); "Save Simulated
  Image As..." re-renders at full resolution once, on demand.
- Moving a pin (or changing the cone count) switches the app into "custom" mode - a
  named preset is just a convenient starting point, not a locked mode.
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
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from animal_vision.core.presets import DEFAULT_PRESET_KEY, MAX_CUSTOM_CONES, MIN_CUSTOM_CONES, PRESETS
from animal_vision.core.simulate import VisionModel
from animal_vision.gui.widgets import ConeCountSpinBox, ConePeakSpinRow, ConeWavelengthBar, ImagePane

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLES_DIR = os.path.join(REPO_ROOT, "assets", "samples")

# PREVIEW_QUANTIZE_BITS was originally 5 (32 levels/channel), which was coarse enough
# to visibly posterize smooth gradients on saturated images (e.g. the bundled
# colour-wheel sample) - the "clear lines in what used to be a gradient" bug. 6 bits
# (64 levels/channel) is the same precision simulate_srgb_image's own docstring already
# describes as "visually indistinguishable from full precision", and is still fast
# enough for interactive dragging (~85ms for a 480px preview, well inside
# DRAG_DEBOUNCE_MS below). See CHANGELOG.md.
PREVIEW_MAX_DIM = 480
PREVIEW_QUANTIZE_BITS = 6
FULL_RENDER_QUANTIZE_BITS = 7
DRAG_DEBOUNCE_MS = 80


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
        self.resize(1180, 820)

        self.original_rgb: np.ndarray | None = None
        self.preview_rgb: np.ndarray | None = None
        self.current_preset_key: str | None = DEFAULT_PRESET_KEY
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
        self.preset_combo.addItem("Custom (drag pins below)", userData="custom")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        model_layout.addWidget(self.preset_combo)

        self.cone_count_spin = ConeCountSpinBox(MIN_CUSTOM_CONES, MAX_CUSTOM_CONES, 3)
        self.cone_count_spin.valueChanged.connect(self._on_cone_count_changed)
        model_layout.addWidget(self.cone_count_spin)

        self.description_label = QLabel("")
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet("color: #444; font-size: 11px;")
        model_layout.addWidget(self.description_label)

        left_layout.addWidget(model_group)

        # -- Rendering options ---------------------------------------------------
        options_group = QGroupBox("Rendering")
        options_layout = QVBoxLayout(options_group)
        self.auto_exposure_checkbox = QCheckBox("Auto-exposure (recommended)")
        self.auto_exposure_checkbox.setChecked(True)
        self.auto_exposure_checkbox.toggled.connect(self._schedule_preview_update)
        options_layout.addWidget(self.auto_exposure_checkbox)

        # -- Display mode: faithful colour (default) vs maximize-spread. The latter
        # matters most for cone counts above 3 (tetrachromats), where the faithful fit
        # has more than enough catches to reconstruct the original almost exactly,
        # which tends to make the extra cone's influence invisible - see
        # `_fit_pca_display_weights` in core/simulate.py.
        display_mode_row = QHBoxLayout()
        display_mode_row.addWidget(QLabel("Display mode:"))
        self.display_mode_combo = QComboBox()
        self.display_mode_combo.addItem("Faithful colour", userData="faithful")
        self.display_mode_combo.addItem("Maximize contrast", userData="maximize_spread")
        self.display_mode_combo.currentIndexChanged.connect(self._schedule_preview_update)
        display_mode_row.addWidget(self.display_mode_combo, stretch=1)
        options_layout.addLayout(display_mode_row)

        self.contrast_stretch_checkbox = QCheckBox("Independent per-channel contrast stretch")
        self.contrast_stretch_checkbox.toggled.connect(self._schedule_preview_update)
        options_layout.addWidget(self.contrast_stretch_checkbox)

        saturation_row = QHBoxLayout()
        saturation_row.addWidget(QLabel("Saturation boost:"))
        self.saturation_slider = QSlider(Qt.Horizontal)
        self.saturation_slider.setMinimum(10)  # 1.0x
        self.saturation_slider.setMaximum(40)  # 4.0x
        self.saturation_slider.setValue(10)
        self.saturation_slider.valueChanged.connect(self._on_saturation_slider_changed)
        self.saturation_value_label = QLabel("1.0x")
        self.saturation_value_label.setFixedWidth(36)
        saturation_row.addWidget(self.saturation_slider, stretch=1)
        saturation_row.addWidget(self.saturation_value_label)
        options_layout.addLayout(saturation_row)

        self.novelty_overlay_checkbox = QCheckBox("Show cone-novelty overlay instead of simulated image")
        self.novelty_overlay_checkbox.toggled.connect(self._on_novelty_overlay_toggled)
        options_layout.addWidget(self.novelty_overlay_checkbox)

        self.novelty_legend_label = QLabel(
            "Amber = this cone set reads higher than a human trichromat would predict; "
            "violet = lower. Deliberately exaggerated (±2.5σ) to be visible at all - "
            "see Help > About for the important caveat on what this does and doesn't mean."
        )
        self.novelty_legend_label.setWordWrap(True)
        self.novelty_legend_label.setStyleSheet("color: #444; font-size: 10px;")
        self.novelty_legend_label.setVisible(False)
        options_layout.addWidget(self.novelty_legend_label)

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

        # -- Image panes + spectrum bar --------------------------------------------
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Horizontal)
        self.original_pane = ImagePane("Original (human-visible)")
        self.simulated_pane = ImagePane("Simulated")
        splitter.addWidget(self.original_pane)
        splitter.addWidget(self.simulated_pane)
        splitter.setSizes([1, 1])
        right_layout.addWidget(splitter, stretch=1)

        cone_bar_group = QGroupBox("Cone peak wavelengths - drag a pin or type an exact value")
        cone_bar_layout = QVBoxLayout(cone_bar_group)
        self.cone_bar = ConeWavelengthBar([420.0, 530.0, 560.0])
        self.cone_bar.valuesChanged.connect(self._on_cone_bar_changed)
        cone_bar_layout.addWidget(self.cone_bar)

        self.cone_spin_row = ConePeakSpinRow(self.cone_bar.values())
        self.cone_spin_row.valuesChanged.connect(self._on_cone_spin_changed)
        cone_bar_layout.addWidget(self.cone_spin_row)

        right_layout.addWidget(cone_bar_group)

        root_layout.addWidget(left_scroll)
        root_layout.addWidget(right_panel, stretch=1)

        self.setCentralWidget(central)
        self.statusBar().showMessage("Open an image or pick a bundled sample to begin.")

    def _populate_sample_combo(self) -> None:
        self.sample_combo.clear()
        self.sample_combo.addItem("Load bundled sample image...")
        self._sample_paths = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.png")))
        for path in self._sample_paths:
            name = os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()
            self.sample_combo.addItem(name)

    # -- Preset / cone-bar wiring ---------------------------------------------------

    def _select_preset(self, key: str) -> None:
        preset = PRESETS[key]
        self.current_preset_key = key
        index = self.preset_combo.findData(key)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(index)
        self.preset_combo.blockSignals(False)

        self.cone_count_spin.set_value(min(len(preset.cone_peaks_nm), MAX_CUSTOM_CONES))
        self.cone_bar.set_values(list(preset.cone_peaks_nm))
        self.cone_spin_row.set_values(list(preset.cone_peaks_nm))
        self.description_label.setText(f"{preset.description}\n\nSource: {preset.citation}")
        self._schedule_preview_update()

    def _on_preset_combo_changed(self, index: int) -> None:
        key = self.preset_combo.itemData(index)
        if key == "custom":
            self.current_preset_key = None
            self.description_label.setText(
                "Custom vision model: drag the pins on the spectrum bar below to place "
                "each cone's peak sensitivity wavelength (300-700nm) wherever you like."
            )
            return
        self._select_preset(key)

    def _on_cone_count_changed(self, n: int) -> None:
        current = self.cone_bar.values()
        if len(current) < n:
            extra = np.linspace(400, 600, n - len(current)).tolist()
            current = current + extra
        else:
            current = current[:n]
        self.current_preset_key = None
        self._set_custom_combo_selection()
        self.description_label.setText("Custom vision model.")
        self.cone_bar.set_values(current)
        self.cone_spin_row.set_values(current)
        self._schedule_preview_update()

    def _on_cone_bar_changed(self) -> None:
        # Pin dragged: mirror the new values into the numeric spin boxes.
        self.cone_spin_row.set_values(self.cone_bar.values())
        self._mark_custom_if_needed()
        self._schedule_preview_update()

    def _on_cone_spin_changed(self) -> None:
        # Numeric value typed: mirror the new values into the spectrum bar's pins.
        self.cone_bar.set_values(self.cone_spin_row.values())
        self._mark_custom_if_needed()
        self._schedule_preview_update()

    def _mark_custom_if_needed(self) -> None:
        if self.current_preset_key is not None:
            self.current_preset_key = None
            self._set_custom_combo_selection()
            self.description_label.setText("Custom vision model (adjusted from a preset).")

    def _set_custom_combo_selection(self) -> None:
        index = self.preset_combo.findData("custom")
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(index)
        self.preset_combo.blockSignals(False)

    def _current_cone_peaks(self) -> list[float]:
        return self.cone_bar.values()

    def _current_display_mode(self) -> str:
        return self.display_mode_combo.currentData()

    def _current_saturation_boost(self) -> float:
        return self.saturation_slider.value() / 10.0

    def _on_saturation_slider_changed(self, value: int) -> None:
        self.saturation_value_label.setText(f"{value / 10.0:.1f}x")
        self._schedule_preview_update()

    def _on_novelty_overlay_toggled(self, checked: bool) -> None:
        self.novelty_legend_label.setVisible(checked)
        self.simulated_pane.set_title("Cone-novelty overlay" if checked else "Simulated")
        self._schedule_preview_update()

    # -- Image loading & rendering -------------------------------------------------

    def _load_startup_image(self) -> None:
        if not self._sample_paths:
            return
        preferred = [p for p in self._sample_paths if os.path.basename(p) == "garden_scene.png"]
        startup_path = preferred[0] if preferred else self._sample_paths[0]
        self._set_original_image(self._load_image_array(startup_path))

    @staticmethod
    def _load_image_array(path: str) -> np.ndarray:
        return np.array(Image.open(path).convert("RGB"))

    def _set_original_image(self, array: np.ndarray) -> None:
        self.original_rgb = array
        self.original_pane.set_image(array)
        self.preview_rgb = _downsample_for_preview(array)
        self._recompute_preview()

    def _schedule_preview_update(self) -> None:
        self._update_timer.start(DRAG_DEBOUNCE_MS)

    def _recompute_preview(self) -> None:
        if self.preview_rgb is None:
            return
        peaks = self._current_cone_peaks()
        if not peaks:
            return
        model = VisionModel(peaks, display_mode=self._current_display_mode())
        if self.novelty_overlay_checkbox.isChecked():
            out = model.simulate_novelty_overlay_srgb_image(
                self.preview_rgb, quantize_bits=PREVIEW_QUANTIZE_BITS
            )
        else:
            out = model.simulate_srgb_image(
                self.preview_rgb,
                auto_exposure=self.auto_exposure_checkbox.isChecked(),
                quantize_bits=PREVIEW_QUANTIZE_BITS,
                contrast_stretch=self.contrast_stretch_checkbox.isChecked(),
                saturation_boost=self._current_saturation_boost(),
            )
        self.simulated_pane.set_image(out)
        sorted_peaks = ", ".join(f"{p:.0f}nm" for p in sorted(peaks))
        baseline_note = " (unmodified - this is the reference view)" if model.is_human_baseline else ""
        self.statusBar().showMessage(f"Cone peaks: {sorted_peaks}{baseline_note}")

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
            model = VisionModel(self._current_cone_peaks(), display_mode=self._current_display_mode())
            if self.novelty_overlay_checkbox.isChecked():
                out = model.simulate_novelty_overlay_srgb_image(
                    self.original_rgb, quantize_bits=FULL_RENDER_QUANTIZE_BITS
                )
            else:
                out = model.simulate_srgb_image(
                    self.original_rgb,
                    auto_exposure=self.auto_exposure_checkbox.isChecked(),
                    quantize_bits=FULL_RENDER_QUANTIZE_BITS,
                    contrast_stretch=self.contrast_stretch_checkbox.isChecked(),
                    saturation_boost=self._current_saturation_boost(),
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
            "<p>The 'Human (normal trichromat)' baseline is shown unmodified - it "
            "represents the photo as a normal human already sees it. Every other preset "
            "is a genuine simulation relative to that baseline.</p>"
            "<p><b>Making subtle differences easier to see:</b></p>"
            "<ul>"
            "<li><b>Display mode</b> - 'Maximize contrast' shows this cone set's own "
            "response spread instead of trying to reconstruct the original photo's "
            "colours; most useful for cone counts above 3, where 'Faithful colour' has "
            "more than enough information to reconstruct the original almost exactly.</li>"
            "<li><b>Contrast stretch / saturation boost</b> - cosmetic post-processing "
            "that makes whatever colour variation is already present easier to see.</li>"
            "<li><b>Cone-novelty overlay</b> - a false-colour heatmap of the part of this "
            "cone set's response that an ordinary human trichromat's 3 cones can't "
            "already predict. This is necessarily a small, mostly clipping-driven "
            "signal, not measured extra spectral information - a photo never captured "
            "real ultraviolet reflectance in the first place - but it is the closest "
            "thing to 'what does the extra/shifted cone actually contribute' this app "
            "can honestly compute, and this view exists to make that small signal "
            "visible rather than silently invisible.</li>"
            "</ul>"
            "<p>See ARCHITECTURE.md in the project repository for full details, citations, "
            "and the scientific caveats (this is an illustrative simulation, not a "
            "colorimetric measurement, especially for the ultraviolet-sensitive presets).</p>",
        )
