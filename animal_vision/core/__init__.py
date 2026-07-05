"""Core colour-science pipeline: cone models, spectral reconstruction, and simulation.

This sub-package has no GUI dependencies (no PySide6 import) so it can be reused
directly in a script, a notebook, or a future web front-end.
"""

from animal_vision.core.presets import PRESETS, Preset
from animal_vision.core.simulate import VisionModel, simulate_image

__all__ = ["PRESETS", "Preset", "VisionModel", "simulate_image"]
