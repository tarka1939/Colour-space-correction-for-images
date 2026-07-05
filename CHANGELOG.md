# Changelog

All notable changes to this project are recorded here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased] - 2026-07-06

### Changed

- Replaced the one-slider-per-cone control with a single interactive spectrum bar
  (`ConeWavelengthBar`) below the before/after image panes: each cone is a draggable
  pin positioned directly on a 300-700nm gradient, similar to a hue-picker widget.
- The "Human (normal trichromat)" baseline preset is now a pixel-perfect passthrough
  of the original photo (`VisionModel.is_human_baseline`), instead of running through
  the same approximate reflectance/cone-catch pipeline as every other preset. That
  pipeline is good-but-not-perfect by design, which meant the baseline - meant to be
  the fixed reference point - was visibly drifting from the original for no good
  reason. See ARCHITECTURE.md section 6b.
- Default startup image is now the garden scene (previously whichever sample sorted
  first alphabetically).

### Added

- README note distinguishing this app's UV-extrapolation limitation from structural
  colour / iridescence (e.g. glossy starlings), which is a different, out-of-scope
  phenomenon this app cannot simulate from a single photo.
- Tests for the baseline passthrough behaviour and the new spectrum-bar widget.

## [0.1.0] - 2026-07-05

Initial version of the Animal Vision Simulator desktop app.

### Added

- Core colour-science engine (`animal_vision/core/`), GUI-free and independently
  tested:
  - Analytic CIE 1931 colour-matching function fit (Wyman, Sloan & Shirley 2013).
  - Planckian (blackbody, ~6504K) illuminant approximation for D65.
  - Govardovskii et al. (2000) visual pigment nomogram for generating a cone
    sensitivity curve from a single peak-wavelength parameter.
  - Smoothest-metamer reflectance reconstruction from sRGB pixels, with UV
    (sub-400nm) extrapolation deliberately held flat rather than invented.
  - A general N-cone (1-4) -> display RGB rendering rule used uniformly by every
    preset and by custom slider-driven vision models.
  - Fast quantize-unique-colours pipeline for interactive performance on full images.
- Nine built-in presets: human trichromat baseline, protanopia, deuteranopia,
  tritanopia, achromatopsia, dog, cat, honeybee, and a tetrachromatic bird (blue tit).
- PySide6 desktop GUI (`animal_vision/gui/`): preset picker, live cone-wavelength
  sliders with wavelength-coloured swatches, custom cone-count selector, before/after
  image panes, bundled sample images, Open/Save.
- Three synthetically-generated (license-free) bundled sample images: a colour wheel,
  a colour-checker grid, and a garden scene.
- Test suite: 31 core-engine unit tests + 8 headless GUI smoke tests (auto-skipped if
  PySide6/its native dependencies aren't available).
- Project documentation: README.md (usage), ARCHITECTURE.md (pipeline walkthrough +
  citations), this changelog.
