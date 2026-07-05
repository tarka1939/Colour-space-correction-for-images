# Changelog

All notable changes to this project are recorded here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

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
