# Changelog

All notable changes to this project are recorded here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased] - 2026-07-06

### Documentation

- Added ARCHITECTURE.md section 4b, answering "could this simulate UV/infrared
  vision?": UV and near-IR cone vision are the same reflected-light physics already
  used for the honeybee preset, and extending the wavelength range (plus optionally
  accepting real UV/IR photographs as extra input channels, instead of only ever
  extrapolating from visible RGB) is a legitimate future upgrade - see the new
  "Known limitations / possible future work" bullets. By contrast, thermal/pit-organ
  "infrared vision" (pit vipers, vampire bats) senses emitted heat, not reflected
  light, and can't be simulated from an ordinary colour photo at all without
  fabricating a temperature from pixel colour; it would need real thermal-camera
  input and a distinct, unrelated false-colour-by-temperature feature.

### Added

- **Three independent, togglable ways to make a vision system's simulated output
  easier to read**, motivated by a simple observation: a tetrachromat's 4th cone
  turns out to be ~99% predictable from an ordinary human trichromat's 3 catches on
  this app's own calibration grid, so the default "faithful colour" display fit
  (which optimises to reconstruct the *original* photo) tends to make that extra
  cone's influence nearly invisible rather than visible. None of these invent visual
  information a photo doesn't contain - see each one's docstring in
  `core/simulate.py` for the honest caveats.
  - **Display mode: "Maximize contrast"** (`VisionModel(..., display_mode="maximize_spread")`) -
    an alternate display-weight fit (`_fit_pca_display_weights`) that spreads out a
    cone set's *own* response variance instead of trying to reconstruct the original
    photo's colours. A GUI dropdown next to "Faithful colour".
  - **Cone-novelty overlay** (`VisionModel.novelty_signal_from_linear_rgb` /
    `simulate_novelty_overlay_srgb_image`) - isolates and exaggerates (±2.5σ,
    amber/violet false-colour heatmap) the part of a cone set's response that a
    standard human trichromat's 3 cones can't already predict, via a small
    per-model regression fit against a fixed human-trichromat reference. The closest
    thing to "what does the extra/shifted cone actually contribute" this pipeline
    can honestly compute. A GUI checkbox swaps the "Simulated" pane to this view.
  - **Independent per-channel contrast stretch / saturation boost**
    (`stretch_contrast_per_channel`, `boost_saturation`) - cheap, general-purpose
    post-processing (a GUI checkbox + slider) that makes whatever colour variation
    is already present in the displayed image easier to see. Unlike the existing
    shared-gain `_auto_exposure`, the per-channel stretch can also reveal subtle
    tints, not just overall dimness.
  - All three are off by default and composable with each other; the human-baseline
    passthrough is unaffected by the contrast/saturation flags, and explicitly opts
    out of its own passthrough when "Maximize contrast" is selected (since showing
    something other than the unmodified photo is the whole point of that mode).
  - See ARCHITECTURE.md section 7b for the full write-up, including the honest
    caveat on what the novelty overlay's residual signal does and doesn't represent.
- **Numeric cone-peak entry** (`ConePeakSpinRow`): a row of spin boxes next to the
  spectrum bar for typing an exact wavelength per cone (e.g. to match a citation
  precisely) rather than only ever eyeballing a drag. Kept in sync with the
  draggable pins in both directions - editing either one updates the other and marks
  the model "custom" the same way dragging a pin already did.
- GUI smoke tests for all of the above: the display-mode dropdown, the novelty
  overlay's pane-title/legend toggle, the saturation slider's label, and the
  spin-row/spectrum-bar two-way sync (including resizing when the cone count
  changes).

### Fixed

- **Visible banding ("clear lines in what used to be a gradient") on smooth,
  saturated gradients** (most obvious on the bundled `color_wheel.png` sample).
  Root cause turned out to be two separate things stacked on top of each other:
  1. The GUI's live-preview render used `quantize_bits=5` (32 colour levels per
     channel) to stay fast while dragging a pin. That's coarse enough to visibly
     posterize a smooth gradient on its own, independent of anything in the
     colour-science pipeline. Raised to `quantize_bits=6` (64 levels - the same
     precision `simulate_srgb_image`'s own docstring already called "visually
     indistinguishable from full precision"), which measured at ~85ms for a
     480px preview - still comfortably inside the 80ms drag-debounce window, so
     interactivity is unaffected. See `PREVIEW_QUANTIZE_BITS` in `main_window.py`.
  2. Separately (and this was the previous entry's ridge fix, revisited): the
     `_fit_display_weights` least-squares fit can have very high gain for
     near-degenerate cone sets - not just the mild ~7x measured near the human
     baseline, but up to ~300x for a *user-dragged* custom cone set with two
     pins only a few nm apart. That gain amplifies any small per-pixel
     numerical noise into visible artefacts, and was the previous fix's actual
     justification. The ridge strength has been reduced from `0.01` to `0.001`
     now that (1) is handling the reported bug directly: `0.01` was strong
     enough to also fix the banding by itself, but overshot and reintroduced a
     large chunk of the *other* bug this session started with (1nm cone nudge
     causing a visible colour shift - garden-scene mean diff was 16.29/255 at
     ridge `0.01`, now 8.25/255 at `0.001`, both down from an unbounded fit's
     4.95/255-but-latently-explosive baseline). The smaller ridge still bounds
     the near-degenerate case to a sane ~7x instead of ~300x.
  See `test_simulate.py::test_near_degenerate_custom_cones_do_not_blow_up_display_weights`
  and `test_colour_wheel_like_gradient_does_not_band_under_preview_quantisation`,
  and ARCHITECTURE.md section 6c.
- **Cone catches -> display RGB was producing large, discontinuous colour errors,
  not just "approximation noise".** The original rule (sort cones by wavelength,
  assign the extremes to R/G, average the rest into Blue) looked fine on
  white/gray/black but was badly wrong on ordinary saturated colour, because human
  L and M cone sensitivities overlap heavily and reading them off as separate R/G
  channels destroys most real red-green contrast. In practice a **1nm** nudge to a
  single cone could flip the image between "looks normal" and "dramatically
  discoloured". Replaced with `_fit_display_weights`: a per-model least-squares fit
  of the best linear cone-catches -> RGB map over a calibration grid spanning the RGB
  cube, constrained so grey/white/black are always reproduced exactly. This varies
  continuously with cone peak wavelength (no more cliff edges) and is a
  substantially better reconstruction of true colour for human-like cone sets. See
  ARCHITECTURE.md section 6 and `test_simulate.py::test_small_cone_shift_produces_a_small_colour_change`.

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
