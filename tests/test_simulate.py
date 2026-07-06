import numpy as np
import pytest

from animal_vision.core.presets import PRESETS
from animal_vision.core.simulate import VisionModel, simulate_image


@pytest.mark.parametrize("preset_key", list(PRESETS.keys()))
def test_white_and_gray_and_black_are_preserved(preset_key):
    # The display-mapping fit enforces this as an exact linear constraint (every
    # output channel's cone-catch weights sum to 1), not just an approximate
    # coincidence, so we can check it tightly rather than with a loose tolerance.
    peaks = list(PRESETS[preset_key].cone_peaks_nm)
    model = VisionModel(peaks)
    img = np.array([[[255, 255, 255], [128, 128, 128], [64, 64, 64], [0, 0, 0]]], dtype=np.uint8)
    out = model.simulate_srgb_image(img, quantize_bits=None, auto_exposure=False)
    assert np.allclose(out[0, 0], 255, atol=1)
    assert np.allclose(out[0, 1], 128, atol=1)
    assert np.allclose(out[0, 2], 64, atol=1)
    assert np.allclose(out[0, 3], 0, atol=1)


@pytest.mark.parametrize("num_cones", [1, 2, 3, 4])
def test_output_channel_count_and_dtype(num_cones):
    peaks = list(np.linspace(400, 600, num_cones))
    model = VisionModel(peaks)
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[:, :, 0] = 200
    out = model.simulate_srgb_image(img, quantize_bits=None)
    assert out.shape == (4, 4, 3)
    assert out.dtype == np.uint8


def test_quantized_matches_full_precision_closely():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    model = VisionModel([371.0, 448.0, 502.0, 563.0])
    full = model.simulate_srgb_image(img, quantize_bits=None)
    quantized = model.simulate_srgb_image(img, quantize_bits=6)
    diff = np.abs(full.astype(int) - quantized.astype(int))
    assert diff.mean() < 3.0
    assert diff.max() < 20


def test_alpha_channel_is_preserved():
    model = VisionModel([420.0, 530.0, 560.0])
    img = np.zeros((3, 3, 4), dtype=np.uint8)
    img[..., 3] = 200
    out = model.simulate_srgb_image(img)
    assert out.shape == (3, 3, 4)
    assert np.all(out[..., 3] == 200)


def test_simulate_image_convenience_function():
    img = np.full((5, 5, 3), 100, dtype=np.uint8)
    out = simulate_image(img, [420.0, 530.0, 560.0])
    assert out.shape == img.shape


def test_rejects_empty_cone_list():
    with pytest.raises(ValueError):
        VisionModel([])


def test_human_baseline_is_an_exact_passthrough():
    # The human trichromat preset is meant to represent "the photo, unmodified" - it
    # should not pick up any drift from the approximate reflectance/cone-catch
    # pipeline that every other preset legitimately goes through.
    model = VisionModel(list(PRESETS["human_trichromat"].cone_peaks_nm))
    assert model.is_human_baseline is True

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(15, 15, 3), dtype=np.uint8)
    out = model.simulate_srgb_image(img, quantize_bits=6)
    assert np.array_equal(out, img)

    out_unquantized = model.simulate_srgb_image(img, quantize_bits=None)
    assert np.array_equal(out_unquantized, img)


def test_slightly_off_baseline_is_not_treated_as_identity():
    # A custom model that happens to be *close* to the human baseline should still
    # run through the real pipeline, not silently snap to passthrough.
    model = VisionModel([425.0, 530.0, 560.0])
    assert model.is_human_baseline is False


def test_non_baseline_presets_are_not_flagged_as_baseline():
    for key, preset in PRESETS.items():
        if key == "human_trichromat":
            continue
        model = VisionModel(list(preset.cone_peaks_nm))
        assert model.is_human_baseline is False, key


def test_small_cone_shift_produces_a_small_colour_change():
    # Regression test for a real bug: nudging one cone by a single nanometre away
    # from the human baseline used to produce a dramatic, discontinuous colour jump
    # (the display-mapping fit didn't exist yet; a crude "sort cones, assign to
    # R/G/B" heuristic did, and it wasn't actually a good approximation of normal
    # colour vision for anything but grey). One nanometre should barely matter.
    # (Threshold is looser than "barely matter" might suggest: a small ridge penalty
    # is deliberately traded in here to bound the display-weight fit's gain - see
    # `_fit_display_weights` - which costs a little accuracy near the baseline. Still
    # two orders of magnitude smaller than the original bug's jump.)
    baseline = VisionModel([420.0, 530.0, 560.0])
    nudged = VisionModel([420.0, 531.0, 560.0])

    from animal_vision.core.cmf import srgb_to_linear

    saturated_colours = [[70, 120, 40], [160, 90, 180], [230, 140, 60], [40, 60, 200]]
    for srgb in saturated_colours:
        linear = srgb_to_linear(np.array(srgb) / 255.0)
        out_baseline = baseline.simulate_linear_rgb(linear, auto_exposure=False)
        out_nudged = nudged.simulate_linear_rgb(linear, auto_exposure=False)
        assert np.abs(out_baseline - out_nudged).max() < 0.2, srgb


def test_display_mapping_is_a_good_reconstruction_near_the_human_baseline():
    # Bypass the is_human_baseline shortcut (by nudging 1nm) to check the *general*
    # pipeline's own accuracy is reasonable near the baseline, independent of the
    # exact-passthrough special case. The small ridge in `_fit_display_weights` (added
    # to bound gain for near-degenerate custom cone sets - see
    # `test_near_degenerate_custom_cones_do_not_blow_up_display_weights`) costs a
    # little accuracy here versus a pure least-squares fit, so this tolerance is a
    # bit looser than "as accurate as possible", not "as accurate as we can measure".
    model = VisionModel([420.0, 530.0, 561.0])
    rng = np.random.default_rng(3)
    colours = rng.random((100, 3))
    catches = model.cone_catches_from_linear_rgb(colours)
    reconstructed = model.display_linear_rgb_from_catches(catches)
    error = np.abs(reconstructed - colours)
    assert error.mean() < 0.08


def test_near_degenerate_custom_cones_do_not_blow_up_display_weights():
    # Regression test for the root cause of the colour-wheel banding bug: a custom
    # cone set with two peaks very close together (easy to create by dragging two
    # spectrum-bar pins near each other) makes the cone-catch Gram matrix almost
    # singular. An unregularised least-squares fit "solves" this with huge opposite-
    # signed coefficients (measured up to ~300x gain for peaks 5nm apart), which
    # amplifies any small per-pixel noise (quantisation, floating-point clipping)
    # into visible banding. The ridge in `_fit_display_weights` should keep this
    # bounded to roughly the same order of magnitude as an ordinary, well-separated
    # cone set (~7x), regardless of how close together the pins are dragged.
    near_degenerate = VisionModel([420.0, 545.0, 555.0, 560.0])
    assert np.abs(near_degenerate._display_weights).max() < 20.0


def test_human_baseline_has_no_novelty_signal():
    # Nothing to compare the human baseline against itself, so its novelty signal
    # (and overlay) should be a flat, uninformative zero/neutral-grey - never a
    # spurious "look, a difference!" for the one preset that's supposed to be the
    # fixed reference point.
    model = VisionModel(list(PRESETS["human_trichromat"].cone_peaks_nm))
    signal = model.novelty_signal_from_linear_rgb(np.random.default_rng(0).random((10, 3)))
    assert np.allclose(signal, 0.0)

    img = np.random.default_rng(0).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    overlay = model.simulate_novelty_overlay_srgb_image(img)
    assert np.all(overlay == 128)


def test_bird_tetrachromat_novelty_signal_is_small_but_present():
    # This is the honest answer to "how different does the 4th cone's own
    # contribution actually look": mostly predictable from an ordinary human
    # trichromat, but not perfectly - see the module docstring and
    # `novelty_signal_from_linear_rgb`'s docstring for why. A near-zero residual
    # everywhere would mean the fit is (bug-ily) collapsing to nothing; an enormous
    # one would mean the calibration/regression is broken.
    model = VisionModel([371.0, 448.0, 502.0, 563.0])
    colours = np.random.default_rng(1).random((300, 3))
    signal = model.novelty_signal_from_linear_rgb(colours)
    assert signal.shape == (300, 4)
    assert 0.2 < signal.std() < 5.0


def test_novelty_overlay_image_is_valid_and_varies():
    model = VisionModel([371.0, 448.0, 502.0, 563.0])
    img = np.random.default_rng(2).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    overlay = model.simulate_novelty_overlay_srgb_image(img, quantize_bits=None)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8
    assert overlay.std() > 0  # not a flat image for a genuinely varied input

    quantized = model.simulate_novelty_overlay_srgb_image(img, quantize_bits=6)
    assert np.abs(overlay.astype(int) - quantized.astype(int)).mean() < 5.0


def test_maximize_spread_display_mode_rejects_unknown_values():
    with pytest.raises(ValueError):
        VisionModel([420.0, 530.0, 560.0], display_mode="not_a_real_mode")


def test_maximize_spread_mode_is_never_treated_as_baseline_passthrough():
    # Even for the human preset's own cone peaks, asking for "maximize spread"
    # explicitly opts out of the pixel-perfect passthrough - the whole point of this
    # mode is to show something other than the original photo.
    model = VisionModel(list(PRESETS["human_trichromat"].cone_peaks_nm), display_mode="maximize_spread")
    assert model.is_human_baseline is False

    img = np.random.default_rng(4).integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    out = model.simulate_srgb_image(img, quantize_bits=None)
    assert not np.array_equal(out, img)


@pytest.mark.parametrize("num_cones", [1, 2, 3, 4])
def test_maximize_spread_mode_handles_every_cone_count(num_cones):
    peaks = list(np.linspace(400, 600, num_cones))
    model = VisionModel(peaks, display_mode="maximize_spread")
    img = np.random.default_rng(5).integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    out = model.simulate_srgb_image(img, quantize_bits=None)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    if num_cones == 1:
        # A single meaningful axis should render as true grayscale (R == G == B),
        # not an arbitrary tint on just one channel.
        assert np.array_equal(out[..., 0], out[..., 1])
        assert np.array_equal(out[..., 1], out[..., 2])


def test_contrast_stretch_and_saturation_boost_change_output():
    model = VisionModel([371.0, 448.0, 502.0, 563.0])
    img = np.random.default_rng(6).integers(0, 256, size=(10, 10, 3), dtype=np.uint8)
    plain = model.simulate_srgb_image(img, quantize_bits=None)
    boosted = model.simulate_srgb_image(img, quantize_bits=None, contrast_stretch=True, saturation_boost=2.0)
    assert not np.array_equal(plain, boosted)


def test_contrast_and_saturation_flags_do_not_affect_human_baseline_passthrough():
    # The baseline's whole point is "the original photo, unmodified" - cosmetic
    # post-processing flags should not sneak in and break that guarantee.
    model = VisionModel(list(PRESETS["human_trichromat"].cone_peaks_nm))
    img = np.random.default_rng(6).integers(0, 256, size=(10, 10, 3), dtype=np.uint8)
    out = model.simulate_srgb_image(img, contrast_stretch=True, saturation_boost=3.0)
    assert np.array_equal(out, img)


def test_simulate_image_convenience_function_accepts_new_options():
    img = np.full((5, 5, 3), 100, dtype=np.uint8)
    out = simulate_image(
        img,
        [371.0, 448.0, 502.0, 563.0],
        contrast_stretch=True,
        saturation_boost=1.5,
        display_mode="maximize_spread",
    )
    assert out.shape == img.shape


def test_colour_wheel_like_gradient_does_not_band_under_preview_quantisation():
    # Regression test for the reported bug: "there are now clear lines in what used
    # to be a gradient". A smooth radial hue gradient (a simplified stand-in for the
    # bundled colour_wheel.png sample) rendered at the GUI's live-preview quantisation
    # level should stay smooth - adjacent pixels along the gradient should never jump
    # by more than a small amount, even though the underlying colours are fully
    # saturated (the worst case for the display-mapping fit's gain).
    size = 128
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) - size / 2
    angle = np.arctan2(yy, xx)
    hue = angle / (2 * np.pi) + 0.5
    import colorsys

    img = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        for j in range(size):
            r, g, b = colorsys.hsv_to_rgb(hue[i, j], 1.0, 1.0)
            img[i, j] = [int(r * 255), int(g * 255), int(b * 255)]

    model = VisionModel([420.0, 531.0, 560.0])  # 1nm off baseline - exercises the real pipeline
    out = model.simulate_srgb_image(img, quantize_bits=6, auto_exposure=False)

    # Sample a horizontal line offset from the centre (not through it), so the hue
    # angle sweeps continuously without crossing its own wraparound seam (a real,
    # expected hard edge in a hue wheel, not banding) - and stay within the
    # inscribed circle so every sampled pixel is part of the actual gradient.
    y = size // 2 - size // 3
    half_width = ((size // 2) ** 2 - (size // 2 - y) ** 2) ** 0.5 - 4
    x_lo, x_hi = int(size // 2 - half_width), int(size // 2 + half_width)
    row = out[y, x_lo:x_hi].astype(int)
    step_diffs = np.abs(np.diff(row, axis=0))
    assert step_diffs.max() < 40, "large single-step jump suggests visible banding"
