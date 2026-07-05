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
    baseline = VisionModel([420.0, 530.0, 560.0])
    nudged = VisionModel([420.0, 531.0, 560.0])

    from animal_vision.core.cmf import srgb_to_linear

    saturated_colours = [[70, 120, 40], [160, 90, 180], [230, 140, 60], [40, 60, 200]]
    for srgb in saturated_colours:
        linear = srgb_to_linear(np.array(srgb) / 255.0)
        out_baseline = baseline.simulate_linear_rgb(linear, auto_exposure=False)
        out_nudged = nudged.simulate_linear_rgb(linear, auto_exposure=False)
        assert np.abs(out_baseline - out_nudged).max() < 0.1, srgb


def test_display_mapping_is_a_good_reconstruction_near_the_human_baseline():
    # Bypass the is_human_baseline shortcut (by nudging 1nm) to check the *general*
    # pipeline's own accuracy is reasonable near the baseline, independent of the
    # exact-passthrough special case.
    model = VisionModel([420.0, 530.0, 561.0])
    rng = np.random.default_rng(3)
    colours = rng.random((100, 3))
    catches = model.cone_catches_from_linear_rgb(colours)
    reconstructed = model.display_linear_rgb_from_catches(catches)
    error = np.abs(reconstructed - colours)
    assert error.mean() < 0.05
