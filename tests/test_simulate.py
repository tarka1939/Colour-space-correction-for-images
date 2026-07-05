import numpy as np
import pytest

from animal_vision.core.presets import PRESETS
from animal_vision.core.simulate import VisionModel, simulate_image


@pytest.mark.parametrize("preset_key", list(PRESETS.keys()))
def test_white_and_gray_and_black_are_preserved(preset_key):
    peaks = list(PRESETS[preset_key].cone_peaks_nm)
    model = VisionModel(peaks)
    img = np.array([[[255, 255, 255], [128, 128, 128], [0, 0, 0]]], dtype=np.uint8)
    out = model.simulate_srgb_image(img, quantize_bits=None)
    assert np.allclose(out[0, 0], 255, atol=2)
    assert np.allclose(out[0, 1], 128, atol=4)
    assert np.allclose(out[0, 2], 0, atol=2)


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
