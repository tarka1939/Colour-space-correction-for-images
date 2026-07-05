import numpy as np

from animal_vision.core.cmf import srgb_to_linear
from animal_vision.core.spectral import ReflectanceModel


def test_white_reconstructs_to_flat_reflectance():
    model = ReflectanceModel()
    linear_white = srgb_to_linear(np.array([1.0, 1.0, 1.0]))
    reflectance = model.reflectance_from_linear_rgb(linear_white)
    assert np.allclose(reflectance, 1.0, atol=1e-3)


def test_black_reconstructs_to_zero_reflectance():
    model = ReflectanceModel()
    reflectance = model.reflectance_from_linear_rgb(np.array([0.0, 0.0, 0.0]))
    assert np.allclose(reflectance, 0.0, atol=1e-6)


def test_gray_reconstructs_to_flat_midtone_reflectance():
    model = ReflectanceModel()
    linear_gray = srgb_to_linear(np.array([0.5, 0.5, 0.5]))
    reflectance = model.reflectance_from_linear_rgb(linear_gray)
    # A neutral colour should reconstruct to an (approximately) flat spectrum, not
    # some oddly-shaped one, since a flat spectrum is exactly the smoothest metamer
    # for any neutral colour.
    assert reflectance.std() < 0.02
    assert np.isclose(reflectance.mean(), linear_gray[0], atol=0.05)


def test_reflectance_is_bounded():
    model = ReflectanceModel()
    rng = np.random.default_rng(1)
    samples = rng.random((50, 3))
    reflectance = model.reflectance_from_linear_rgb(samples)
    assert reflectance.min() >= 0.0
    assert reflectance.max() <= 1.0


def test_sub_400nm_is_held_flat():
    model = ReflectanceModel()
    linear_red = srgb_to_linear(np.array([1.0, 0.0, 0.0]))
    reflectance = model.reflectance_from_linear_rgb(linear_red)
    idx_400 = int(np.searchsorted(model.wavelengths, 400.0))
    assert np.allclose(reflectance[:idx_400], reflectance[idx_400])
