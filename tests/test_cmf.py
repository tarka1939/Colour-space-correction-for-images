import numpy as np

from animal_vision.core.cmf import (
    WAVELENGTHS,
    cie_1931_xyz_cmf,
    linear_to_srgb,
    planckian_illuminant,
    srgb_to_linear,
)


def test_cmf_peaks_are_roughly_in_the_right_place():
    xbar, ybar, zbar = cie_1931_xyz_cmf(WAVELENGTHS)
    assert 590 <= WAVELENGTHS[np.argmax(xbar)] <= 610  # x-bar's dominant (red) lobe
    assert 545 <= WAVELENGTHS[np.argmax(ybar)] <= 565  # y-bar peaks near 555nm (luminosity)
    assert 435 <= WAVELENGTHS[np.argmax(zbar)] <= 455  # z-bar peaks near 445nm
    assert np.all(xbar >= -0.1) and np.all(ybar >= 0) and np.all(zbar >= 0)


def test_planckian_illuminant_is_positive_and_normalised():
    illum = planckian_illuminant(WAVELENGTHS)
    assert np.all(illum > 0)
    assert np.isclose(illum.max(), 1.0)


def test_srgb_linear_roundtrip():
    srgb = np.linspace(0, 1, 25)
    roundtrip = linear_to_srgb(srgb_to_linear(srgb))
    assert np.allclose(srgb, roundtrip, atol=1e-6)


def test_srgb_to_linear_known_points():
    # Pure black and white are fixed points of the sRGB transfer function.
    assert np.isclose(srgb_to_linear(np.array(0.0)), 0.0)
    assert np.isclose(srgb_to_linear(np.array(1.0)), 1.0)
    # Middle gray (0.5 sRGB) should linearise to roughly 0.214 (well-known sRGB fact).
    assert np.isclose(srgb_to_linear(np.array(0.5)), 0.214, atol=0.01)
