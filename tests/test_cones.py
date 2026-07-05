import numpy as np

from animal_vision.core.cmf import WAVELENGTHS
from animal_vision.core.cones import cone_sensitivity_matrix, govardovskii_template


def test_template_peaks_at_lambda_max():
    for lambda_max in (350.0, 440.0, 530.0, 560.0, 620.0):
        wl = np.arange(300, 701, 1.0)
        curve = govardovskii_template(wl, lambda_max)
        peak_wl = wl[np.argmax(curve)]
        # The alpha-band peak should land within a couple nm of lambda_max at 1nm resolution.
        assert abs(peak_wl - lambda_max) <= 2.0
        assert np.isclose(curve.max(), 1.0)


def test_template_is_bounded_and_finite():
    curve = govardovskii_template(WAVELENGTHS, 500.0)
    assert np.all(np.isfinite(curve))
    assert np.all(curve >= 0.0)
    assert np.all(curve <= 1.0 + 1e-9)


def test_cone_sensitivity_matrix_shape():
    peaks = [420.0, 530.0, 560.0]
    matrix = cone_sensitivity_matrix(peaks, WAVELENGTHS)
    assert matrix.shape == (WAVELENGTHS.size, len(peaks))
    for i, lm in enumerate(peaks):
        peak_wl = WAVELENGTHS[np.argmax(matrix[:, i])]
        assert abs(peak_wl - lm) <= WAVELENGTHS[1] - WAVELENGTHS[0] + 1
