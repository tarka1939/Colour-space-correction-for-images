"""Photoreceptor (visual pigment) spectral sensitivity curves.

Uses the Govardovskii et al. (2000) "visual pigment template" (A1/rhodopsin
nomogram), which describes the normalised absorbance spectrum of a visual
pigment as a function of a single free parameter: its peak wavelength
(lambda-max). This lets the app generate a plausible sensitivity curve for
*any* cone peak the user dials in with a slider, not just the handful of
species that have been fully characterised in the literature.

Reference
---------
Govardovskii, V. I., Fyhrquist, N., Reuter, T., Kuzmin, D. G., & Donner, K. (2000).
"In search of the visual pigment template." Visual Neuroscience, 17, 509-528.

The exact constants below were cross-checked against the open-source implementation
in the `pavo` R package (`sensmodel()`, R/sensmodel.R), which is widely used in the
visual-ecology literature and itself cites Govardovskii et al. (2000) directly.
"""

from __future__ import annotations

import numpy as np

from animal_vision.core.cmf import WAVELENGTHS


def govardovskii_template(
    wavelengths: np.ndarray,
    lambda_max: float,
    include_beta_band: bool = True,
) -> np.ndarray:
    """Normalised (peak = 1.0) visual pigment absorbance spectrum for a given lambda-max.

    Parameters
    ----------
    wavelengths:
        Wavelengths (nm) at which to evaluate the curve.
    lambda_max:
        Peak sensitivity wavelength (nm) of the visual pigment.
    include_beta_band:
        Whether to include the secondary "beta band" absorbance bump in the
        near-UV/violet (present in real visual pigments, Govardovskii et al. 2000).
    """
    wl = np.asarray(wavelengths, dtype=np.float64)
    lm = float(lambda_max)

    x = lm / wl
    a = 0.8795 + 0.0459 * np.exp(-((lm - 300.0) ** 2) / 11940.0)

    alpha_band = 1.0 / (
        np.exp(69.7 * (a - x)) + np.exp(28.0 * (0.922 - x)) + np.exp(-14.9 * (1.104 - x)) + 0.674
    )

    spectrum = alpha_band
    if include_beta_band:
        beta_lambda_max = 189.0 + 0.315 * lm
        beta_width = -40.5 + 0.195 * lm
        beta_band = 0.26 * np.exp(-(((wl - beta_lambda_max) / beta_width) ** 2))
        spectrum = spectrum + beta_band

    peak = np.max(spectrum)
    if peak <= 0:
        return np.zeros_like(spectrum)
    return spectrum / peak


def cone_sensitivity_matrix(lambda_maxes: list[float], wavelengths: np.ndarray = WAVELENGTHS) -> np.ndarray:
    """Stack of normalised sensitivity curves, one column per requested cone.

    Returns an array of shape (len(wavelengths), len(lambda_maxes)).
    """
    columns = [govardovskii_template(wavelengths, lm) for lm in lambda_maxes]
    return np.stack(columns, axis=1)
