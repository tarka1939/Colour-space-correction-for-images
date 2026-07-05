"""CIE colour-matching functions, a daylight-like illuminant, and sRGB <-> XYZ helpers.

Everything here is expressed as closed-form analytic approximations rather than large
tabulated data files, so the whole module is self-contained and easy to audit.

References
----------
- Wyman, C., Sloan, P-P., & Shirley, P. (2013). "Simple Analytic Approximations to the
  CIE XYZ Color Matching Functions." Journal of Computer Graphics Techniques, 2(2).
  We use their multi-lobe piecewise-Gaussian fit to the CIE 1931 2-degree standard
  observer (their Equation 4 / Listing 1).
- IEC 61966-2-1 (sRGB) for the standard linear-sRGB <-> XYZ (D65) matrices and the
  sRGB opto-electronic transfer function.
"""

from __future__ import annotations

import numpy as np

# Wavelength grid used throughout the whole pipeline (nm).
# 300-700nm covers the near-UV through deep-red range relevant to the animal cone
# presets bundled with this app (honeybee UV receptors down to ~344nm, human/avian
# long-wave cones up to ~565nm), at a resolution fine enough for smooth curves.
WAVELENGTH_MIN = 300
WAVELENGTH_MAX = 700
WAVELENGTH_STEP = 5
WAVELENGTHS = np.arange(WAVELENGTH_MIN, WAVELENGTH_MAX + 1, WAVELENGTH_STEP, dtype=np.float64)
N_WAVELENGTHS = WAVELENGTHS.size


def cie_1931_xyz_cmf(wavelengths: np.ndarray = WAVELENGTHS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIE 1931 2-degree standard observer color-matching functions (analytic fit).

    Multi-lobe piecewise-Gaussian fit from Wyman, Sloan & Shirley (2013), Eq. 4.
    Accurate to within ~2e-4 mean squared error of the tabulated 1nm CIE data.
    """
    wl = np.asarray(wavelengths, dtype=np.float64)

    def _piece(w, mu, sigma_lo, sigma_hi):
        sigma = np.where(w < mu, sigma_lo, sigma_hi)
        t = (w - mu) * sigma
        return np.exp(-0.5 * t * t)

    xbar = (
        0.362 * _piece(wl, 442.0, 0.0624, 0.0374)
        + 1.056 * _piece(wl, 599.8, 0.0264, 0.0323)
        - 0.065 * _piece(wl, 501.1, 0.0490, 0.0382)
    )
    ybar = 0.821 * _piece(wl, 568.8, 0.0213, 0.0247) + 0.286 * _piece(wl, 530.9, 0.0613, 0.0322)
    zbar = 1.217 * _piece(wl, 437.0, 0.0845, 0.0278) + 0.681 * _piece(wl, 459.0, 0.0385, 0.0725)

    return xbar, ybar, zbar


def planckian_illuminant(wavelengths: np.ndarray = WAVELENGTHS, temperature_k: float = 6504.0) -> np.ndarray:
    """Relative spectral power distribution of a Planckian (blackbody) radiator.

    D65 (the standard daylight illuminant, correlated colour temperature ~6504K) is
    not a pure blackbody, but its overall shape across our modest 300-700nm range is
    close enough to one for this app's purposes. We use the exact Planck's law instead
    of a hand-transcribed D65 table so the illuminant is reproducible from first
    principles and free of transcription errors. The result is only used in relative
    (normalised-to-white) form, which further reduces sensitivity to this choice.

    See ARCHITECTURE.md for a discussion of this approximation and its limits
    (notably: it says nothing new about *real* UV reflectance, which an ordinary
    sRGB photo never captured in the first place).
    """
    wl_m = np.asarray(wavelengths, dtype=np.float64) * 1e-9  # nm -> m
    h = 6.62607015e-34  # Planck constant, J*s
    c = 2.99792458e8  # speed of light, m/s
    kb = 1.380649e-23  # Boltzmann constant, J/K

    spectral_radiance = (2 * h * c**2) / (wl_m**5 * (np.exp((h * c) / (wl_m * kb * temperature_k)) - 1))
    return spectral_radiance / np.max(spectral_radiance)


# --- sRGB <-> linear RGB <-> XYZ -------------------------------------------------

# Standard linear-sRGB -> XYZ matrix (D65 white point), IEC 61966-2-1.
SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
XYZ_TO_SRGB_D65 = np.linalg.inv(SRGB_TO_XYZ_D65)

# CIE standard illuminant D65 white point (2-degree observer), Y normalised to 1.0.
D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883])


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB (0-1, gamma-encoded) -> linear-light RGB (0-1)."""
    srgb = np.asarray(srgb, dtype=np.float64)
    a = 0.055
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + a) / (1 + a)) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear-light RGB (0-1, may be clipped by caller) -> sRGB (0-1, gamma-encoded)."""
    linear = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    a = 0.055
    return np.where(linear <= 0.0031308, linear * 12.92, (1 + a) * np.power(linear, 1 / 2.4) - a)
