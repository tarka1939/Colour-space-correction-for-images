"""Estimate a plausible reflectance spectrum behind each sRGB pixel.

An ordinary photo only ever records three broad-band (R, G, B) samples of the light
reaching the camera - it throws away the rest of the spectrum, including anything in
the ultraviolet that several of this app's animal presets are sensitive to. To render
a cone-catch image for those presets we first need *some* plausible full spectrum
(300-700nm) behind each pixel colour.

We use the classic "smoothest metamer" approach: among all the (infinitely many)
reflectance spectra that would produce the same tristimulus values as the input pixel
under our reference illuminant, pick the smoothest one (minimum second-derivative
energy). This is a standard, well-behaved technique for spectral upsampling and,
importantly, it degrades gracefully in the part of the spectrum a camera never sees:
below ~400nm, where there are no constraints at all, the smoothness prior just
extrapolates flatly/gently from the nearest constrained (visible-light) region rather
than inventing sharp, arbitrary features.

This is an *illustrative* estimate, not a measurement. See ARCHITECTURE.md and the
README for the honesty caveat this implies for the UV-sensitive presets (honeybee,
bird tetrachromat).
"""

from __future__ import annotations

import numpy as np

from animal_vision.core.cmf import (
    D65_WHITE_XYZ,
    SRGB_TO_XYZ_D65,
    WAVELENGTH_STEP,
    WAVELENGTHS,
    cie_1931_xyz_cmf,
    planckian_illuminant,
)


def _roughness_matrix(n: int) -> np.ndarray:
    """Discrete second-difference roughness operator Q = D^T D (n x n).

    Penalises curvature, so the null space (unpenalised directions) is spanned by
    constant and linear ramps - i.e. the smoothness prior still allows a spectrum to
    rise or fall gently, it just discourages wiggles.
    """
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i] = 1.0
        d[i, i + 1] = -2.0
        d[i, i + 2] = 1.0
    return d.T @ d


class ReflectanceModel:
    """Precomputed linear operator mapping an sRGB pixel to an estimated reflectance spectrum."""

    def __init__(self, wavelengths: np.ndarray = WAVELENGTHS, illuminant_temp_k: float = 6504.0):
        self.wavelengths = wavelengths
        n = wavelengths.size

        self.illuminant = planckian_illuminant(wavelengths, illuminant_temp_k)
        xbar, ybar, zbar = cie_1931_xyz_cmf(wavelengths)
        self.cmf = np.stack([xbar, ybar, zbar], axis=0)  # (3, n)

        # A: (3, n) maps a reflectance spectrum to (X, Y, Z) under our illuminant.
        a_matrix = self.cmf * self.illuminant[np.newaxis, :] * WAVELENGTH_STEP

        # Solve "minimise (1/2) r^T Q r subject to A r = b" via its KKT system rather
        # than by inverting Q directly. Q (pure curvature penalty) is only positive
        # *semi*-definite - it has a 2D null space (constant and linear-ramp spectra
        # have zero curvature) - so naively inverting Q (even with a tiny ridge) blows
        # up along those directions and produces garbage. Stacking Q and the 3 linear
        # constraints into one augmented system is the standard, numerically
        # well-behaved way to solve this: the constraints pin down exactly the
        # directions Q leaves free.
        #   [Q   A^T] [r]    [0]
        #   [A   0  ] [mu] = [b]
        q = _roughness_matrix(n)
        kkt = np.zeros((n + 3, n + 3))
        kkt[:n, :n] = q
        kkt[:n, n:] = a_matrix.T
        kkt[n:, :n] = a_matrix
        kkt_inv = np.linalg.inv(kkt)
        self.reconstruction_matrix = kkt_inv[:n, n:]  # (n, 3) =: W, solves r = W @ b

        # Scale factors so that a pixel colorimetrically equal to the standard D65
        # white point (as computed by the standard sRGB->XYZ matrix) reconstructs to
        # exactly a flat, all-ones reflectance under *this* model's own illuminant/CMF
        # grid. Without this, "white in, white out" would silently fail whenever our
        # from-first-principles illuminant doesn't numerically match the standard D65
        # tables (it doesn't, by design; see planckian_illuminant()).
        model_white_xyz = a_matrix @ np.ones(n)
        self._white_scale = model_white_xyz / D65_WHITE_XYZ

    def reflectance_from_linear_rgb(self, linear_rgb: np.ndarray) -> np.ndarray:
        """linear-light sRGB array (..., 3) -> estimated reflectance spectra (..., n), clipped to [0, 1].

        Wavelengths below ~400nm carry essentially no constraint from the CMF
        integrals (the CIE curves are ~0 there), so the smoothest-spectrum solver is
        free to extrapolate whatever curvature trend it was on at the edge of the
        visible range - which can occasionally overshoot into unrealistically high or
        low "UV reflectance" for saturated colours. Since a photo genuinely contains
        zero information about real UV reflectance, we deliberately hold the curve
        flat below 400nm (repeating the reconstructed value at 400nm) rather than let
        the maths invent a trend. This is a conservative choice, not a corrected one:
        it avoids asserting UV detail we have no basis for.
        """
        xyz_std = linear_rgb @ SRGB_TO_XYZ_D65.T  # (..., 3)
        b = xyz_std * self._white_scale  # (..., 3), in this model's internal units
        reflectance = b @ self.reconstruction_matrix.T  # (..., n)
        reflectance = np.clip(reflectance, 0.0, 1.0)

        hold_idx = int(np.searchsorted(self.wavelengths, 400.0))
        if 0 < hold_idx < reflectance.shape[-1]:
            reflectance[..., :hold_idx] = reflectance[..., hold_idx : hold_idx + 1]
        return reflectance


_default_model: ReflectanceModel | None = None


def default_reflectance_model() -> ReflectanceModel:
    """Process-wide cached ReflectanceModel (expensive-ish to build; independent of any cone preset)."""
    global _default_model
    if _default_model is None:
        _default_model = ReflectanceModel()
    return _default_model
