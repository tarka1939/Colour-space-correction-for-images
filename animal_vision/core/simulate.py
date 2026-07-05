"""Turn a set of cone peak wavelengths into a full image-simulation pipeline.

Pipeline overview (see ARCHITECTURE.md for the full write-up):

    sRGB image
        -> linear-light RGB
        -> estimated reflectance spectrum per pixel   (spectral.ReflectanceModel)
        -> cone quantum catches per cone type          (Govardovskii sensitivity x illuminant)
        -> white-normalised catches (von Kries-style)
        -> display linear RGB                          (regression-fit N-cone -> RGB map, below)
        -> auto-exposure -> sRGB image

The "N-cone -> RGB" display step is a per-VisionModel-instance linear map, fit (once,
at construction time) by ordinary least squares against a calibration set spanning the
RGB cube: "of all linear maps from this particular set of cone catches to RGB, which
one best reproduces true colour, on average, across a wide spread of colours?" This
replaces an earlier, much cruder rule ("sort cones by wavelength, assign the extremes
to R/G, average the rest into B") that looked fine on white/gray/black but produced
large, discontinuous colour errors on ordinary saturated colours - because human L and
M cone sensitivities overlap heavily, and naively reading them off as separate R/G
channels destroys most of the real red-green contrast instead of reconstructing it.
The regression-fit map is a *far* better approximation of normal colour for cone sets
close to the human baseline, and degrades continuously (no cliff edges) as cone peaks
move away from it - see `_fit_display_weights` and ARCHITECTURE.md section 6.
"""

from __future__ import annotations

import numpy as np

from animal_vision.core.cmf import N_WAVELENGTHS, WAVELENGTH_STEP, WAVELENGTHS, linear_to_srgb, srgb_to_linear
from animal_vision.core.cones import cone_sensitivity_matrix
from animal_vision.core.presets import PRESETS
from animal_vision.core.spectral import ReflectanceModel, default_reflectance_model

# The "human_trichromat" preset is meant to represent a normal human's view - i.e. the
# photo exactly as it already is, since an sRGB photo is defined relative to human
# colour vision in the first place. Everything else in this module is an approximate
# reconstruction (Govardovskii-fitted cone curves, an estimated reflectance spectrum,
# a heuristic display mapping) that is deliberately good-but-not-perfect for *other*
# cone sets. Running the human baseline through that same lossy pipeline would show
# spurious drift purely from those approximations, which is misleading for the one
# case that is supposed to be the fixed reference point everything else is compared
# against. So VisionModel special-cases it: when the requested cone peaks match this
# baseline, skip the pipeline entirely and pass the image through unchanged.
_HUMAN_BASELINE_PEAKS_NM = tuple(sorted(PRESETS["human_trichromat"].cone_peaks_nm))
_BASELINE_TOLERANCE_NM = 0.5


def _matches_human_baseline(sorted_cone_peaks_nm: list[float]) -> bool:
    if len(sorted_cone_peaks_nm) != len(_HUMAN_BASELINE_PEAKS_NM):
        return False
    return all(
        abs(a - b) <= _BASELINE_TOLERANCE_NM for a, b in zip(sorted_cone_peaks_nm, _HUMAN_BASELINE_PEAKS_NM)
    )


# Calibration set used to fit each VisionModel's cone-catches -> display-RGB map.
# A uniform grid over the linear RGB cube (rather than e.g. only primaries/gray) so the
# fit is a good average-case reconstruction across the sort of colours real photos
# actually contain, not just the easy achromatic axis.
_CALIBRATION_GRID_LEVELS = 9
_CALIBRATION_LINEAR_RGB: np.ndarray = np.stack(
    np.meshgrid(*([np.linspace(0.0, 1.0, _CALIBRATION_GRID_LEVELS)] * 3), indexing="ij"),
    axis=-1,
).reshape(-1, 3)


# Relative ridge strength for _fit_display_weights, as a fraction of the unregularised
# Gram matrix's average eigenvalue (trace/num_cones) - see that function's docstring
# for why this exists. Chosen empirically, and deliberately small: the visible banding
# on the colour-wheel sample turned out to be driven mainly by the GUI's live-preview
# colour quantisation (PREVIEW_QUANTIZE_BITS was too coarse - see main_window.py and
# CHANGELOG.md), not primarily by this fit's gain, so this ridge no longer has to do
# all the anti-banding work by itself and can stay light. It's kept at a small, non-zero
# value for a narrower reason: a *user-chosen* custom cone set can be genuinely
# near-degenerate (e.g. two pins dragged to within a few nm of each other), and an
# unregularised fit's gain explodes in that case (measured max|W| ~300 for two peaks
# 5nm apart), not just the mild ~7x seen near the human baseline. This ridge bounds
# that worst case (~7x at this value) while costing very little accuracy for ordinary,
# well-separated cone sets - see `test_display_mapping_is_a_good_reconstruction_near_the_human_baseline`
# and `test_near_degenerate_custom_cones_do_not_blow_up_display_weights`.
_DISPLAY_WEIGHTS_RIDGE_FRACTION = 0.001


def _fit_display_weights(catches: np.ndarray, target_linear_rgb: np.ndarray) -> np.ndarray:
    """Ridge-regularised least-squares (num_cones, 3) map: catches @ W ~= target_linear_rgb,
    constrained so a spectrally-flat (achromatic) input always maps back to itself exactly.

    This is "the best linear reconstruction of true colour available from only these
    cone catches" - for cone sets at or near the human baseline that's a close-to-exact
    reconstruction (three catches really can recover three colour channels); for
    dichromats, or cone sets shifted far from human, the fit necessarily collapses some
    real colour distinctions, which is the correct scientific behaviour (that collapsing
    *is* the simulated colour confusion), rather than an ad hoc rule smuggling in the
    same collapse via a different, less accurate mechanism.

    **Why ridge-regularised, not plain least squares.** For cone sets close to the
    human baseline, the three catches are highly correlated (human M and L cone
    sensitivities overlap a lot), which makes `catches^T @ catches` ill-conditioned -
    concretely, its smallest eigenvalue was measured at roughly 1/700th of its largest
    for the baseline cones. Plain least squares "solves" this by using huge, opposite-
    signed coefficients (measured up to ~7x gain, and up to ~300x for a user-chosen
    custom cone set with two peaks only a few nm apart) to amplify that nearly-redundant
    catch back into a usable colour signal. Mathematically that's a valid best fit, but
    it amplifies *everything* by the same factor, including small floating-point noise
    from the reflectance solver's `[0, 1]` clipping on fully-saturated colours - so an
    unbounded gain is a latent bug waiting for the right (or wrong) cone configuration
    to turn it into visible banding. A small ridge penalty bounds how large any single
    coefficient can get, at a small, deliberately-minimised cost to colour-reconstruction
    accuracy (see `test_display_mapping_is_a_good_reconstruction_near_the_human_baseline`
    and `test_near_degenerate_custom_cones_do_not_blow_up_display_weights`).

    Note: the *visible* banding originally reported on the bundled colour-wheel sample
    turned out to be driven mainly by a separate cause - the GUI's live-preview
    downsampling used a colour-quantisation step (`PREVIEW_QUANTIZE_BITS` in
    `main_window.py`) that was coarse enough to posterize smooth gradients on its own,
    independent of this fit's gain. See CHANGELOG.md for both fixes.

    Every cone's catch is already white-normalised to 1.0 (see `_white_catch` in
    `VisionModel.__init__`), so a grey/white/black input always produces an identical
    catch value on every cone (e.g. all-0.5 for mid-grey). Preserving that exactly is
    important - real photos are full of near-neutral colours (skies, walls, skin) where
    even a small unconstrained-regression tint would be an obvious, ugly artefact - and
    it costs nothing scientifically, since "does this vision system see grey as grey"
    isn't in question for any of the presets here. We enforce it as an exact linear
    equality constraint (each output column's weights must sum to 1), on top of the
    ridge penalty, rather than just hoping the fit happens to land there.
    """
    num_cones = catches.shape[1]
    unregularised_gram = catches.T @ catches
    ridge = _DISPLAY_WEIGHTS_RIDGE_FRACTION * (np.trace(unregularised_gram) / num_cones)
    gram_inv = np.linalg.inv(unregularised_gram + (ridge + 1e-8) * np.eye(num_cones))
    ones_k = np.ones(num_cones)
    denom = float(ones_k @ gram_inv @ ones_k)

    weights = np.zeros((num_cones, 3))
    for j in range(3):
        unconstrained = gram_inv @ (catches.T @ target_linear_rgb[:, j])
        correction = (ones_k @ unconstrained - 1.0) / denom
        weights[:, j] = unconstrained - correction * (gram_inv @ ones_k)
    return weights


def _auto_exposure(linear_rgb: np.ndarray, percentile: float = 99.5, max_gain: float = 4.0) -> np.ndarray:
    """Mild auto-gain so different cone counts/presets land in a comparable brightness range.

    Only ever brightens (never darkens) an image, and caps the gain, so a correctly
    exposed input won't be blown out just because e.g. a dichromat's Blue channel
    (a single cone, unaveraged) tends to run darker than a trichromat's.
    """
    if linear_rgb.size == 0:
        return linear_rgb
    reference = float(np.percentile(linear_rgb, percentile))
    if reference <= 1e-6:
        return linear_rgb
    gain = min(max(1.0 / reference, 1.0), max_gain)
    return linear_rgb * gain


class VisionModel:
    """A specific vision system: a fixed set of cone peak wavelengths -> a renderer."""

    def __init__(self, cone_peaks_nm: list[float], reflectance_model: ReflectanceModel | None = None):
        if not cone_peaks_nm:
            raise ValueError("cone_peaks_nm must contain at least one wavelength")
        self.cone_peaks_nm = sorted(float(p) for p in cone_peaks_nm)
        self.num_cones = len(self.cone_peaks_nm)
        self.reflectance_model = reflectance_model or default_reflectance_model()

        sensitivity = cone_sensitivity_matrix(self.cone_peaks_nm, WAVELENGTHS)  # (n, k)
        illuminant = self.reflectance_model.illuminant  # (n,)
        self.integration_matrix = sensitivity * illuminant[:, np.newaxis] * WAVELENGTH_STEP  # (n, k)

        white_catch = np.ones(N_WAVELENGTHS) @ self.integration_matrix  # (k,)
        self._white_catch = np.where(white_catch <= 1e-12, 1.0, white_catch)

        calibration_catches = self.cone_catches_from_linear_rgb(_CALIBRATION_LINEAR_RGB)
        self._display_weights = _fit_display_weights(calibration_catches, _CALIBRATION_LINEAR_RGB)  # (k, 3)
        self.is_human_baseline = _matches_human_baseline(self.cone_peaks_nm)

    def cone_catches_from_linear_rgb(self, linear_rgb: np.ndarray) -> np.ndarray:
        """linear RGB array (..., 3) -> white-normalised cone catches (..., num_cones)."""
        reflectance = self.reflectance_model.reflectance_from_linear_rgb(linear_rgb)  # (..., n)
        catches = reflectance @ self.integration_matrix  # (..., k)
        return catches / self._white_catch

    def display_linear_rgb_from_catches(self, catches: np.ndarray) -> np.ndarray:
        return catches @ self._display_weights  # (..., 3)

    def simulate_linear_rgb(self, linear_rgb: np.ndarray, auto_exposure: bool = True) -> np.ndarray:
        if self.is_human_baseline:
            return np.clip(np.asarray(linear_rgb, dtype=np.float64), 0.0, 1.0)
        catches = self.cone_catches_from_linear_rgb(linear_rgb)
        rgb = self.display_linear_rgb_from_catches(catches)
        if auto_exposure:
            rgb = _auto_exposure(rgb)
        return np.clip(rgb, 0.0, 1.0)

    def simulate_srgb_image(
        self,
        srgb_uint8: np.ndarray,
        auto_exposure: bool = True,
        quantize_bits: int | None = 6,
    ) -> np.ndarray:
        """Simulate a full HxWx3 (or HxWx4) uint8 sRGB image, returning a uint8 array of the same shape.

        `quantize_bits` (1-8, or None to disable) trades a little colour precision for a
        large speedup: the expensive per-colour spectral reconstruction + cone-catch
        steps run once per *unique quantized colour* rather than once per pixel, which
        matters a lot for interactive slider dragging on megapixel photos. 6 bits/channel
        (64 levels, 262144 possible colours) is visually indistinguishable from full
        precision for this kind of smooth colour remapping.
        """
        img = np.asarray(srgb_uint8)
        if img.ndim != 3 or img.shape[2] not in (3, 4):
            raise ValueError("expected an HxWx3 or HxWx4 uint8 array")

        if self.is_human_baseline:
            return img.copy()

        rgb = img[..., :3]
        alpha = img[..., 3:4] if img.shape[2] == 4 else None
        h, w = rgb.shape[:2]

        if quantize_bits and 0 < quantize_bits < 8:
            shift = 8 - quantize_bits
            levels = 1 << quantize_bits
            q = (rgb.astype(np.int32) >> shift)
            keys = (q[..., 0] << (2 * quantize_bits)) | (q[..., 1] << quantize_bits) | q[..., 2]
            unique_keys, inverse = np.unique(keys.reshape(-1), return_inverse=True)

            r_level = (unique_keys >> (2 * quantize_bits)) & (levels - 1)
            g_level = (unique_keys >> quantize_bits) & (levels - 1)
            b_level = unique_keys & (levels - 1)
            bucket_width = 256.0 / levels
            representative = np.stack([r_level, g_level, b_level], axis=1).astype(np.float64)
            representative = np.clip(representative * bucket_width + bucket_width / 2.0, 0, 255)

            linear = srgb_to_linear(representative / 255.0)
            catches = self.cone_catches_from_linear_rgb(linear)
            unique_out_linear = self.display_linear_rgb_from_catches(catches)  # (num_unique, 3)
            out_linear = unique_out_linear[inverse].reshape(h, w, 3)
        else:
            linear = srgb_to_linear(rgb.astype(np.float64) / 255.0)
            catches = self.cone_catches_from_linear_rgb(linear)
            out_linear = self.display_linear_rgb_from_catches(catches)

        if auto_exposure:
            out_linear = _auto_exposure(out_linear)
        out_linear = np.clip(out_linear, 0.0, 1.0)
        out_srgb = linear_to_srgb(out_linear)
        out_uint8 = np.round(out_srgb * 255.0).astype(np.uint8)

        if alpha is not None:
            out_uint8 = np.concatenate([out_uint8, alpha], axis=2)
        return out_uint8


def simulate_image(
    srgb_uint8: np.ndarray,
    cone_peaks_nm: list[float],
    auto_exposure: bool = True,
    quantize_bits: int | None = 6,
) -> np.ndarray:
    """Convenience one-shot wrapper around VisionModel.simulate_srgb_image."""
    return VisionModel(cone_peaks_nm).simulate_srgb_image(
        srgb_uint8, auto_exposure=auto_exposure, quantize_bits=quantize_bits
    )
