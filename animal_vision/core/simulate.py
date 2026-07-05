"""Turn a set of cone peak wavelengths into a full image-simulation pipeline.

Pipeline overview (see ARCHITECTURE.md for the full write-up):

    sRGB image
        -> linear-light RGB
        -> estimated reflectance spectrum per pixel   (spectral.ReflectanceModel)
        -> cone quantum catches per cone type          (Govardovskii sensitivity x illuminant)
        -> white-normalised catches (von Kries-style)
        -> display linear RGB                          (generic N-cone -> RGB rule, below)
        -> auto-exposure -> sRGB image

The "N-cone -> RGB" display rule is deliberately simple and uniform across every
preset (human, animal, or custom): sort the active cones by peak wavelength, send the
longest-wavelength cone to Red, the next-longest to Green, and fold everything shorter
than that into Blue. This is a *false-colour rendering choice*, not a claim about how
the animal actually experiences colour - a screen only has three channels, and several
of the presets here (bees, birds) have visual dimensions a screen fundamentally cannot
display (e.g. genuine ultraviolet). It does, however, generalise cleanly to any number
of cones from 1 (full colour blindness) to 4 (tetrachromacy), which keeps the code
uniform and lets the "custom" GUI mode use exactly the same pipeline as every preset.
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


def _build_display_weights(num_cones: int) -> np.ndarray:
    """(num_cones, 3) matrix mapping sorted (short->long) cone catches to display RGB."""
    w = np.zeros((num_cones, 3))
    if num_cones == 1:
        w[0, :] = 1.0  # single receptor type -> grayscale
        return w
    if num_cones == 2:
        w[0, 2] = 1.0  # shorter cone -> Blue
        w[1, 0] = 1.0  # longer cone -> Red
        w[1, 1] = 1.0  # longer cone -> Green
        return w
    if num_cones == 3:
        w[0, 2] = 1.0  # shortest -> Blue
        w[1, 1] = 1.0  # middle -> Green
        w[2, 0] = 1.0  # longest -> Red
        return w
    # 4 or more cones: longest -> Red, second-longest -> Green, everything shorter
    # shared evenly into Blue.
    w[-1, 0] = 1.0
    w[-2, 1] = 1.0
    n_blue = num_cones - 2
    w[: num_cones - 2, 2] = 1.0 / n_blue
    return w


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

        self._display_weights = _build_display_weights(self.num_cones)  # (k, 3)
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
