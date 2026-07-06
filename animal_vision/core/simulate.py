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

Three additional, independently-selectable ways to make a vision system's output
easier to *look at*, layered on top of the core pipeline above (see each one's own
docstring for the honest caveats about what it does and doesn't represent - none of
them invent visual information a photo doesn't contain):

- `VisionModel(..., display_mode="maximize_spread")` (vs the default `"faithful"`):
  fit the display map to spread out this cone set's *own* catches as much as
  possible, instead of best reconstructing the original photo's colours. See
  `_fit_pca_display_weights`.
- `contrast_stretch=True` / `saturation_boost=<float>` on `simulate_srgb_image`:
  cheap, general-purpose post-processing that makes whatever colour variation is
  already present in the *displayed* image easier to see. See
  `stretch_contrast_per_channel` and `boost_saturation`.
- `VisionModel.novelty_signal_from_linear_rgb` / `simulate_novelty_overlay_srgb_image`:
  isolate and exaggerate the part of this cone set's response that a standard human
  trichromat's 3 cones *can't* already predict - the closest thing to "what does the
  extra/shifted cone(s) actually contribute" this pipeline can honestly compute. See
  that method's docstring for why this is necessarily a small, mostly
  nonlinearity-driven signal, not new independent spectral information.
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
# baseline (and display_mode is the default "faithful"), skip the pipeline entirely
# and pass the image through unchanged.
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
# well-separated cone sets.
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
    same collapse via a different, less accurate mechanism. For cone sets with *more*
    than 3 cones (tetrachromats), the opposite happens: there's more than enough
    information to reconstruct the original almost exactly, which tends to make the
    extra cone(s)' influence on the *display* nearly invisible - see
    `_fit_pca_display_weights` and `novelty_signal_from_linear_rgb` for two different
    ways to make that small extra signal visible instead.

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
    accuracy.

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


def _fit_pca_display_weights(catches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(num_cones, 3) display map + (3,) offset built from the top principal
    component(s) of `catches`' own variance over the calibration grid, rather than
    least-squares-fit to reconstruct the original RGB (`_fit_display_weights`).

    Where the default "faithful colour" fit deliberately optimises to *look like the
    original photo* (a good goal for cone sets close to human, and honestly-collapsing
    for cone sets with fewer than 3 cones), this asks a different question instead: "of
    all the ways this specific cone set's catches vary across a typical photo, which
    directions vary the most, and what does displaying *those* look like?" That's a
    legitimate, different lens - especially for cone counts *above* 3 (a tetrachromat),
    where the faithful fit has more than enough catches to reconstruct the original
    almost exactly, which tends to make the extra cone(s)' influence invisible rather
    than visible. This mode doesn't invent new information (see
    `novelty_signal_from_linear_rgb` for why that's not really possible from a photo
    either) - it just chooses a different, non-photo-matching slice through the same
    catches to display, so whatever variation *is* present in this cone set's own
    response fills the screen instead of being partly discarded chasing a
    "look normal" target.

    Not constrained to reproduce grey/white/black exactly (unlike `_fit_display_weights`
    - that fidelity guarantee is specifically a "faithful colour" concern), so an offset
    is returned alongside the weights to keep the *average* calibration colour centred
    at a usable mid-grey display value.
    """
    mean = catches.mean(axis=0)
    centered = catches - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    num_cones = catches.shape[1]
    num_components = min(3, num_cones)
    components = vt[:num_components]  # (num_components, num_cones)

    weights = np.zeros((num_cones, 3))
    if num_components == 1:
        # A single meaningful axis (e.g. a 1-cone rod/achromat model): broadcast it to
        # all 3 display channels for an actual grayscale image, rather than tinting
        # just one channel and leaving the other two flat.
        weights[:, 0] = weights[:, 1] = weights[:, 2] = components[0]
    else:
        weights[:, :num_components] = components.T

    projected = centered @ weights
    spread = projected.std(axis=0)
    # +/-2 standard deviations of the projected calibration grid mapped to +/-0.5
    # around the mid-grey offset below covers most of the display range for a
    # roughly-Gaussian-ish spread, without being a precise calibration - auto-exposure
    # and the final [0, 1] clip handle the rest. `safe_spread` avoids a spurious
    # divide-by-zero warning for unused output columns (e.g. the 3rd channel of a
    # 2-cone dichromat, whose weights are all zero anyway).
    safe_spread = np.where(spread > 1e-9, spread, 1.0)
    scale = np.where(spread > 1e-9, 0.5 / (2.0 * safe_spread), 0.0)
    weights = weights * scale

    offset = 0.5 - mean @ weights
    return weights, offset


def _fit_residual_predictor(
    human_catches: np.ndarray, own_catches: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit predicting `own_catches` (this model's k cones) from
    `human_catches` (a fixed human-trichromat reference's 3 catches), both computed
    over the same calibration grid by this app's own reflectance/cone-integration
    pipeline.

    Returns `(coeffs, intercept, residual_std)`: `coeffs` (3, k) and `intercept` (k,)
    together form an affine map human_catches -> predicted own_catches, and
    `residual_std` (k,) is each cone's leftover (unexplained) standard deviation on the
    calibration grid - used by `novelty_signal_from_linear_rgb` to put each cone's
    residual on a comparable, roughly-unit scale.
    """
    design = np.column_stack([human_catches, np.ones(len(human_catches))])
    solved, *_ = np.linalg.lstsq(design, own_catches, rcond=None)
    coeffs, intercept = solved[:-1], solved[-1]
    predicted = design @ solved
    residual = own_catches - predicted
    residual_std = residual.std(axis=0)
    residual_std = np.where(residual_std <= 1e-9, 1.0, residual_std)
    return coeffs, intercept, residual_std


_NOVELTY_VIOLET = np.array([0.40, 0.0, 0.65])
_NOVELTY_NEUTRAL = np.array([0.5, 0.5, 0.5])
_NOVELTY_AMBER = np.array([1.0, 0.65, 0.0])


def novelty_heatmap_rgb(residual_std_units: np.ndarray, clip_std: float = 2.5) -> np.ndarray:
    """Map a signed, residual-std-normalised scalar field (e.g. one channel of
    `VisionModel.novelty_signal_from_linear_rgb`'s output) to a diverging false-colour
    linear-RGB image: violet where the signal reads *lower* than a human-trichromat
    equivalent predicts, neutral grey at zero, amber where it reads *higher* - clipped
    at +/- `clip_std` standard deviations before mapping, since the underlying signal
    is small by construction (see `novelty_signal_from_linear_rgb`) and needs
    deliberate exaggeration to be legible as an image at all.
    """
    t = np.clip(np.asarray(residual_std_units) / clip_std, -1.0, 1.0)
    t_pos = np.clip(t, 0.0, 1.0)[..., np.newaxis]
    t_neg = np.clip(-t, 0.0, 1.0)[..., np.newaxis]
    rgb = _NOVELTY_NEUTRAL + t_pos * (_NOVELTY_AMBER - _NOVELTY_NEUTRAL) + t_neg * (_NOVELTY_VIOLET - _NOVELTY_NEUTRAL)
    return np.clip(rgb, 0.0, 1.0)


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


def stretch_contrast_per_channel(
    linear_rgb: np.ndarray, low_percentile: float = 0.5, high_percentile: float = 99.5
) -> np.ndarray:
    """Independently stretch each of the 3 display channels' histogram to fill [0, 1].

    Unlike `_auto_exposure` (one shared gain for all channels, brighten-only), this
    gives each channel its own low/high anchor, so it can also shift hue/saturation -
    which is the point: for cone sets whose simulated output is subtly *tinted* rather
    than simply dim, a shared gain leaves that tint invisible, while stretching each
    channel independently pulls whatever colour variation already exists in the
    simulated image out to the full visible range. This is a display/legibility
    choice, not a colorimetric one - it does not change *which* colours are
    distinguishable, only how much of the display range is used to show that
    distinction.
    """
    flat = linear_rgb.reshape(-1, linear_rgb.shape[-1])
    out = np.empty_like(linear_rgb)
    for c in range(linear_rgb.shape[-1]):
        lo = np.percentile(flat[:, c], low_percentile)
        hi = np.percentile(flat[:, c], high_percentile)
        if hi - lo < 1e-6:
            out[..., c] = linear_rgb[..., c]
        else:
            out[..., c] = (linear_rgb[..., c] - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709, linear-light


def boost_saturation(linear_rgb: np.ndarray, amount: float) -> np.ndarray:
    """Scale each pixel's colour distance from its own luma outward by `amount`
    (1.0 = unchanged, >1.0 = more saturated), in linear light.

    A simple, standard saturation boost (push every pixel further from grey along the
    line connecting it to its own luma), applied as a final display step - it doesn't
    change which colours a vision model can tell apart, only how vividly the ones it
    already produced are shown.
    """
    if amount == 1.0:
        return linear_rgb
    luma = linear_rgb @ _LUMA_WEIGHTS
    boosted = luma[..., np.newaxis] + (linear_rgb - luma[..., np.newaxis]) * amount
    return np.clip(boosted, 0.0, 1.0)


def _quantized_unique_linear_colors(rgb_uint8: np.ndarray, quantize_bits: int):
    """Reduce an HxWx3 uint8 image to its unique colours at a coarser bit depth,
    returning `(unique_linear_rgb, inverse_index, height, width)` so a caller can run
    an expensive per-colour computation once per unique quantised colour and scatter
    the result back to full resolution via
    `unique_result[inverse_index].reshape(height, width, -1)`. Shared by
    `VisionModel.simulate_srgb_image` and `VisionModel.simulate_novelty_overlay_srgb_image`.
    """
    shift = 8 - quantize_bits
    levels = 1 << quantize_bits
    q = rgb_uint8.astype(np.int32) >> shift
    keys = (q[..., 0] << (2 * quantize_bits)) | (q[..., 1] << quantize_bits) | q[..., 2]
    unique_keys, inverse = np.unique(keys.reshape(-1), return_inverse=True)

    r_level = (unique_keys >> (2 * quantize_bits)) & (levels - 1)
    g_level = (unique_keys >> quantize_bits) & (levels - 1)
    b_level = unique_keys & (levels - 1)
    bucket_width = 256.0 / levels
    representative = np.stack([r_level, g_level, b_level], axis=1).astype(np.float64)
    representative = np.clip(representative * bucket_width + bucket_width / 2.0, 0, 255)

    height, width = rgb_uint8.shape[:2]
    return srgb_to_linear(representative / 255.0), inverse, height, width


class VisionModel:
    """A specific vision system: a fixed set of cone peak wavelengths -> a renderer."""

    def __init__(
        self,
        cone_peaks_nm: list[float],
        reflectance_model: ReflectanceModel | None = None,
        display_mode: str = "faithful",
    ):
        if not cone_peaks_nm:
            raise ValueError("cone_peaks_nm must contain at least one wavelength")
        if display_mode not in ("faithful", "maximize_spread"):
            raise ValueError(
                f"unknown display_mode: {display_mode!r} (expected 'faithful' or 'maximize_spread')"
            )
        self.cone_peaks_nm = sorted(float(p) for p in cone_peaks_nm)
        self.num_cones = len(self.cone_peaks_nm)
        self.display_mode = display_mode
        self.reflectance_model = reflectance_model or default_reflectance_model()

        sensitivity = cone_sensitivity_matrix(self.cone_peaks_nm, WAVELENGTHS)  # (n, k)
        illuminant = self.reflectance_model.illuminant  # (n,)
        self.integration_matrix = sensitivity * illuminant[:, np.newaxis] * WAVELENGTH_STEP  # (n, k)

        white_catch = np.ones(N_WAVELENGTHS) @ self.integration_matrix  # (k,)
        self._white_catch = np.where(white_catch <= 1e-12, 1.0, white_catch)

        calibration_catches = self.cone_catches_from_linear_rgb(_CALIBRATION_LINEAR_RGB)
        if display_mode == "maximize_spread":
            self._display_weights, self._display_offset = _fit_pca_display_weights(calibration_catches)
        else:
            self._display_weights = _fit_display_weights(calibration_catches, _CALIBRATION_LINEAR_RGB)
            self._display_offset = np.zeros(3)

        # The pixel-perfect "human baseline" passthrough only makes sense for the
        # faithful-colour mode - it exists to show the original photo exactly as a
        # normal human already sees it, which "maximize spread" deliberately doesn't
        # try to do even for human-like cone sets.
        self.is_human_baseline = display_mode == "faithful" and _matches_human_baseline(self.cone_peaks_nm)

        self._novelty_fit = None
        if not self.is_human_baseline:
            human_reference = _reference_human_vision_model()
            human_calibration_catches = human_reference.cone_catches_from_linear_rgb(_CALIBRATION_LINEAR_RGB)
            self._novelty_fit = _fit_residual_predictor(human_calibration_catches, calibration_catches)

    def cone_catches_from_linear_rgb(self, linear_rgb: np.ndarray) -> np.ndarray:
        """linear RGB array (..., 3) -> white-normalised cone catches (..., num_cones)."""
        reflectance = self.reflectance_model.reflectance_from_linear_rgb(linear_rgb)  # (..., n)
        catches = reflectance @ self.integration_matrix  # (..., k)
        return catches / self._white_catch

    def display_linear_rgb_from_catches(self, catches: np.ndarray) -> np.ndarray:
        return catches @ self._display_weights + self._display_offset  # (..., 3)

    def novelty_signal_from_linear_rgb(self, linear_rgb: np.ndarray) -> np.ndarray:
        """Per-pixel, per-cone "what does this vision system see that a standard human
        trichromat's 3 cones already predict away" signal, in units of that cone's own
        residual standard deviation over the calibration grid (so roughly [-3, 3] spans
        the interesting range for a typical photo).

        This is *not* a claim of independently-measured extra visual information: the
        residual computed here is the leftover after a least-squares fit of this cone
        set's catches from a fixed human-trichromat reference's 3 catches, both computed
        by this same app's own reflectance-reconstruction pipeline. Since an ordinary
        sRGB photo only ever encodes 3 real numbers per pixel, and that reflectance
        model is linear in those 3 numbers, this residual is necessarily small and
        mostly driven by the model's own [0, 1] clipping nonlinearity on saturated
        colours (measured on this app's own calibration grid: even a bird
        tetrachromat's most UV-shifted cone is ~99% predictable from an ordinary human
        trichromat's catches) - not by real, independently-measured ultraviolet
        reflectance, which a photo simply never captured in the first place. What this
        method *does* give honestly: the closest thing to "the extra/shifted cone's own
        distinguishing contribution, given only what a photo can supply" this pipeline
        can compute, made visible rather than silently absorbed into a
        colour-faithful reconstruction. See ARCHITECTURE.md for the fuller
        UV-reflectance caveat this residual inherits.
        """
        linear_rgb = np.asarray(linear_rgb)
        if self._novelty_fit is None:
            return np.zeros(linear_rgb.shape[:-1] + (self.num_cones,))
        human_reference = _reference_human_vision_model()
        human_catches = human_reference.cone_catches_from_linear_rgb(linear_rgb)
        coeffs, intercept, residual_std = self._novelty_fit
        predicted = human_catches @ coeffs + intercept
        own_catches = self.cone_catches_from_linear_rgb(linear_rgb)
        return (own_catches - predicted) / residual_std

    def simulate_linear_rgb(
        self,
        linear_rgb: np.ndarray,
        auto_exposure: bool = True,
        contrast_stretch: bool = False,
        saturation_boost: float = 1.0,
    ) -> np.ndarray:
        if self.is_human_baseline:
            return np.clip(np.asarray(linear_rgb, dtype=np.float64), 0.0, 1.0)
        catches = self.cone_catches_from_linear_rgb(linear_rgb)
        rgb = self.display_linear_rgb_from_catches(catches)
        if auto_exposure:
            rgb = _auto_exposure(rgb)
        if contrast_stretch:
            rgb = stretch_contrast_per_channel(rgb)
        if saturation_boost != 1.0:
            rgb = boost_saturation(rgb, saturation_boost)
        return np.clip(rgb, 0.0, 1.0)

    def simulate_srgb_image(
        self,
        srgb_uint8: np.ndarray,
        auto_exposure: bool = True,
        quantize_bits: int | None = 6,
        contrast_stretch: bool = False,
        saturation_boost: float = 1.0,
    ) -> np.ndarray:
        """Simulate a full HxWx3 (or HxWx4) uint8 sRGB image, returning a uint8 array of the same shape.

        `quantize_bits` (1-8, or None to disable) trades a little colour precision for a
        large speedup: the expensive per-colour spectral reconstruction + cone-catch
        steps run once per *unique quantized colour* rather than once per pixel, which
        matters a lot for interactive slider dragging on megapixel photos. 6 bits/channel
        (64 levels, 262144 possible colours) is visually indistinguishable from full
        precision for this kind of smooth colour remapping.

        `contrast_stretch` and `saturation_boost` are optional cosmetic post-processing
        steps (see `stretch_contrast_per_channel` and `boost_saturation`) applied after
        auto-exposure and before the final clip/gamma-encode; both default to off so
        existing callers see unchanged behaviour.
        """
        img = np.asarray(srgb_uint8)
        if img.ndim != 3 or img.shape[2] not in (3, 4):
            raise ValueError("expected an HxWx3 or HxWx4 uint8 array")

        if self.is_human_baseline:
            return img.copy()

        rgb = img[..., :3]
        alpha = img[..., 3:4] if img.shape[2] == 4 else None

        if quantize_bits and 0 < quantize_bits < 8:
            linear_unique, inverse, h, w = _quantized_unique_linear_colors(rgb, quantize_bits)
            catches = self.cone_catches_from_linear_rgb(linear_unique)
            unique_out_linear = self.display_linear_rgb_from_catches(catches)  # (num_unique, 3)
            out_linear = unique_out_linear[inverse].reshape(h, w, 3)
        else:
            linear = srgb_to_linear(rgb.astype(np.float64) / 255.0)
            catches = self.cone_catches_from_linear_rgb(linear)
            out_linear = self.display_linear_rgb_from_catches(catches)

        if auto_exposure:
            out_linear = _auto_exposure(out_linear)
        if contrast_stretch:
            out_linear = stretch_contrast_per_channel(out_linear)
        if saturation_boost != 1.0:
            out_linear = boost_saturation(out_linear, saturation_boost)
        out_linear = np.clip(out_linear, 0.0, 1.0)
        out_srgb = linear_to_srgb(out_linear)
        out_uint8 = np.round(out_srgb * 255.0).astype(np.uint8)

        if alpha is not None:
            out_uint8 = np.concatenate([out_uint8, alpha], axis=2)
        return out_uint8

    def simulate_novelty_overlay_srgb_image(
        self,
        srgb_uint8: np.ndarray,
        quantize_bits: int | None = 6,
        clip_std: float = 2.5,
    ) -> np.ndarray:
        """Full HxWx3 uint8 false-colour heatmap of `novelty_signal_from_linear_rgb`'s
        shortest-wavelength-cone channel (the cone most shifted from human vision in
        every bundled non-human preset) - amber where that cone reads *higher* than a
        human-trichromat-equivalent predicts, violet where it reads *lower*, clipped at
        +/- `clip_std` standard deviations and mapped to fill the display range. See
        `novelty_signal_from_linear_rgb`'s docstring for the important caveat on what
        this represents (a small, mostly clipping-driven residual, not measured extra
        spectral information). For the human baseline (or any model with nothing to
        compare against), returns a flat neutral grey image.
        """
        img = np.asarray(srgb_uint8)
        if img.ndim != 3 or img.shape[2] not in (3, 4):
            raise ValueError("expected an HxWx3 or HxWx4 uint8 array")

        rgb = img[..., :3]
        h, w = rgb.shape[:2]

        if self._novelty_fit is None:
            return np.full((h, w, 3), 128, dtype=np.uint8)

        if quantize_bits and 0 < quantize_bits < 8:
            linear_unique, inverse, h, w = _quantized_unique_linear_colors(rgb, quantize_bits)
            residual = self.novelty_signal_from_linear_rgb(linear_unique)[:, 0]
            unique_heatmap = novelty_heatmap_rgb(residual, clip_std=clip_std)
            out_linear = unique_heatmap[inverse].reshape(h, w, 3)
        else:
            linear = srgb_to_linear(rgb.astype(np.float64) / 255.0)
            residual = self.novelty_signal_from_linear_rgb(linear)[..., 0]
            out_linear = novelty_heatmap_rgb(residual, clip_std=clip_std)

        out_srgb = linear_to_srgb(out_linear)
        return np.round(out_srgb * 255.0).astype(np.uint8)


_reference_human_model: "VisionModel | None" = None


def _reference_human_vision_model() -> "VisionModel":
    """Process-wide cached, fixed human-trichromat VisionModel used as the comparison
    baseline for `novelty_signal_from_linear_rgb` - always the faithful-colour human
    baseline (`is_human_baseline=True`) regardless of what `display_mode` the model
    asking about its own novelty signal was built with, since "how different is this
    from an ordinary human" only makes sense against one fixed reference point.
    """
    global _reference_human_model
    if _reference_human_model is None:
        _reference_human_model = VisionModel(list(_HUMAN_BASELINE_PEAKS_NM))
    return _reference_human_model


def simulate_image(
    srgb_uint8: np.ndarray,
    cone_peaks_nm: list[float],
    auto_exposure: bool = True,
    quantize_bits: int | None = 6,
    contrast_stretch: bool = False,
    saturation_boost: float = 1.0,
    display_mode: str = "faithful",
) -> np.ndarray:
    """Convenience one-shot wrapper around VisionModel.simulate_srgb_image."""
    return VisionModel(cone_peaks_nm, display_mode=display_mode).simulate_srgb_image(
        srgb_uint8,
        auto_exposure=auto_exposure,
        quantize_bits=quantize_bits,
        contrast_stretch=contrast_stretch,
        saturation_boost=saturation_boost,
    )
