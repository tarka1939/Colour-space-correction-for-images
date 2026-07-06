# Architecture

This document is aimed at someone opening the project for the first time. It explains
*why* the code is organised the way it is, walks through the simulation pipeline
end-to-end with the formulas involved, and is explicit about where the science is
exact versus where it's a deliberate, documented approximation.

## Two layers, one boundary

```
animal_vision/
  core/   <-  pure NumPy, zero GUI imports
  gui/    <-  PySide6, imports core/ but never the reverse
```

Everything that determines *what colour comes out* lives in `animal_vision/core/` and
has no dependency on PySide6. Everything in `animal_vision/gui/` is just plumbing:
turning spectrum-bar pin positions into a call to `core.simulate.VisionModel`, and turning the
resulting numpy array into a `QPixmap`. This split is what would let a future web
front-end (Flask/FastAPI + a JS frontend, say) reuse the exact same engine without
touching a line of colour-science code - `core/` was written with that reuse in mind
from the start, even though only the desktop GUI exists today.

## The pipeline, end to end

```
sRGB image (uint8)
    |  gamma decode
    v
linear-light RGB
    |  spectral.ReflectanceModel   (per pixel/colour)
    v
estimated reflectance spectrum, 300-700nm
    |  x cone sensitivity x illuminant, integrated  (simulate.VisionModel)
    v
raw cone quantum catches (one number per cone type)
    |  divide by each cone's catch for a perfect white patch
    v
white-normalised cone catches  (this is the "0..1, 1.0 = white" scale)
    |  sort by wavelength, assign to R/G/B                (simulate._build_display_weights)
    v
display linear RGB
    |  auto-exposure, clip, gamma encode
    v
sRGB image (uint8)
```

Each stage is a separate, independently-testable piece. Sections below walk through
each one.

### 1. Wavelength grid (`core/cmf.py`)

Everything operates on a shared grid: 300-700nm in 5nm steps (81 samples). 300nm
covers below the shortest cone in any bundled preset (honeybee UV at 344nm); 700nm
covers above the longest (bird LWS at 563nm, human L at 560nm) with margin.

### 2. Colour matching functions & illuminant (`core/cmf.py`)

To relate a wavelength-indexed spectrum to a human-meaningful colour (so we can figure
out *which* spectrum a given sRGB pixel most plausibly represents), we need the CIE
1931 standard observer curves (`x̄, ȳ, z̄`). Rather than embedding a 1nm tabulated data
file (a classic source of silent transcription bugs), we use the closed-form
multi-lobe Gaussian fit from:

> Wyman, C., Sloan, P-P., & Shirley, P. (2013). *Simple Analytic Approximations to the
> CIE XYZ Color Matching Functions.* Journal of Computer Graphics Techniques, 2(2).

This fit is accurate to within the measurement noise between different human
observers in the original CIE data (see the paper's Table 2), so it's not a meaningful
source of error here.

For the illuminant, rather than transcribing a D65 table, `planckian_illuminant()`
computes actual Planck's law blackbody radiation at 6504K (D65's correlated colour
temperature). D65 isn't a true blackbody, but across our 300-700nm range the shapes
are close, and since the illuminant is only ever used in *relative* (normalised-to-
white) form in this pipeline, the remaining difference washes out almost entirely.
This trade-off (closed-form approximation over a hand-copied table) is deliberate:
it's reproducible from first principles and impossible to typo.

`SRGB_TO_XYZ_D65` and `D65_WHITE_XYZ` *are* the standard, exact IEC 61966-2-1
constants - those are used as-is, no approximation.

### 3. Cone sensitivity curves (`core/cones.py`)

Each cone type is described by exactly one number: its peak sensitivity wavelength
(`lambda_max`). `govardovskii_template()` turns that into a full sensitivity curve
using the visual pigment nomogram from:

> Govardovskii, V. I., Fyhrquist, N., Reuter, T., Kuzmin, D. G., & Donner, K. (2000).
> *In search of the visual pigment template.* Visual Neuroscience, 17, 509-528.

This is the standard tool the visual-ecology field uses to generate a plausible
sensitivity curve for a species whose exact curve hasn't been measured, but whose
peak wavelength has (from electrophysiology or genetics). It's what lets this app
support literally any `lambda_max` a user drags a pin to, not just the handful of
fully-characterised species. The constants in the code were cross-checked against the
open-source `pavo` R package's `sensmodel()` (`R/sensmodel.R`), which is widely used
in visual ecology research and itself implements the Govardovskii formula.

### 4. Reflectance estimation (`core/spectral.py`) - the "camera didn't record UV" problem

A camera sensor collapses an entire spectrum down to three broadband (R, G, B)
numbers. To ask "what would a UV-sensitive cone make of this pixel?" we first need
*some* full spectrum to feed it - one photo pixel is compatible with infinitely many
different underlying reflectance spectra (this is the standard colour-science idea of
*metamerism*).

`ReflectanceModel` picks, among all reflectance spectra consistent with the pixel's
XYZ tristimulus value, the smoothest one (minimum second-derivative / curvature
energy). This is solved once, in closed form, as a constrained quadratic minimisation:

```
minimise   (1/2) r^T Q r          (r = reflectance spectrum, Q = curvature penalty)
subject to A r = b                (b = target XYZ under our illuminant)
```

via the KKT (Lagrange multiplier) linear system

```
[ Q   A^T ] [ r  ]   [ 0 ]
[ A   0   ] [ mu ] = [ b ]
```

Because this is linear, the whole thing reduces to one fixed matrix `W` (shape
`(81, 3)`), precomputed once: `r = W @ b`. Reconstructing the reflectance behind any
pixel is then just a `(81,3) @ (3,)` matrix-vector product - fast enough to run on
every pixel of a photo without a lookup table.

**Why curvature (`Q`) and not smaller values, or flatness?** A pure curvature penalty
has a 2-dimensional null space (constant and linear-ramp spectra have zero curvature),
which means the *unconstrained* directions the solver is free to use are exactly
"gentle overall brightness/tilt" - a physically reasonable "shape" for a natural
reflectance curve - rather than being clamped falsely flat.

**The UV problem, honestly.** The CIE curves are ~0 below ~380nm, so the region
300-400nm is essentially *unconstrained* by the fit - the solver just continues
whatever curvature trend it was on. For strongly saturated colours this occasionally
overshoots into implausibly high or low "UV reflectance". Since a photo has *zero*
real information there regardless, `reflectance_from_linear_rgb()` deliberately holds
the curve flat below 400nm (repeats the reconstructed value at 400nm) rather than
letting the extrapolation invent a trend. This is a conservative choice, not a
"correction" - it avoids asserting detail the data doesn't support. See
`test_spectral.py::test_sub_400nm_is_held_flat`.

### 4b. Extending further: UV and near-IR cones vs. thermal "IR vision"

A natural question once UV cones exist (the honeybee preset) is whether the same
approach extends to infrared, and how far the wavelength range could be pushed in
either direction. The answer splits into two genuinely different cases.

**UV and near-IR reflectance vision are the same physics, just more wavelength
range.** A handful of real animals (goldfish, some birds, mosquitofish) have a
receptor tuned slightly past human red, out toward ~750nm. That's still ordinary
reflected-light vision - a photon bounces off a surface and a cone catches it -
governed by the exact same Govardovskii template and cone-catch integration already
used for the honeybee's 344nm UV cone. Supporting it would mean extending
`WAVELENGTH_MIN`/`WAVELENGTH_MAX` past the current 300-700nm range (and re-checking
that the Wyman/Sloan/Shirley CMF fit stays sane a bit further out - the CIE curves are
already ~0 near 700nm, so this should be a mild extrapolation, structurally the same
situation as the existing sub-400nm UV case). The same input-data ceiling applies
symmetrically: an ordinary sRGB photo has *zero* real information past ~700nm either,
for the same reason it has none below ~400nm (the camera's IR-cut filter blocks it,
mirroring the UV-cut behaviour discussed above) - so a near-IR cone preset would
inherit the same honest caveat the UV presets already carry, extrapolated rather than
measured, good for the overall colour-shift effect and not for fine detail.

The one way to genuinely improve *either* end, rather than just widen the same guess,
is to accept real UV or near-IR photographs as additional input - both are established
hobbyist/scientific photography techniques (modified cameras, UV-pass or ~720nm+
IR-pass filters). `ReflectanceModel`'s KKT solve is already built around "whatever
real channel measurements you give me, plus a smoothness prior for the rest" - a
fourth measured channel would slot in as another real row in the `A r = b` constraint
system, displacing extrapolation with actual data in exactly the wavelength band that
currently has to be held flat. That's a real accuracy upgrade, and it wouldn't require
touching the cone/catch/display-mapping machinery at all - only the input-loading and
reflectance-fitting stages.

**Thermal "IR vision" (pit vipers, boas, pythons, vampire bats) is not the same thing,
and can't be added to this pipeline the same way.** Pit organs don't work like eyes at
all - they're a separate sense detecting an object's own emitted thermal radiation,
independent of illumination or surface reflectance entirely. There is no reflectance
spectrum to reconstruct: two objects that are visually identical (same colour, same
material) but at different temperatures look completely different to a pit organ, and
a warm object glows to it in total darkness. Nothing in an ordinary colour photo - or
even a real UV/IR *reflectance* photo - carries this information, so extending
`ReflectanceModel` or the cone-catch machinery cannot simulate it; doing so would mean
fabricating a temperature from pixel colour (e.g. "assume warm-blooded subjects are
body temperature"), which is exactly the kind of invented detail this project has
deliberately avoided elsewhere (see the UV-extrapolation and iridescence caveats).
The only honest way to support this would be a distinct feature that takes an actual
thermal/FLIR photo as input and false-colours it by temperature directly - a
legitimate and much simpler pipeline in its own right, but architecturally unrelated
to cone catches, reflectance, or anything else in this document; it would not belong
in `VisionModel` alongside the cone-based presets.

### 5. Cone catches (`core/simulate.py`)

Given a reflectance spectrum `r(λ)`, illuminant `E(λ)`, and a cone's sensitivity
`S(λ)`, the classic photoreceptor "quantum catch" is:

```
catch = sum over λ of  r(λ) * E(λ) * S(λ) * Δλ
```

`VisionModel` precomputes `E(λ) * S(λ) * Δλ` once per cone (a `(81, k)` matrix) so
that, for a batch of pixels, this becomes one matrix multiply: `catches = R @ M`. Each
cone's catch is then divided by the catch a perfect white reflector would produce
(a simple von-Kries-style white balance), so "1.0" consistently means "as bright as a
white surface, for this cone" regardless of which wavelength that cone is tuned to.

### 6. Cone catches -> display RGB (`core/simulate.py::_fit_display_weights`)

A screen only has three channels, but a vision model here can have 1 (achromatopsia),
2 (dichromats), 3 (trichromats), or 4 (tetrachromats) cones.

**The first version of this step was a bug, not just an approximation.** It used a
hand-picked rule - sort cones by peak wavelength, send the longest to Red, next to
Green, average the rest into Blue - which happened to look right on white/gray/black
(the only thing it was tested against) but was badly wrong on ordinary saturated
colour. The reason: human L and M cone sensitivities overlap heavily (both peak in the
green-yellow region), so reading them off directly as separate R and G channels
destroys most of the real red-green contrast instead of reconstructing it. In practice
this meant even a **1nm** nudge to one cone - which should be almost imperceptible -
could flip the whole image between "looks basically normal" (if it happened to be
exactly the hard-coded human-baseline wavelengths, which had a separate passthrough
special-case) and "wildly discoloured" (one nanometre off, into the real but badly-
approximating pipeline). That cliff edge is what motivated this section.

**The fix: fit the display map, don't guess it.** For each `VisionModel`, at
construction time, `_fit_display_weights` solves a small least-squares problem: given
a calibration set of colours spanning the RGB cube (a 9x9x9 uniform grid in linear
RGB), find the `(num_cones, 3)` linear map from this model's cone catches to RGB that
*best reconstructs true colour, on average, across that whole calibration set*. This
is "the best linear approximation to identity available given only these cone
catches" - concretely:

```
minimise  || catches @ W - target_rgb ||^2     over W
```

with one exact linear constraint added: every column of `W` must sum to 1, so that a
spectrally-flat (grey/white/black) input - whose catch is identical on every cone,
since catches are already white-normalised - always maps back to itself exactly
(solved in closed form via a Lagrange multiplier correction to the unconstrained
least-squares solution; see the code and
`test_simulate.py::test_white_and_gray_and_black_are_preserved`). Without that
constraint the fit would only get grey *approximately* right, which is a much more
noticeable artefact than getting a rarely-seen saturated colour a bit off, since real
photos are full of near-neutral colours (skies, walls, skin).

For cone sets at or near the human baseline, three catches really can reconstruct
three colour channels well, so the fit gives close-to-normal-looking colour. For
dichromats, or cone sets shifted far from human (bee, bird), the fit necessarily can't
reconstruct everything - and *that inability is the correct scientific behaviour*: it
manifests as genuinely different colours mapping to the same or similar output, which
is exactly the colour-confusion pattern the simulation is meant to show. That's a
better-founded way to get the same effect than the old heuristic's arbitrary channel
reassignment, and - critically - it varies *continuously* as cone peaks move (cone
catches are a smooth function of peak wavelength, and both the least-squares fit and
the constraint correction are smooth functions of the catches), so there's no more
cliff edge: a 1nm change now produces a proportionally tiny change in the output. See
`test_simulate.py::test_small_cone_shift_produces_a_small_colour_change`.

**This is still a rendering choice, not a claim about subjective experience.** It does
*not* mean "this is what the animal experiences" - a bee's UV receptor produces a
genuine, screen-displayable-only-as-false-colour dimension of colour a monitor
fundamentally cannot show, and the specific hue the fit happens to assign to a given
real colour is somewhat arbitrary (constrained mainly by "reconstruct human colour as
well as possible," which is an arbitrary-but-reasonable anchor, not a fact about bee
qualia). What *is* meaningful is the pattern of colour confusions and discriminations:
which real-world colours a given visual system's cone catches can and can't tell
apart.

### 6b. The human baseline is still a special case, on top of the fit above

`VisionModel` additionally checks whether the requested cone peaks match the
`human_trichromat` preset (within 0.5nm) and, if so, skips steps 4-7 entirely and
returns the input image byte-for-byte unchanged (`VisionModel.is_human_baseline`).
This is now a minor refinement rather than the load-bearing fix it used to be: even
without it, the fitted display map above is already close to identity at the human
baseline (mean reconstruction error under ~0.03 in linear RGB on a random colour
sample - see `test_display_mapping_is_a_good_reconstruction_near_the_human_baseline`).
But "close" still isn't "exact" - the Govardovskii curves aren't a perfect stand-in for
real human cone fundamentals, the reflectance reconstruction's `[0, 1]` clipping
introduces some error on saturated colours, and the calibration grid is finite - so the
literal, untouched baseline is still special-cased to guarantee one pixel-perfect
reference view, with everything else (including a 1nm-nudged "almost baseline") now
degrading smoothly rather than falling off a cliff. See
`test_simulate.py::test_human_baseline_is_an_exact_passthrough`.

### 6c. Bounding the fit's gain, and why banding turned out to be a different bug

The least-squares fit in section 6 has a sharp edge of its own: when a cone set's
catches are highly correlated (human M and L cones overlap a lot; two custom cones
dragged close together on the spectrum bar overlap almost completely), the Gram
matrix `catches^T @ catches` becomes ill-conditioned, and the unconstrained
least-squares solution compensates with large, opposite-signed coefficients - measured
up to ~7x for the human baseline, and up to ~300x for two custom cone peaks only 5nm
apart. That gain amplifies *everything* passed through it, including small
floating-point noise from the reflectance solver's `[0, 1]` clipping on fully-saturated
colours - a latent bug that only shows up as visible banding for the right (or wrong)
cone configuration. `_fit_display_weights` now adds a small ridge penalty
(`_DISPLAY_WEIGHTS_RIDGE_FRACTION`) to bound this, trading a little reconstruction
accuracy for a hard cap on worst-case gain - see
`test_simulate.py::test_near_degenerate_custom_cones_do_not_blow_up_display_weights`.

That said, when banding was actually reported on the bundled colour wheel, the ridge
value in place at the time (`0.01`) was strong enough to fully suppress it - but
overshot, reintroducing a smaller version of the exact "1nm nudge causes a visible
colour shift" problem section 6 was written to fix (mean pixel diff on the garden
scene jumped from ~5/255 to ~16/255). Investigating why led to the actual primary
cause: the GUI's live preview (`main_window.py`) was quantizing colours to
`quantize_bits=5` (32 levels/channel) before running them through the pipeline, purely
for interactive speed - and that's coarse enough to visibly posterize a smooth
gradient on its own, independent of any gain in the display-weight fit. Raising it to
6 bits (the same precision already documented elsewhere as "visually indistinguishable
from full precision", and still fast enough for interactive dragging) fixed the
reported banding directly, which meant the ridge no longer needed to be strong enough
to *also* mask it - it was lowered back down to `0.001`, just enough to keep the
near-degenerate custom-cone case bounded. Lesson: a fitted, low-error model and a
lossy rendering shortcut downstream of it can each look fine in isolation and still
produce a visible artefact together - worth checking both ends before assuming either
one is "the" bug.

### 7. Auto-exposure, gamma, output

A mild auto-gain (`_auto_exposure`) rescales the image so the 99.5th-percentile pixel
lands near 1.0, capped at 4x gain and never *darkening* an image - this keeps
dichromat/achromat presets (whose single Blue or Green channel isn't an average of
multiple cones) from looking artificially dark purely as a side effect of the
3-channel folding above; it's a display convenience, not a physiological claim. The
result is clipped to `[0, 1]`, gamma-encoded back to sRGB, and rounded to `uint8`.

### 7b. Making a subtly different cone set easier to see

The "faithful colour" fit in section 6 is, by design, optimised to reconstruct the
*original photo* as well as this cone set's catches allow. That's exactly the right
goal for cone sets with fewer than 3 cones (dichromats, achromats), where it produces
genuine, meaningful colour confusion. But it has a side effect for cone sets with
*more* information than a photo needs: a tetrachromat's 4th cone, or a cone shifted
only slightly from human, turns out to be highly predictable from an ordinary human
trichromat's 3 catches (measured on this app's own calibration grid: even the bird
preset's most UV-shifted cone is ~99% predictable from the other three), because a
photo only ever encodes 3 real numbers per pixel in the first place. The faithful fit
uses that redundancy to reconstruct the original well, which is working as intended -
but it also means the extra/shifted cone's own distinguishing contribution to the
*display* ends up nearly invisible, not because that cone doesn't matter, but because
the fit was never asked to show it.

Three independent, off-by-default tools address "make that visible" without
inventing information a photo doesn't contain - each is a display/legibility choice
layered *after* the core cone-catch pipeline, not a change to what any vision model
can or can't distinguish:

**Display mode: "maximize spread" (`_fit_pca_display_weights`).** An alternative to
the faithful-colour fit: instead of least-squares-fitting to reconstruct the original
RGB, take the top `min(3, num_cones)` principal components of this cone set's *own*
catch variance over the calibration grid and map those directly to display channels
(for a single-cone model, the one component is broadcast to all 3 channels for true
grayscale, rather than an arbitrary single-channel tint). This deliberately does not
try to look like the original photo - it asks "of all the ways this cone set's catches
actually vary, which directions vary the most, and what does displaying *those* look
like?" instead. Not constrained to reproduce grey exactly (that guarantee is
specifically a faithful-colour concern), so a per-channel offset centres the
calibration grid's average colour at a usable mid-grey. Because showing something
other than the unmodified photo is the entire point, `is_human_baseline` is forced to
`False` under this mode even for the literal human cone peaks - the pixel-perfect
passthrough (section 6b) only makes sense for "faithful colour". See
`test_maximize_spread_mode_handles_every_cone_count` and
`test_maximize_spread_mode_is_never_treated_as_baseline_passthrough`.

**Cone-novelty overlay (`novelty_signal_from_linear_rgb`,
`simulate_novelty_overlay_srgb_image`, `novelty_heatmap_rgb`).** The closest thing to
"what does this cone actually contribute" this pipeline can honestly compute: fit a
least-squares affine map predicting this model's own catches from a fixed
human-trichromat reference's 3 catches, both over the same calibration grid
(`_fit_residual_predictor`); the leftover residual, divided by its own standard
deviation, is the "novelty signal" - in effect, "how far does this pixel's actual
catch fall from what an ordinary human's colour vision would have predicted, in units
of how much that residual normally varies." Displayed as a diverging false-colour
heatmap (amber = higher than predicted, violet = lower, neutral grey = fully
predictable) clipped at +/-2.5 standard deviations, since the underlying signal is
small by construction and needs deliberate exaggeration to be legible as an image at
all. **The honest caveat, stated plainly:** since an sRGB photo only ever encodes 3
real numbers per pixel and the reflectance model is linear in those 3 numbers almost
everywhere, this residual is necessarily small and is mostly driven by the
reflectance solver's `[0, 1]` clipping nonlinearity on saturated colours (section 4),
not by real, independently-measured ultraviolet (or other) reflectance a photo simply
never captured - see section 4b for the fuller version of that limitation. This view
exists to make an honestly-small signal *visible* rather than silently absorbed into
a colour-faithful reconstruction, not to claim it represents measured extra spectral
detail. It currently always visualises cone index 0 (the shortest-wavelength cone,
which - because `cone_peaks_nm` is sorted ascending - is the most human-shifted cone
in every bundled non-human preset except the pure dichromats, where all remaining
cones are roughly human-normal to begin with); showing every cone's residual, or
letting the user pick which one, would be a natural follow-up rather than a
correctness issue. See `test_bird_tetrachromat_novelty_signal_is_small_but_present`
and `test_human_baseline_has_no_novelty_signal` (nothing to compare the baseline
against itself, so it returns a flat, uninformative signal rather than a spurious
difference).

**Independent per-channel contrast stretch / saturation boost
(`stretch_contrast_per_channel`, `boost_saturation`).** Cheap, general-purpose
post-processing applied after auto-exposure and before the final clip/gamma-encode.
Unlike `_auto_exposure` (one shared, brighten-only gain across all 3 channels), the
per-channel stretch gives each channel its own low/high percentile anchor stretched
to fill `[0, 1]`, which can also reveal a subtle *tint* in the simulated output that a
shared gain would leave invisible (it changes how much of the display range is used,
not which colours are distinguishable). The saturation boost is a standard scale of
each pixel's colour distance from its own luma (Rec. 709 weights, in linear light).

All three are composable and off by default, so existing callers and the bundled
tests see unchanged behaviour unless they opt in. The contrast-stretch and
saturation-boost flags do not affect the human-baseline passthrough (a photo that's
supposed to be shown completely unmodified shouldn't be cosmetically altered either -
see `test_contrast_and_saturation_flags_do_not_affect_human_baseline_passthrough`),
whereas "maximize spread" *does* disable that passthrough, per above, since showing
something other than the original is the whole point of that specific mode.

## Performance: quantize-unique-colours, not a 3D LUT

Interactive pin dragging needs the whole pipeline above to re-run fast. Rather than
a 3D colour lookup table with trilinear interpolation (the more common approach for
this class of problem), `VisionModel.simulate_srgb_image()` quantizes the image to a
configurable bit depth per channel (default 6 bits = 64 levels = up to 262,144 unique
colours), runs the (cheap, matrix-multiply-only) pipeline once per *unique quantized
colour* via `numpy.unique(..., return_inverse=True)`, then scatters the results back
to full resolution using the inverse index array. This sidesteps LUT interpolation
error entirely (every unique colour gets an exact, not interpolated, answer) while
keeping the expensive step bounded regardless of image resolution. See
`test_simulate.py::test_quantized_matches_full_precision_closely` for the accuracy
check against unquantized output.

The GUI additionally downsamples the image for live preview (`PREVIEW_MAX_DIM = 480`)
and only renders at full resolution once, on "Save Simulated Image As...".

## Adding a new preset

Add one entry to the `PRESETS` dict in `core/presets.py` - a label, a tuple of cone
peak wavelengths (nm), a plain-language description, and a citation. Nothing else
needs to change: the GUI, the rendering pipeline, and the tests are all
preset-count-agnostic (`test_simulate.py` and `test_presets.py` are parametrised over
`PRESETS`).

## Known limitations / possible future work

- Full-resolution rendering blocks the UI thread briefly (well under a second for a
  typical photo in testing, but a very large image could stutter). Moving it to a
  `QThread` would fix this without changing any of `core/`.
- The bird/tetrachromat and dichromat rendering rules are one reasonable choice among
  several possible false-colour mappings; a "swap which cones map to which channel"
  option would be a natural GUI extension.
- No project-wide packaging/installer (e.g. PyInstaller) yet for non-technical users -
  currently requires a Python environment.
- Structural colour / iridescence (angle-dependent thin-film interference, as in many
  starlings, hummingbirds, and beetles) is not modelled at all - the whole pipeline
  assumes a single, viewing-angle-independent reflectance spectrum per pixel, which a
  flat photo simply cannot contradict. Simulating iridescence would require input data
  this app doesn't take today (e.g. multiple photos of the same subject from different
  angles/lighting), not just a different colour transform.
- No near-IR cone support (e.g. goldfish, ~750nm) yet - straightforward to add, same
  approach as the existing UV cone, just extending the wavelength range in the other
  direction. Accepting real UV/near-IR photographs as extra input channels (rather
  than only ever extrapolating from visible RGB) would be a genuine accuracy upgrade
  for both ends of the spectrum. See section 4b.
- Thermal/pit-organ-style "infrared vision" (pit vipers, vampire bats) is a distinct,
  not-yet-built feature, not an extension of the cone-vision pipeline - it senses
  emitted heat, not reflected light, so it would need actual thermal-camera input and
  a separate, much simpler false-colour-by-temperature mode. See section 4b.
- The cone-novelty overlay (section 7b) only ever visualises cone index 0's residual.
  Letting the user pick which cone (or showing all of them, e.g. as separate tabs or a
  small multiple) would be a natural follow-up, especially for models with more than
  one meaningfully non-human cone.
