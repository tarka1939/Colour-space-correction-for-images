"""Built-in vision presets: human colour-blindness variants and animal cone sets.

Every preset is just a list of cone peak wavelengths (lambda-max, nm), sorted from
shortest to longest. The rendering pipeline in `simulate.py` treats all of them
uniformly regardless of species, so adding a new preset is just adding an entry here.

All peak wavelengths below are approximate, rounded values drawn from the published
literature (see each preset's `citation`). Real individual animals/pigments vary; the
goal here is an illustrative, order-of-magnitude-correct simulation, not a
species-specific colorimetric standard.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    cone_peaks_nm: tuple[float, ...]  # ascending order not required; pipeline sorts internally
    description: str
    citation: str


PRESETS: dict[str, Preset] = {
    "human_trichromat": Preset(
        key="human_trichromat",
        label="Human (normal trichromat)",
        cone_peaks_nm=(420.0, 530.0, 560.0),
        description="Typical human S/M/L cone peaks. Used as the visual 'baseline' the other presets are compared against.",
        citation="Approximate values consistent with Stockman & Sharpe (2000) cone fundamentals.",
    ),
    "protanopia": Preset(
        key="protanopia",
        label="Human: Protanopia (no L cone)",
        cone_peaks_nm=(420.0, 530.0),
        description="Red-green colour blindness caused by a missing/non-functional long-wavelength (L, 'red') cone.",
        citation="Classic dichromacy model; L-cone loss.",
    ),
    "deuteranopia": Preset(
        key="deuteranopia",
        label="Human: Deuteranopia (no M cone)",
        cone_peaks_nm=(420.0, 560.0),
        description="Red-green colour blindness caused by a missing/non-functional medium-wavelength (M, 'green') cone. The most common form of colour blindness.",
        citation="Classic dichromacy model; M-cone loss.",
    ),
    "tritanopia": Preset(
        key="tritanopia",
        label="Human: Tritanopia (no S cone)",
        cone_peaks_nm=(530.0, 560.0),
        description="Rare blue-yellow colour blindness caused by a missing/non-functional short-wavelength (S, 'blue') cone.",
        citation="Classic dichromacy model; S-cone loss.",
    ),
    "achromatopsia": Preset(
        key="achromatopsia",
        label="Human: Achromatopsia (rod monochromacy)",
        cone_peaks_nm=(500.0,),
        description="Complete colour blindness (very rare); vision driven by a single rod-like photoreceptor type, rendered here as full grayscale.",
        citation="Rod peak sensitivity ~498-507nm.",
    ),
    "dog": Preset(
        key="dog",
        label="Dog",
        cone_peaks_nm=(429.0, 555.0),
        description="Dichromatic vision (similar to human deuteranopia): sees blues/yellows well but confuses reds and greens.",
        citation="Neitz, Geist & Jacobs (1989); canine S ~429nm, L ~555nm.",
    ),
    "cat": Preset(
        key="cat",
        label="Cat",
        cone_peaks_nm=(450.0, 556.0),
        description="Dichromatic vision with a shorter-wavelength S cone than dogs; muted, less saturated colour discrimination overall.",
        citation="Approximate dichromatic basis from cat cone electrophysiology studies (~450 & ~556nm).",
    ),
    "honeybee": Preset(
        key="honeybee",
        label="Honeybee",
        cone_peaks_nm=(344.0, 436.0, 544.0),
        description="Trichromatic, but shifted into the ultraviolet: bees see UV-blue-green and are blind to red. Many flowers have UV patterns ('nectar guides') invisible to us but bold to bees.",
        citation="Peitsch et al. (1992) Apis mellifera photoreceptors: UV ~344nm, blue ~436nm, green ~544nm.",
    ),
    "bird_tetrachromat": Preset(
        key="bird_tetrachromat",
        label="Bird (tetrachromat, e.g. blue tit)",
        cone_peaks_nm=(371.0, 448.0, 502.0, 563.0),
        description="Four cone types including a UV/violet-sensitive one, giving birds an extra dimension of colour vision humans lack entirely.",
        citation="Hart, Partridge, Cuthill & Bennett (2000) blue tit (Cyanistes/Parus caeruleus) cone peaks.",
    ),
}

DEFAULT_PRESET_KEY = "human_trichromat"

# Cap enforced by the pipeline & GUI for custom (slider-driven) vision models.
MIN_CUSTOM_CONES = 1
MAX_CUSTOM_CONES = 4
