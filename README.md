# Animal Vision Simulator

A desktop app that simulates how other animals - and human colour-blindness variants -
might see a photo, based on published cone photoreceptor sensitivities. Pick a built-in
preset (dog, cat, honeybee, a tetrachromatic bird, several human colour-blindness types)
or drag your own cone sliders to design a custom visual system from 1 to 4 cone types.

## What it solves

A photo shows a scene the way a typical human eye sees it. That makes it hard to picture
what a colour-blind person, a dog or a bee sees in the same place. This app recomputes the
photo from the cone sensitivities of the viewer you pick, so you can, for example, check
whether a chart still reads for someone with deuteranopia or see why a red toy is hard for
a dog to find in grass.

(See ARCHITECTURE.md for how the simulation actually works, and this file's
"How accurate is this?" section below for the honesty caveats.)

## Features

- **Built-in presets**: human trichromat baseline, protanopia, deuteranopia,
  tritanopia, achromatopsia, dog, cat, honeybee, and a tetrachromatic bird (blue tit).
- **Custom vision models**: choose 1-4 cone types and drag each one's peak sensitivity
  wavelength (300-700nm) as a pin on an interactive spectrum bar beneath the preview -
  the same direct-manipulation idea as a hue picker in an image editor, but positioned
  by wavelength.
- **Live preview**: the simulated image updates as you drag a pin (a fast, downsampled
  preview - full resolution is rendered on save).
- **Bundled sample images** so you can try the app immediately without finding your own
  photo, plus "Open Image..." for your own files.
- **Save Simulated Image As...** exports a full-resolution PNG/JPEG of the result.

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/tarka1939/Colour-space-correction-for-images.git
cd Colour-space-correction-for-images
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

On a minimal Linux install, Qt also needs the EGL library: `sudo apt install libegl1`.

## Running the app

```bash
python run.py
```

(or, after `pip install -e .`, just run `animal-vision-simulator` from anywhere.)

## Running the tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

The colour-science engine (`animal_vision/core/`) has no GUI dependency and is covered
by unit tests that don't require a display. The GUI tests use Qt's offscreen platform
plugin, so they need no display either, but they do need PySide6 and, on Linux, `libEGL`.
Without those, run only the engine tests:

```bash
python -m pytest tests/ -q --ignore=tests/test_gui_smoke.py
```

## How it works (short version)

1. Convert the photo's sRGB pixels to an estimated reflectance spectrum (300-700nm).
2. Compute how strongly each of the selected cone types would respond to that spectrum
   under a daylight-like illuminant, using the Govardovskii et al. (2000) visual
   pigment template to generate a sensitivity curve from just a peak wavelength.
3. Map those cone responses back onto your screen's three (R, G, B) channels using a
   simple, consistent rule: longest-wavelength cone -> Red, next -> Green, everything
   shorter -> Blue.

Full details, formulas, and citations are in **ARCHITECTURE.md**.

## How accurate is this?

This is an illustrative teaching/exploration tool, not a colorimetric measurement
instrument. A few things are worth knowing about:

- **The "Human (normal trichromat)" baseline is shown unmodified.** It's the photo
  exactly as it already is - which is correct, since an ordinary sRGB photo is by
  definition how a normal human already sees the scene. There's nothing to simulate
  for that one preset; it exists as the fixed reference point every other preset is
  a genuine difference *from*. (Nudging any pin even slightly off the baseline switches
  to the real, approximate pipeline described below - see ARCHITECTURE.md if you're
  curious why an untouched baseline needs a special case at all.)
- **Structural colour / iridescence is out of scope.** Some animals (many starlings,
  grackles, mynas, hummingbirds, beetles) look almost black under flat lighting but
  flash vivid, saturated colour from a different angle or under a flash - that's
  thin-film interference in the feather/exoskeleton structure, and it depends on the
  *geometry* of lighting and viewing angle, not on which wavelengths the object
  reflects. A single photo only ever captures one angle/lighting combination, so no
  amount of recolouring math can recover the "hidden" iridescent colours from it -
  that information was never captured in the first place. This is a different
  limitation from the UV one below: UV is about a receptor seeing wavelengths a camera
  didn't record; iridescence is about all viewers (human or animal) needing information
  a flat photo structurally cannot contain.
- **Cameras don't see ultraviolet.** Bees and birds have cone types sensitive to UV
  wavelengths a normal photo simply never recorded. For those presets, the app
  estimates a plausible reflectance spectrum from the visible-light RGB values and
  holds it flat below 400nm rather than inventing UV detail it has no basis for. The
  overall colour *shifts* these presets show (e.g. bees being red-blind, or purple
  flowers reading as pale blue-green to a bee) are real, well-documented effects of
  the cone sensitivities involved - but any fine UV pattern on a real object (like a
  flower's nectar guides) will not show up unless you feed the app a photo that
  actually captured UV.
- **Screens only have three channels.** For 4-cone (tetrachromatic) presets like the
  bird, a real tetrachromat's colour space is inherently 4-dimensional; the app folds
  the two shortest-wavelength cones together to fit your screen's RGB, which is a
  rendering compromise, not a claim about how the animal actually experiences colour.

## Project structure

```
animal_vision/
  core/     colour-science engine (no GUI dependency)
    cmf.py        CIE colour-matching functions + illuminant + sRGB<->XYZ helpers
    cones.py      Govardovskii visual pigment template
    presets.py    built-in animal/human vision presets
    spectral.py   sRGB -> estimated reflectance spectrum
    simulate.py   full pipeline: cone catches -> display RGB
  gui/      PySide6 desktop application
    app.py, main_window.py, widgets.py
assets/samples/   bundled, synthetically-generated sample images
scripts/          one-off utility scripts (e.g. regenerating sample images)
tests/            pytest test suite
run.py            convenience launcher
```

See **ARCHITECTURE.md** for a deeper walkthrough aimed at someone opening this
project for the first time, and **CHANGELOG.md** for what's changed over time.

