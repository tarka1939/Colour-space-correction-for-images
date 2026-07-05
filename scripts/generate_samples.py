"""Generate the small set of bundled, license-free sample images used by the app.

These are synthetic/drawn images (not photographs), so there is no copyright question
about redistributing them in the repository. Run this script to (re)create
`assets/samples/*.png`:

    python scripts/generate_samples.py
"""

from __future__ import annotations

import colorsys
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
SAMPLES_DIR = os.path.join(REPO_ROOT, "assets", "samples")


def make_color_wheel(size: int = 512) -> Image.Image:
    """Hue/saturation wheel: angle = hue, radius = saturation, value fixed at 1."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = cy = size / 2
    dx, dy = xx - cx, yy - cy
    radius = np.sqrt(dx**2 + dy**2) / (size / 2)
    angle = (np.arctan2(dy, dx) + math.pi) / (2 * math.pi)

    hsv = np.zeros((size, size, 3), dtype=np.float64)
    hsv[..., 0] = angle
    hsv[..., 1] = np.clip(radius, 0, 1)
    hsv[..., 2] = 1.0

    rgb = np.zeros_like(hsv)
    for j in range(size):
        for i in range(size):
            rgb[j, i] = colorsys.hsv_to_rgb(hsv[j, i, 0], hsv[j, i, 1], hsv[j, i, 2])
    mask = radius > 1.0
    rgb[mask] = 1.0  # white background outside the circle

    img = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")
    return img


def make_color_checker(cols: int = 6, rows: int = 4, cell: int = 100) -> Image.Image:
    """A small Macbeth-chart-like grid: saturated hues, pastels, skin-ish tones, and a grayscale ramp."""
    swatches = []
    for i in range(cols * (rows - 1)):
        hue = i / (cols * (rows - 1))
        r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.9)
        swatches.append((int(r * 255), int(g * 255), int(b * 255)))
    # Final row: grayscale ramp, 0 -> 255.
    for i in range(cols):
        v = int(255 * i / (cols - 1))
        swatches.append((v, v, v))

    img = Image.new("RGB", (cols * cell, rows * cell), "white")
    draw = ImageDraw.Draw(img)
    for idx, color in enumerate(swatches):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * cell
        draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=color)
    return img


def make_garden_scene(width: int = 640, height: int = 480) -> Image.Image:
    """A simple synthetic garden: sky, grass, and a few flowers in varied hues.

    Deliberately drawn (not photographed) so the file is license-free, and deliberately
    colourful/varied so it's a decent stress test across the bundled animal presets.
    """
    img = Image.new("RGB", (width, height))
    pixels = np.zeros((height, width, 3), dtype=np.uint8)

    horizon = int(height * 0.55)
    for y in range(horizon):
        t = y / max(horizon - 1, 1)
        top = np.array([120, 170, 235])
        bottom = np.array([210, 230, 245])
        pixels[y, :] = (top * (1 - t) + bottom * t).astype(np.uint8)
    for y in range(horizon, height):
        t = (y - horizon) / max(height - horizon - 1, 1)
        top = np.array([90, 150, 60])
        bottom = np.array([50, 100, 35])
        pixels[y, :] = (top * (1 - t) + bottom * t).astype(np.uint8)

    img = Image.fromarray(pixels, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Sun.
    draw.ellipse([width - 110, 30, width - 30, 110], fill=(255, 244, 180))

    # Flowers: a ring of petals + a contrasting centre, scattered across the grass.
    rng = np.random.default_rng(42)
    petal_colors = [
        (255, 90, 90),  # red
        (255, 170, 40),  # orange
        (255, 230, 60),  # yellow
        (200, 90, 220),  # purple/violet
        (255, 255, 255),  # white
        (255, 120, 190),  # pink
    ]
    center_colors = [(120, 60, 10), (100, 40, 100), (80, 60, 10)]

    for _ in range(26):
        cx = rng.integers(20, width - 20)
        cy = rng.integers(horizon + 15, height - 15)
        petal_r = rng.integers(10, 20)
        petal_color = tuple(int(v) for v in petal_colors[rng.integers(0, len(petal_colors))])
        center_color = tuple(int(v) for v in center_colors[rng.integers(0, len(center_colors))])
        for k in range(6):
            angle = 2 * math.pi * k / 6
            px = cx + math.cos(angle) * petal_r * 0.9
            py = cy + math.sin(angle) * petal_r * 0.9
            draw.ellipse([px - petal_r, py - petal_r, px + petal_r, py + petal_r], fill=petal_color)
        cr = max(petal_r // 2, 5)
        draw.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=center_color)

    return img


def main() -> None:
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    wheel = make_color_wheel(512)
    wheel.save(os.path.join(SAMPLES_DIR, "color_wheel.png"))

    checker = make_color_checker()
    checker.save(os.path.join(SAMPLES_DIR, "color_checker.png"))

    garden = make_garden_scene()
    garden.save(os.path.join(SAMPLES_DIR, "garden_scene.png"))

    print(f"Wrote sample images to {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
