"""Writes wood.png: a deterministic procedural wood-grain table texture (1024x1024 RGB)."""

import pathlib

import imageio
import numpy as np


def main():
    rng = np.random.default_rng(0)
    H = W = 1024
    y, x = np.mgrid[0:H, 0:W] / H
    n = np.zeros((H, W))  # low-frequency warp: sum of random sinusoids
    for k in range(12):
        fx, fy = rng.uniform(0.5, 6, 2)
        ph = rng.uniform(0, 2 * np.pi)
        n += 0.35 * np.sin(2 * np.pi * (fx * x + fy * y) + ph) / (k + 1)
    rings = np.sin(2 * np.pi * (18 * y + 1.8 * n + 0.15 * np.sin(2 * np.pi * 3 * x)))
    fine = rng.normal(0, 1, (H, W))
    fine = np.convolve(fine.ravel(), np.ones(9) / 9, mode="same").reshape(H, W)
    t = 0.5 + 0.25 * rings + 0.08 * fine
    base, dark = np.array([0.62, 0.45, 0.30]), np.array([0.42, 0.28, 0.17])
    img = dark + (base - dark) * np.clip(t, 0, 1)[..., None]
    out = pathlib.Path(__file__).with_name("wood.png")
    imageio.imwrite(out, (np.clip(img, 0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
