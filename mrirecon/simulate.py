"""Simulated multi-coil Cartesian MRI acquisitions of random head-like phantoms."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

SIZE = 128          # reconstructed image size
FINE = 2 * SIZE     # the object is drawn on a finer grid than it is reconstructed on
COILS = 8


@dataclass
class Scan:
    kspace: np.ndarray  # (coils, n, n) undersampled, noisy
    mask: np.ndarray    # (n, n) True where sampled
    truth: np.ndarray   # (n, n) noise-free, fully sampled magnitude image


def fft2c(x):
    axes = (-2, -1)
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=axes), norm="ortho"), axes=axes)


def ifft2c(k):
    axes = (-2, -1)
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=axes), norm="ortho"), axes=axes)


def _grid(n):
    axis = (np.arange(n) - n / 2) / (n / 2)
    return np.meshgrid(axis, axis, indexing="ij")


def _ellipse(yy, xx, cy, cx, ry, rx, angle):
    c, s = np.cos(angle), np.sin(angle)
    u, v = (xx - cx) * c + (yy - cy) * s, -(xx - cx) * s + (yy - cy) * c
    return (u / rx) ** 2 + (v / ry) ** 2 <= 1


def random_phantom(rng, n=FINE):
    """Head outline, random tissue regions, small lesions, texture and a smooth phase."""
    yy, xx = _grid(n)
    ry, rx, tilt = rng.uniform(0.72, 0.88), rng.uniform(0.58, 0.74), rng.uniform(-0.2, 0.2)
    head = _ellipse(yy, xx, 0, 0, ry, rx, tilt)
    brain = _ellipse(yy, xx, 0, 0, ry * 0.9, rx * 0.88, tilt)
    image = np.where(head, rng.uniform(0.7, 1.0), 0.0)
    image[brain] = rng.uniform(0.3, 0.5)
    for _ in range(rng.integers(6, 13)):
        region = _ellipse(yy, xx, rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4),
                          rng.uniform(0.05, 0.28), rng.uniform(0.04, 0.2), rng.uniform(0, np.pi))
        image[region & brain] = rng.uniform(0.1, 0.8)
    for _ in range(rng.integers(3, 9)):
        lesion = _ellipse(yy, xx, rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4),
                          rng.uniform(0.012, 0.035), rng.uniform(0.012, 0.035), 0)
        image[lesion & brain] = rng.uniform(0.6, 1.0)
    texture = gaussian_filter(rng.standard_normal((n, n)), 3)
    image = np.clip(image * (1 + 0.04 * texture / texture.std()), 0, 1.2)
    a = rng.uniform(-1, 1, 5)
    return image * np.exp(1j * (a[0] + a[1] * xx + a[2] * yy + a[3] * xx * yy + a[4] * (xx**2 - yy**2)))


def coil_maps(rng, n=FINE, coils=COILS):
    """Smooth complex sensitivities around the head, scaled to unit sum of squares."""
    yy, xx = _grid(n)
    maps = []
    for c in range(coils):
        angle = 2 * np.pi * c / coils + rng.uniform(-0.1, 0.1)
        cy, cx, width = 1.1 * np.sin(angle), 1.1 * np.cos(angle), rng.uniform(0.7, 0.9)
        phase = rng.uniform(-np.pi, np.pi) + 0.8 * (np.cos(angle) * yy - np.sin(angle) * xx)
        maps.append(np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * width**2) + 1j * phase))
    maps = np.array(maps)
    return maps / np.sqrt((np.abs(maps) ** 2).sum(0))


def sampling_mask(rng, acceleration, n=SIZE):
    """Random phase-encode lines, denser near the centre, plus a fully sampled centre block."""
    lines, centre = round(n / acceleration), calibration_lines(acceleration)
    chosen = np.zeros(n, bool)
    chosen[n // 2 - centre // 2 : n // 2 + centre // 2] = True
    density = (1 - np.abs(np.arange(n) - n / 2) / (n / 2 + 1)) ** 2 * ~chosen
    chosen[rng.choice(n, lines - centre, replace=False, p=density / density.sum())] = True
    return np.repeat(chosen[:, None], n, axis=1)


def calibration_lines(acceleration):
    return 16 if acceleration <= 4 else 12


def simulate(seed, acceleration=4, noise=0.02, phantom=None):
    """Simulate one scan. `noise` is the standard deviation per complex component."""
    rng = np.random.default_rng(seed)
    image = random_phantom(rng) if phantom is None else phantom
    full = fft2c(image * coil_maps(rng))
    lo = (FINE - SIZE) // 2
    full = full[:, lo : lo + SIZE, lo : lo + SIZE] * (SIZE / FINE)
    truth = np.sqrt((np.abs(ifft2c(full)) ** 2).sum(0))
    mask = sampling_mask(rng, acceleration)
    noisy = full + noise * (rng.standard_normal(full.shape) + 1j * rng.standard_normal(full.shape))
    return Scan(noisy * mask, mask, truth)


def shepp_logan(n=FINE):
    """Standard modified Shepp-Logan phantom: a shape the model never sees in training."""
    table = [(1, .69, .92, 0, 0, 0), (-.8, .6624, .874, 0, -.0184, 0), (-.2, .11, .31, .22, 0, -18),
             (-.2, .16, .41, -.22, 0, 18), (.1, .21, .25, 0, .35, 0), (.1, .046, .046, 0, .1, 0),
             (.1, .046, .046, 0, -.1, 0), (.1, .046, .023, -.08, -.605, 0),
             (.1, .023, .023, 0, -.606, 0), (.1, .023, .046, .06, -.605, 0)]
    yy, xx = _grid(n)
    image = np.zeros((n, n))
    for value, rx, ry, cx, cy, deg in table:
        image[_ellipse(-yy, xx, cy, cx, ry, rx, np.deg2rad(deg))] += value
    return np.clip(image, 0, None).astype(complex)
