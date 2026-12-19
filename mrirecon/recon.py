"""Reconstruction methods. The iterative solvers run in C++ (see cpp/)."""
import numpy as np

from . import _core
from .simulate import ifft2c

# Chosen on validation scans by `python -m mrirecon tune`; see results/tuning.json.
CG = {"iterations": 5, "l2": 1e-2}
WAVELET = {"iterations": 30, "lam": 1e-2}


def estimate_maps(kspace, mask):
    """Estimate coil sensitivities from the fully sampled centre of k-space."""
    n = kspace.shape[-1]
    sampled = mask[:, 0]
    half = 0
    while half < n // 2 and sampled[n // 2 + half] and sampled[n // 2 - half - 1]:
        half += 1
    if half < 2:
        raise ValueError("k-space needs a fully sampled centre to estimate coil maps")
    window = np.zeros(n)
    window[n // 2 - half : n // 2 + half] = np.hanning(2 * half + 2)[1:-1]
    low = ifft2c(kspace * np.outer(window, window))
    return low / np.maximum(np.sqrt((np.abs(low) ** 2).sum(0)), 1e-12)


def zero_filled(kspace, maps, mask):
    return _core.adjoint(kspace, maps, mask)


def cg_sense(kspace, maps, mask, **options):
    return _core.cg_sense(kspace, maps, mask, **{**CG, **options})


def wavelet(kspace, maps, mask, **options):
    return _core.fista_wavelet(kspace, maps, mask, **{**WAVELET, **options})


def network_input(scan):
    """Two-channel magnitude input for the U-Net: zero-filled and CG-SENSE images."""
    maps = estimate_maps(scan.kspace, scan.mask)
    images = [zero_filled(scan.kspace, maps, scan.mask), cg_sense(scan.kspace, maps, scan.mask)]
    return np.abs(np.stack(images)).astype(np.float32)
