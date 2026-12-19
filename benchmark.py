"""Time the C++ solvers against the same algorithms in NumPy. Run on an idle machine."""
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import time
from pathlib import Path

import numpy as np

from mrirecon import recon
from mrirecon.simulate import fft2c, ifft2c, simulate


def numpy_cg(y, maps, mask, iterations, l2):
    adjoint = lambda k: (maps.conj() * ifft2c(k * mask)).sum(0)
    x, r = np.zeros(mask.shape, complex), adjoint(y)
    p, rr = r, np.vdot(r, r).real
    for _ in range(iterations):
        ap = adjoint(fft2c(maps * p)) + l2 * p
        alpha = rr / np.vdot(p, ap).real
        x, r = x + alpha * p, r - alpha * ap
        rr, previous = np.vdot(r, r).real, rr
        p = r + rr / previous * p
    return x


def haar_prox(x, lam, shift, levels=4):
    w = np.roll(x, (-shift[0], -shift[1]), (0, 1))
    details = []
    for _ in range(levels):
        a, b, d, e = w[::2, ::2], w[::2, 1::2], w[1::2, ::2], w[1::2, 1::2]
        details.append([(a - b + d - e) / 2, (a + b - d - e) / 2, (a - b - d + e) / 2])
        w = (a + b + d + e) / 2
    for bands in reversed(details):
        h, v, g = (c * np.maximum(1 - lam / np.maximum(np.abs(c), 1e-30), 0) for c in bands)
        out = np.empty((2 * w.shape[0], 2 * w.shape[1]), complex)
        out[::2, ::2], out[::2, 1::2] = (w + h + v + g) / 2, (w - h + v - g) / 2
        out[1::2, ::2], out[1::2, 1::2] = (w + h - v - g) / 2, (w - h - v + g) / 2
        w = out
    return np.roll(w, shift, (0, 1))


def numpy_fista(y, maps, mask, iterations, lam):
    adjoint = lambda k: (maps.conj() * ifft2c(k * mask)).sum(0)
    x = z = adjoint(y)
    t, state, n = 1.0, 12345, mask.shape[0]
    for _ in range(iterations):
        state = (state * 1664525 + 1013904223) % 2**32
        new = haar_prox(z - adjoint(fft2c(maps * z) * mask - y), lam, ((state >> 8) % n, (state >> 20) % n))
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z, x, t = new + (t - 1) / t_new * (new - x), new, t_new
    return x


def median_ms(function, repeats=15):
    function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def main():
    scan = simulate(2_000_000, 4)
    args = (scan.kspace, recon.estimate_maps(scan.kspace, scan.mask), scan.mask)
    rows = []
    for method, reference, compiled, options in (
        (f"CG-SENSE, {recon.CG['iterations']} iterations", numpy_cg, recon.cg_sense, recon.CG),
        (f"Wavelet FISTA, {recon.WAVELET['iterations']} iterations", numpy_fista, recon.wavelet, recon.WAVELET),
    ):
        np.testing.assert_allclose(compiled(*args), reference(*args, **options), atol=1e-9)
        rows.append({"method": method, "numpy_ms": median_ms(lambda: reference(*args, **options)),
                     "cpp_ms": median_ms(lambda: compiled(*args))})
        print(rows[-1])
    path = Path(__file__).parent / "results" / "benchmark.json"
    path.write_text(json.dumps({"coils": len(scan.kspace), "solvers": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
