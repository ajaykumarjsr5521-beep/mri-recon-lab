# Parallel MRI Reconstruction Lab

A prototype that reconstructs MR images from undersampled, multi-coil k-space. Iterative solvers are
written in C++, a small U-Net is trained in PyTorch and run with ONNX Runtime, and every method is
scored on the same held-out scans.

**All data is simulated.** Nothing here has been tested on scanner data or patient images, and it is
not for clinical use.

The requirements, acceptance targets and design decisions are in [docs/SPEC.md](docs/SPEC.md). Each
requirement is linked to a test.

![Comparison of methods](results/comparison.png)

## Methods

| Method | What it does |
|---|---|
| Zero-filled | Inverse FFT of the sampled data with coil combination |
| CG-SENSE | Least-squares parallel imaging solved by conjugate gradients |
| Wavelet compressed sensing | FISTA with an L1 penalty on Haar wavelet coefficients |
| U-Net | Residual network that takes the zero-filled and CG-SENSE magnitude images |

## Results

Mean ± standard deviation over 100 test scans per condition. Higher PSNR and SSIM are better; lower
NMSE is better. R is the acceleration factor.

| Condition | Method | PSNR (dB) | SSIM | NMSE |
|---|---|---|---|---|
| R=4 | Zero-filled | 24.6 ± 1.0 | 0.604 ± 0.034 | 0.0348 |
| R=4 | CG-SENSE (C++) | 26.0 ± 0.9 | 0.465 ± 0.040 | 0.0250 |
| R=4 | Wavelet compressed sensing (C++) | 32.2 ± 0.7 | 0.804 ± 0.027 | 0.0059 |
| R=4 | U-Net after CG-SENSE | 35.3 ± 0.9 | 0.965 ± 0.005 | 0.0029 |
| R=6 | Zero-filled | 21.9 ± 1.0 | 0.571 ± 0.029 | 0.0643 |
| R=6 | CG-SENSE (C++) | 23.4 ± 1.1 | 0.442 ± 0.041 | 0.0456 |
| R=6 | Wavelet compressed sensing (C++) | 29.2 ± 1.2 | 0.829 ± 0.028 | 0.0122 |
| R=6 | U-Net after CG-SENSE | 33.2 ± 1.2 | 0.951 ± 0.008 | 0.0048 |
| R=4, noise above training range | Zero-filled | 23.8 ± 0.9 | 0.433 ± 0.032 | 0.0415 |
| R=4, noise above training range | CG-SENSE (C++) | 20.7 ± 0.9 | 0.316 ± 0.030 | 0.0846 |
| R=4, noise above training range | Wavelet compressed sensing (C++) | 24.8 ± 0.9 | 0.434 ± 0.037 | 0.0332 |
| R=4, noise above training range | U-Net after CG-SENSE | 31.8 ± 0.9 | 0.776 ± 0.064 | 0.0065 |

Scans where the U-Net had a higher SSIM than compressed sensing: 100/100 (R=4), 100/100 (R=6), 100/100 (R=4, noise above training range).

SSIM covers the whole image, including the empty background, so it rewards methods that remove background
noise. PSNR is the more balanced comparison here.

**Shepp-Logan phantom, R=4.** One scan of a shape that is not in the training data:

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Zero-filled | 23.0 | 0.592 |
| CG-SENSE (C++) | 26.0 | 0.460 |
| Wavelet compressed sensing (C++) | 34.0 | 0.856 |
| U-Net after CG-SENSE | 26.6 | 0.898 |

**On this shape the U-Net has a much lower PSNR than compressed sensing.** Its largest errors are at the bright
skull edge and inside the dark ventricles. It learned the look of the training phantoms and does not carry over
reliably to a different object, so the gains in the main table should not be expected on other kinds of image.

![Shepp-Logan comparison](results/shepp_logan.png)

**Speed.** Median time for one 128 x 128, 8-coil scan, single-threaded, against the same algorithm in
NumPy on the same machine:

| Solver | NumPy | C++ | Ratio |
|---|---|---|---|
| CG-SENSE, 5 iterations | 135 ms | 46 ms | 2.9x |
| Wavelet FISTA, 30 iterations | 793 ms | 245 ms | 3.2x |

The C++ FFT skips k-space rows that contain no samples; the NumPy version transforms every row. Both give the same
image to within 1e-9. Times vary between runs.

## How it works

1. **Simulation** (`simulate.py`): random head-like phantoms with texture, small lesions and a smooth
   phase are multiplied by eight coil sensitivities and transformed to k-space. The object is drawn on
   a 256 x 256 grid and reconstructed at 128 x 128, so the solver does not see its own model exactly.
   Complex Gaussian noise is added and phase-encode lines are removed at random, keeping the centre.
2. **Coil maps** (`recon.py`) are estimated from the sampled centre of k-space, not taken from the simulator.
3. **Solvers** (`cpp/`): `LinearOperator` and `Regulariser` are abstract interfaces, so a new scan model
   or penalty can be added without changing the solvers. The FFT is included, and pybind11 exposes
   the solvers to Python.
4. **Network** (`model.py`): 263,473 parameters, trained with an L1 loss on 1,200 scans at R=4 and R=6.
   The largest difference between the PyTorch and ONNX Runtime outputs was 8.3e-07.

Training, validation and test scans use separate random seeds. Solver settings were chosen on
40 validation scans, and the network weights were chosen by validation loss.

## Install and run

Needs Python 3.10 or later and a C++17 compiler (Visual Studio Build Tools, GCC or Clang).

```bash
pip install -e ".[dev]"
pytest -q

pip install -e ".[train]"        # only needed for training
python -m mrirecon tune          # choose solver settings
python -m mrirecon train         # train the U-Net and export it to ONNX
python -m mrirecon export        # repeat only the ONNX export from the saved checkpoint
python -m mrirecon evaluate      # recreate results/metrics.json and the figures
python benchmark.py              # recreate results/benchmark.json
```

On Windows, clone into a short path: a long one can exceed the linker's path limit.

## Tests

The tests check the C++ code against independent results: the adjoint against NumPy, the adjoint
identity, conjugate gradients against a direct matrix solve, and FISTA on a problem with a known
answer. They also cover invalid input, sampling masks, reproducibility and the trained network.

## Limitations

- Simulated 2D Cartesian data only: no motion, field inhomogeneity, relaxation or scanner file formats.
- The test phantoms come from the same generator as the training phantoms, so the main table shows
  performance on familiar data. The higher-noise and Shepp-Logan results are the harder checks,
  and the network does poorly on the second.
- The network works on magnitude images and does not enforce agreement with the measured k-space, so it could
  remove or invent small features.
- Image-quality scores do not show whether an image is good enough for diagnosis.
