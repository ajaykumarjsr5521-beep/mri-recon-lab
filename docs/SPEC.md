# Specification

**Goal:** a prototype that reconstructs MR images from undersampled multi-coil k-space, and shows with
measurements whether a learned method improves on classical ones.

**How this spec is used.** Every requirement has an ID and an acceptance criterion. Each test names the
requirement it checks with `@pytest.mark.req("ID")`, and `tests/test_traceability.py` fails if a
requirement has no test or a test names an unknown requirement.

**History.** The simulator and solvers (SIM, REC) were written first and this spec was added afterwards.
The result targets (RES) were fixed while the network was still training, before any test scan had been
scored. A target that is missed is reported as missed; it is not changed to fit the result.

RES-5 was missed at the first measurement: C++ CG-SENSE was 1.7x faster than NumPy, not 2x. The target was kept.
Profiling showed that most of the time went on transforming k-space rows with no samples, and skipping them met it.

## Scope

In scope: simulated 2D Cartesian scans, 8 coils, 128 x 128 images, acceleration R=4 and R=6.

Out of scope: real scanner or patient data, 3D and non-Cartesian sampling, motion, clinical use.

## Requirements

### Simulation

| ID | Requirement | Acceptance criterion |
|---|---|---|
| SIM-1 | Scans are reproducible | The same seed gives identical k-space; different seeds give different objects |
| SIM-2 | Sampling follows the acceleration factor | The mask has round(128 / R) lines and a fully sampled centre |
| SIM-3 | Test data stays unseen | Training, validation and test seed ranges do not overlap |

### Reconstruction (C++)

| ID | Requirement | Acceptance criterion |
|---|---|---|
| REC-1 | The scan model is implemented correctly | The adjoint matches NumPy to 1e-12 and satisfies the adjoint identity |
| REC-2 | CG-SENSE solves its equations | It matches a direct matrix solve to 1e-8 |
| REC-3 | Wavelet FISTA is correct and denoises | It recovers a known image to 1e-10 without a penalty, and at least halves the error on a noisy smooth image |
| REC-4 | Invalid input is rejected | Wrong shapes or sizes raise `ValueError` |
| REC-5 | Iterative methods are useful | Both have lower NMSE than zero-filled on a reference scan |

### AI inference

| ID | Requirement | Acceptance criterion |
|---|---|---|
| AI-1 | The exported model is faithful | ONNX Runtime and PyTorch outputs differ by less than 1e-4 |
| AI-2 | Inference is lightweight | It runs without importing PyTorch |
| AI-3 | The network improves its input | Lower NMSE than CG-SENSE on a reference scan |

### Results

| ID | Requirement | Acceptance criterion |
|---|---|---|
| RES-1 | The evaluation is large enough | At least 100 test scans for every condition |
| RES-2 | The network is worth using at R=4 | Higher mean SSIM than wavelet compressed sensing |
| RES-3 | The network is worth using at R=6 | Higher mean SSIM than wavelet compressed sensing |
| RES-4 | The network copes with more noise than it was trained on | Lower mean NMSE than CG-SENSE with noise 0.05 |
| RES-5 | Writing the solvers in C++ pays off | Each is at least 2x faster than the same algorithm in NumPy |

## Design decisions

| Decision | Reason |
|---|---|
| Solvers depend on abstract `LinearOperator` and `Regulariser` classes | A new scan model or penalty needs no change to the solvers |
| Draw objects at 256 x 256, reconstruct at 128 x 128 | Avoids testing a solver on data made by its own exact model |
| Estimate coil maps from the scan | A real scan does not come with the true maps |
| Tune and select on validation scans only | Keeps the test scores honest |
| Train in PyTorch, run in ONNX Runtime | Inference does not need the training framework |
