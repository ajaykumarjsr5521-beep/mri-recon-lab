import numpy as np
import pytest

from mrirecon import _core, recon
from mrirecon.infer import MODEL
from mrirecon.metrics import nmse, psnr, ssim
from mrirecon.simulate import calibration_lines, fft2c, ifft2c, sampling_mask, simulate


@pytest.fixture(scope="module")
def scan():
    return simulate(123, acceleration=4, noise=0.02)


def random_problem(n=16, coils=3, seed=0):
    rng = np.random.default_rng(seed)
    noise = lambda *shape: rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    maps = noise(coils, n, n)
    maps /= np.sqrt((abs(maps) ** 2).sum(0))
    mask = np.repeat(rng.random(n) < 0.6, n).reshape(n, n)
    return noise(n, n), noise(coils, n, n), maps, mask


@pytest.mark.req("REC-1")
def test_cpp_adjoint_matches_numpy():
    _, y, maps, mask = random_problem()
    expected = (maps.conj() * ifft2c(y * mask)).sum(0)
    np.testing.assert_allclose(_core.adjoint(y, maps, mask), expected, atol=1e-12)


@pytest.mark.req("REC-1")
def test_adjoint_identity():
    x, y, maps, mask = random_problem()
    left = np.vdot(fft2c(maps * x) * mask, y)
    assert left == pytest.approx(np.vdot(x, _core.adjoint(y, maps, mask)))


@pytest.mark.req("REC-2")
def test_cg_matches_direct_solve():
    n, l2 = 8, 0.05
    _, y, maps, mask = random_problem(n)
    columns = [(maps.conj() * ifft2c(mask * fft2c(maps * e.reshape(n, n)))).sum(0).ravel() for e in np.eye(n * n)]
    right = (maps.conj() * ifft2c(y * mask)).sum(0).ravel()
    expected = np.linalg.solve(np.array(columns).T + l2 * np.eye(n * n), right).reshape(n, n)
    np.testing.assert_allclose(_core.cg_sense(y, maps, mask, 200, l2), expected, atol=1e-8)


@pytest.mark.req("REC-3")
def test_fista_without_penalty_recovers_fully_sampled_image():
    x, _, maps, mask = random_problem()
    full = np.ones_like(mask)
    np.testing.assert_allclose(_core.fista_wavelet(fft2c(maps * x), maps, full, 5, 0.0, 3), x, atol=1e-10)


@pytest.mark.req("REC-3")
def test_fista_reduces_noise_in_smooth_image():
    _, y, maps, mask = random_problem(32)
    full = np.ones_like(mask)
    x = np.ones((32, 32), complex)
    noisy = fft2c(maps * x) + 0.1 * y
    error = lambda lam: np.linalg.norm(_core.fista_wavelet(noisy, maps, full, 30, lam, 4) - x)
    assert error(0.2) < 0.5 * error(0.0)


@pytest.mark.req("REC-4")
@pytest.mark.parametrize("bad", ["shape", "size", "mask"])
def test_invalid_input_is_rejected(bad):
    n = 12 if bad == "size" else 16
    k = np.zeros((2, n, n), complex)
    maps = np.zeros((3, n, n), complex) if bad == "shape" else k
    mask = np.ones((n, n - 1 if bad == "mask" else n), bool)
    with pytest.raises(ValueError):
        _core.cg_sense(k, maps, mask)


@pytest.mark.req("SIM-2")
@pytest.mark.parametrize("acceleration", [4, 6])
def test_mask_has_requested_lines_and_centre(acceleration):
    lines = sampling_mask(np.random.default_rng(0), acceleration)[:, 0]
    half = calibration_lines(acceleration) // 2
    assert lines.sum() == round(128 / acceleration)
    assert lines[64 - half : 64 + half].all()


@pytest.mark.req("SIM-1")
def test_simulation_is_reproducible_and_seeds_differ(scan):
    again = simulate(123, acceleration=4, noise=0.02)
    np.testing.assert_array_equal(scan.kspace, again.kspace)
    assert not np.array_equal(scan.truth, simulate(124).truth)


def test_metrics_on_perfect_and_worse_images(scan):
    assert nmse(scan.truth, scan.truth) == 0
    assert ssim(scan.truth, scan.truth) == pytest.approx(1)
    assert psnr(scan.truth + 0.01, scan.truth) > psnr(scan.truth + 0.1, scan.truth)


@pytest.mark.req("REC-5")
def test_iterative_methods_beat_zero_filled(scan):
    maps = recon.estimate_maps(scan.kspace, scan.mask)
    error = lambda f: nmse(np.abs(f(scan.kspace, maps, scan.mask)), scan.truth)
    assert error(recon.cg_sense) < error(recon.zero_filled)
    assert error(recon.wavelet) < error(recon.zero_filled)


@pytest.mark.req("AI-3")
@pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet")
def test_unet_beats_its_cg_sense_input(scan):
    from mrirecon.infer import UNetReconstructor
    assert nmse(UNetReconstructor()(scan), scan.truth) < nmse(recon.network_input(scan)[1], scan.truth)
