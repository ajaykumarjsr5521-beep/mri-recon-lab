"""Checks the recorded results against the targets in docs/SPEC.md."""
import json
import subprocess
import sys

import pytest

from mrirecon import cli


def load(name):
    path = cli.RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} has not been generated yet")
    return json.loads(path.read_text())


def mean(condition, method, metric):
    return load("metrics.json")["conditions"][condition]["methods"][method][metric]["mean"]


@pytest.mark.req("SIM-3")
def test_splits_do_not_overlap():
    used = load("training.json")
    assert cli.TRAIN + used["train_scans"] <= cli.VALIDATION
    assert cli.VALIDATION + max(used["validation_scans"], load("tuning.json")["scans"]) <= cli.TEST - 1


@pytest.mark.req("AI-1")
def test_onnx_matches_pytorch():
    assert load("training.json")["onnx_max_difference"] < 1e-4


@pytest.mark.req("AI-2")
def test_inference_does_not_import_pytorch():
    code = "import sys, mrirecon.infer; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.req("RES-1")
def test_enough_test_scans():
    assert load("metrics.json")["test_scans_per_condition"] >= 100


@pytest.mark.parametrize("condition", [pytest.param("R=4", marks=pytest.mark.req("RES-2")),
                                       pytest.param("R=6", marks=pytest.mark.req("RES-3"))])
def test_unet_beats_compressed_sensing(condition):
    assert mean(condition, "unet", "ssim") > mean(condition, "wavelet", "ssim")


@pytest.mark.req("RES-4")
def test_unet_copes_with_extra_noise():
    condition = "R=4, noise above training range"
    assert mean(condition, "unet", "nmse") < mean(condition, "cg_sense", "nmse")


@pytest.mark.req("RES-5")
def test_cpp_is_at_least_twice_as_fast():
    for row in load("benchmark.json")["solvers"]:
        assert row["numpy_ms"] >= 2 * row["cpp_ms"], row["method"]
