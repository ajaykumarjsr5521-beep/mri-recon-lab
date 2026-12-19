"""U-Net inference with ONNX Runtime. PyTorch is not needed here."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .recon import network_input

MODEL = Path(__file__).resolve().parent.parent / "results" / "unet.onnx"


class UNetReconstructor:
    def __init__(self, path=MODEL, threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, scan):
        return self.run(network_input(scan)[None])[0, 0]

    def run(self, batch):
        return self.session.run(None, {"input": np.asarray(batch, np.float32)})[0]
