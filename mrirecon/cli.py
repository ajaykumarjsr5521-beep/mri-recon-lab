"""Command line: python -m mrirecon tune | train | export | evaluate"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from . import recon
from .metrics import all_metrics, nmse
from .simulate import shepp_logan, simulate

RESULTS = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT = RESULTS / "unet.pt"
# Seed ranges never overlap, so no phantom appears in more than one split.
TRAIN, VALIDATION, TEST = 0, 1_000_000, 2_000_000
ACCELERATIONS = (4, 6)
METHODS = ("zero_filled", "cg_sense", "wavelet", "unet")


def save(name, value):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=2) + "\n")


def _tune_one(seed):
    scan = simulate(seed, ACCELERATIONS[seed % 2])
    maps = recon.estimate_maps(scan.kspace, scan.mask)
    score = lambda image: nmse(np.abs(image), scan.truth)
    out = {}
    for it, l2 in product((5, 10, 20, 40), (1e-3, 1e-2, 3e-2, 1e-1)):
        out[f"cg {it} {l2}"] = score(recon.cg_sense(scan.kspace, maps, scan.mask, iterations=it, l2=l2))
    for it, lam in product((30, 60, 100), (2e-3, 5e-3, 1e-2, 2e-2, 4e-2)):
        out[f"wavelet {it} {lam}"] = score(recon.wavelet(scan.kspace, maps, scan.mask, iterations=it, lam=lam))
    return out


def tune(args):
    """Choose solver settings by mean NMSE on validation scans."""
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_tune_one, range(VALIDATION, VALIDATION + args.scans)))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    best = {m: min((k for k in mean if k.startswith(m)), key=mean.get) for m in ("cg", "wavelet")}
    save("tuning.json", {"scans": args.scans, "best": best, "mean_nmse": mean})
    print(best)


def _pair(seed):
    rng = np.random.default_rng([seed, 7])
    scan = simulate(seed, ACCELERATIONS[seed % 2], rng.uniform(0.01, 0.03))
    return recon.network_input(scan), scan.truth[None].astype(np.float32)


def dataset(start, count, workers):
    with ProcessPoolExecutor(workers) as pool:
        x, y = zip(*pool.map(_pair, range(start, start + count), chunksize=8))
    return np.stack(x), np.stack(y)


def train(args):
    import torch
    from .model import UNet

    torch.manual_seed(0)
    xt, yt = map(torch.from_numpy, dataset(TRAIN, args.scans, args.workers))
    xv, yv = map(torch.from_numpy, dataset(VALIDATION, args.validation, args.workers))
    print("data ready", tuple(xt.shape), flush=True)
    model = UNet()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = args.epochs * -(-len(xt) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps)
    best, history, start = float("inf"), [], time.time()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for index in torch.randperm(len(xt)).split(args.batch):
            x, y = xt[index], yt[index]
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            loss = (model(x) - y).abs().mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(index)
        model.eval()
        with torch.no_grad():
            val = float(np.mean([(model(a) - b).abs().mean().item() for a, b in zip(xv.split(1), yv.split(1))]))
        history.append({"epoch": epoch + 1, "train_l1": total / len(xt), "validation_l1": val})
        print(history[-1], f"{time.time() - start:.0f}s", flush=True)
        if val < best:
            best = val
            state = {k: v.clone() for k, v in model.state_dict().items()}
    RESULTS.mkdir(exist_ok=True)
    torch.save({"state": state, "history": history, "train_scans": args.scans,
                "validation_scans": args.validation}, CHECKPOINT)
    export(args)


def remove_metadata(path):
    """The exporter records source paths and stack traces from this computer. Do not publish them."""
    import onnx

    model = onnx.load(str(path))
    graph = model.graph
    for item in (model, graph, *graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer):
        del item.metadata_props[:]
    onnx.save(model, str(path))


def export(args):
    """Convert the saved checkpoint to ONNX and compare the two on validation scans."""
    import torch
    from .model import UNet

    saved = torch.load(CHECKPOINT, weights_only=True)
    model = UNet()
    model.load_state_dict(saved["state"])
    model.eval()
    x = torch.from_numpy(np.stack([_pair(VALIDATION + i)[0] for i in range(8)]))
    torch.onnx.export(model, (x[:2],), str(RESULTS / "unet.onnx"), input_names=["input"], output_names=["output"],
                      dynamic_shapes={"x": {0: torch.export.Dim("batch")}}, dynamo=True, external_data=False)
    remove_metadata(RESULTS / "unet.onnx")
    from .infer import UNetReconstructor
    with torch.no_grad():
        reference = model(x).numpy()
    difference = float(np.abs(UNetReconstructor().run(x.numpy()) - reference).max())
    save("training.json", {"train_scans": saved["train_scans"], "validation_scans": saved["validation_scans"],
                           "parameters": sum(p.numel() for p in model.parameters()),
                           "onnx_max_difference": difference, "history": saved["history"]})
    print("ONNX vs PyTorch, largest difference:", difference)


def reconstruct_all(scan, unet):
    maps = recon.estimate_maps(scan.kspace, scan.mask)
    out = {m: np.abs(getattr(recon, m)(scan.kspace, maps, scan.mask)) for m in METHODS[:3]}
    out["unet"] = unet(scan)
    return out


_unet = None


def _evaluate_one(job):
    global _unet
    from .infer import UNetReconstructor
    _unet = _unet or UNetReconstructor(threads=1)
    seed, acceleration, noise = job
    scan = simulate(seed, acceleration, noise)
    return {m: all_metrics(i, scan.truth) for m, i in reconstruct_all(scan, _unet).items()}


def evaluate(args):
    """Score every method on test scans that were not used for tuning or training."""
    conditions = {"R=4": (4, 0.02), "R=6": (6, 0.02), "R=4, noise above training range": (4, 0.05)}
    report = {"test_scans_per_condition": args.scans, "conditions": {}}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, (acceleration, noise) in conditions.items():
            rows = list(pool.map(_evaluate_one, [(TEST + i, acceleration, noise) for i in range(args.scans)]))
            table = {m: {k: {"mean": float(np.mean([r[m][k] for r in rows])), "std": float(np.std([r[m][k] for r in rows]))}
                         for k in ("psnr", "ssim", "nmse")} for m in METHODS}
            wins = sum(r["unet"]["ssim"] > r["wavelet"]["ssim"] for r in rows)
            report["conditions"][name] = {"noise": noise, "methods": table, "unet_beats_wavelet_ssim": wins}

    from .infer import UNetReconstructor
    unet = UNetReconstructor()
    logan = simulate(TEST - 1, 4, 0.02, shepp_logan())
    report["shepp_logan_R=4"] = {m: all_metrics(i, logan.truth) for m, i in reconstruct_all(logan, unet).items()}
    save("metrics.json", report)
    figure(simulate(TEST, 4), unet, "random phantom, R = 4", "comparison.png")
    figure(logan, unet, "Shepp-Logan phantom (not in training), R = 4", "shepp_logan.png")
    for name, condition in report["conditions"].items():
        print(name, {m: {k: round(v["mean"], 4) for k, v in s.items()} for m, s in condition["methods"].items()})
    print("Shepp-Logan", report["shepp_logan_R=4"])


def figure(scan, unet, title, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images = {"Reference": scan.truth, **reconstruct_all(scan, unet)}
    names = {"zero_filled": "Zero-filled", "cg_sense": "CG-SENSE (C++)", "wavelet": "Wavelet CS (C++)", "unet": "U-Net"}
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), layout="constrained")
    for column, (key, image) in enumerate(images.items()):
        label = names.get(key, key)
        if key in names:
            m = all_metrics(image, scan.truth)
            label += f"\nPSNR {m['psnr']:.1f} dB, SSIM {m['ssim']:.3f}"
        axes[0, column].imshow(image, cmap="gray", vmin=0, vmax=scan.truth.max())
        axes[0, column].set_title(label, fontsize=10)
        if key in names:
            error = axes[1, column].imshow(np.abs(image - scan.truth), cmap="inferno", vmin=0, vmax=0.2)
    axes[1, 0].imshow(scan.mask, cmap="gray", interpolation="nearest")
    axes[1, 0].set_title("Sampled k-space lines", fontsize=10)
    for ax in axes.flat:
        ax.set_axis_off()
    fig.colorbar(error, ax=axes[1, :], label="absolute error", shrink=0.8)
    fig.suptitle(title)
    fig.savefig(RESULTS / filename, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(prog="mrirecon", description=__doc__)
    commands = parser.add_subparsers(required=True)
    for function, scans in ((tune, 40), (train, 1200), (export, 0), (evaluate, 100)):
        p = commands.add_parser(function.__name__)
        p.add_argument("--scans", type=int, default=scans)
        p.add_argument("--workers", type=int, default=6)
        if function is train:
            p.add_argument("--validation", type=int, default=100)
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--batch", type=int, default=8)
        p.set_defaults(run=function)
    args = parser.parse_args()
    args.run(args)
