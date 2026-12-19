"""Image quality measured against the noise-free, fully sampled image."""
import numpy as np
from scipy.ndimage import gaussian_filter


def nmse(image, truth):
    return float(((image - truth) ** 2).sum() / (truth**2).sum())


def psnr(image, truth):
    return float(10 * np.log10(truth.max() ** 2 / ((image - truth) ** 2).mean()))


def ssim(image, truth):
    image, truth = image.astype(float), truth.astype(float)
    blur = lambda x: gaussian_filter(x, 1.5, truncate=3.5)
    c1, c2 = (0.01 * truth.max()) ** 2, (0.03 * truth.max()) ** 2
    mx, my = blur(image), blur(truth)
    vx, vy, cov = blur(image**2) - mx**2, blur(truth**2) - my**2, blur(image * truth) - mx * my
    return float((((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))).mean())


def all_metrics(image, truth):
    return {"psnr": psnr(image, truth), "ssim": ssim(image, truth), "nmse": nmse(image, truth)}
