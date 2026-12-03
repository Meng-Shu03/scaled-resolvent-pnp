import numpy as np
try:
    from skimage.metrics import structural_similarity as ssim
except (ImportError, ValueError):
    # CPU smoke-test environments may contain a binary-incompatible skimage.
    # Keep the official metric when available and use a dependency-free,
    # channel-wise global SSIM fallback otherwise.
    ssim = None

def eval_psnr(im1, im2):
    data_range=1
    mse = np.mean((im1.astype(float) - im2.astype(float)) ** 2)
    return 10 * np.log10((data_range ** 2) / mse)

def eval_ssim(im1, im2):
    data_range = 1 
    if ssim is not None:
        return ssim(im1 = im1, im2 = im2, data_range = data_range, channel_axis = 0)
    x = np.asarray(im1, dtype=float)
    y = np.asarray(im2, dtype=float)
    if x.ndim == 2:
        x, y = x[None, ...], y[None, ...]
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    values = []
    for xc, yc in zip(x, y):
        mx, my = xc.mean(), yc.mean()
        vx, vy = ((xc - mx) ** 2).mean(), ((yc - my) ** 2).mean()
        cov = ((xc - mx) * (yc - my)).mean()
        values.append((2 * mx * my + c1) * (2 * cov + c2) /
                      ((mx * mx + my * my + c1) * (vx + vy + c2)))
    return float(np.mean(values))
