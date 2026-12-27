"""Normalisation, integral image and rectangle (Haar-like) features.

Paper section 2: the integral image lets any rectangle sum be computed with four lookups,
and every feature is a weighted sum of up to four such rectangle sums.
"""
import numpy as np


def normalize(imgs):
    """Per-window normalisation to mean 0 and standard deviation 1.

    imgs: (N, H, W) array of pixel values. Every window must go through this, both in
    training and in detection, so that lighting and contrast do not dominate.
    """
    x = imgs.astype(np.float32)
    mean = x.mean(axis=(1, 2), keepdims=True)
    std = x.std(axis=(1, 2), keepdims=True) + 1e-6
    return (x - mean) / std


def integral_images(imgs):
    """imgs: (N, H, W) -> (N, H+1, W+1); the first row and column are zeros."""
    N, H, W = imgs.shape
    ii = np.zeros((N, H + 1, W + 1), dtype=np.float32)
    ii[:, 1:, 1:] = imgs.cumsum(axis=1).cumsum(axis=2)
    return ii


def rect_sum(ii, x, y, w, h):
    """Sum of pixels in the rectangle with top-left (x, y), width w, height h (4 lookups)."""
    return ii[:, y + h, x + w] - ii[:, y, x + w] - ii[:, y + h, x] + ii[:, y, x]


def make_features(H=19, W=19):
    """List every rectangle feature that fits in an H x W window.

    Five basic types: two-rectangle (horizontal and vertical), three-rectangle (horizontal
    and vertical) and four-rectangle. For 19 x 19 this gives 63,960 features.

    Returns a dict of arrays, one row per feature and up to four rectangles per row
    (unused rectangles have zero weight): x, y, w, h, wt, and the flattened corner
    positions tl, tr, bl, br used by feature_matrix.

    IMPORTANT: a trained stage refers to features by their row number in this list, so
    this function must never change once cascades have been trained and saved.
    """
    types = [(2, 1, [1, -1]), (1, 2, [1, -1]),
             (3, 1, [1, -2, 1]), (1, 3, [1, -2, 1]),
             (2, 2, [1, -1, -1, 1])]               # (cells across, cells down, weights)
    rects = []
    for nx, ny, wts in types:
        for cw in range(1, W // nx + 1):            # width of one cell
            for ch in range(1, H // ny + 1):        # height of one cell
                for y in range(0, H - ny * ch + 1):
                    for x in range(0, W - nx * cw + 1):
                        r, k = [], 0
                        for j in range(ny):
                            for i in range(nx):
                                r.append((x + i * cw, y + j * ch, cw, ch, wts[k])); k += 1
                        rects.append(r)
    nf = len(rects)
    f = {k: np.zeros((nf, 4), dtype=np.int32) for k in ("x", "y", "w", "h")}
    f["wt"] = np.zeros((nf, 4), dtype=np.float32)
    for n, r in enumerate(rects):
        for k, (x, y, w, h, wt) in enumerate(r):
            f["x"][n, k], f["y"][n, k], f["w"][n, k], f["h"][n, k], f["wt"][n, k] = x, y, w, h, wt
    s = W + 1
    f["tl"] = f["y"] * s + f["x"]
    f["tr"] = f["y"] * s + f["x"] + f["w"]
    f["bl"] = (f["y"] + f["h"]) * s + f["x"]
    f["br"] = (f["y"] + f["h"]) * s + f["x"] + f["w"]
    return f


def feature_matrix(ii, feats, chunk=1000):
    """Value of every feature on every window.

    ii: (N, H+1, W+1) integral images. Returns F of shape (n_features, N). Each rectangle
    sum is br - tr - bl + tl on the flattened integral image (the paper's "4 + 1 - (2 + 3)").
    """
    N = ii.shape[0]
    iif = ii.reshape(N, -1)
    nf = len(feats["wt"])
    F = np.empty((nf, N), dtype=np.float32)
    for s in range(0, nf, chunk):
        e = min(s + chunk, nf)
        acc = np.zeros((e - s, N), dtype=np.float32)
        for r in range(4):
            S = (iif[:, feats["br"][s:e, r]] - iif[:, feats["tr"][s:e, r]]
                 - iif[:, feats["bl"][s:e, r]] + iif[:, feats["tl"][s:e, r]])
            acc += feats["wt"][s:e, r][:, None] * S.T
        F[s:e] = acc
    return F


def subset(feats, idx):
    """Keep only the features whose row numbers are in idx (e.g. the ones a stage selected)."""
    return {k: v[idx] for k, v in feats.items()}
