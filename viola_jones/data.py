"""Data helpers: train/validation split, face augmentation, random non-face patches."""
import cv2
import numpy as np


def split(arr, frac_val=0.2, rng=None):
    """Random split into (train, validation). Split faces BEFORE adding mirror images, so a
    mirrored copy of a training face never ends up in validation."""
    rng = np.random.default_rng() if rng is None else rng
    idx = rng.permutation(len(arr)); k = int(len(arr) * frac_val)
    return arr[idx[k:]], arr[idx[:k]]


def augment(imgs, copies=1, seed=0):
    """Altered copies of 19x19 uint8 faces: random rotation (+-8 deg), zoom (0.9-1.15),
    shift (+-1.5 px), sometimes blur, sometimes one-sided lighting."""
    r = np.random.default_rng(seed)
    out = []
    for im in imgs:
        for _ in range(copies):
            M = cv2.getRotationMatrix2D((9, 9), r.uniform(-8, 8), r.uniform(0.9, 1.15))  # rotate, zoom
            M[:, 2] += r.uniform(-1.5, 1.5, 2)                                           # shift (pixels)
            a = cv2.warpAffine(im, M, (19, 19), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            if r.random() < 0.4:                                                         # slight blur
                a = cv2.GaussianBlur(a, (3, 3), r.uniform(0.4, 0.9))
            if r.random() < 0.4:                                                         # one-sided lighting
                ramp = np.linspace(1 - r.uniform(0, .3), 1 + r.uniform(0, .3), 19)
                a = a * (ramp if r.random() < .5 else ramp[::-1])[None, :]
            out.append(a.clip(0, 255).astype(np.uint8))
    return np.array(out)


def random_patches(images, n, size=19, rng=None):
    """n random size x size windows cut from a pool of grayscale images (any size >= `size`),
    using random square crops that are shrunk to size x size. Nearly flat patches are skipped."""
    rng = np.random.default_rng() if rng is None else rng
    out = []
    while len(out) < n:
        im = images[rng.integers(len(images))]
        s = rng.integers(size, min(im.shape[:2]) + 1)               # crop side between `size` and the image side
        y = rng.integers(0, im.shape[0] - s + 1)
        x = rng.integers(0, im.shape[1] - s + 1)
        patch = cv2.resize(im[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)
        if patch.std() > 1.0:
            out.append(patch)
    return np.array(out)
