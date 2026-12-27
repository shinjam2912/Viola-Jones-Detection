"""Sliding-window face detection over a whole photo (paper section 5).

The cascade judges one 19x19 window. To find faces of any size and position the photo is
scanned at many positions and shrunk repeatedly; overlapping hits are then grouped, and only
groups with enough hits are kept as faces.
"""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .cascade import cascade_pass


def load_gray(path, max_side=640):
    """Load a photo as grayscale (falls back to Pillow for formats OpenCV cannot read) and
    shrink it so that its longer side is at most max_side."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:                                          # OpenCV failed: try Pillow
        try:
            from PIL import Image, ImageOps
            g = np.array(ImageOps.exif_transpose(Image.open(path)).convert("L"))
        except Exception as e:
            raise FileNotFoundError(f"Cannot read {path}: {e}")
    f = max_side / max(g.shape)
    return cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else g


def extract_windows(gray, size=19, step=2):
    """Every size x size window, one per `step` pixels. Returns (windows, xs, ys)."""
    v = sliding_window_view(gray, (size, size))[::step, ::step]    # (rows, cols, size, size)
    ys, xs = np.meshgrid(np.arange(v.shape[0]) * step, np.arange(v.shape[1]) * step, indexing="ij")
    return v.reshape(-1, size, size), xs.ravel(), ys.ravel()


def scan(gray, cascade, feats, step=2, scale=1.25, chunk=20000):
    """Run the cascade on windows at every position and scale. Returns a list of
    (x, y, size) hits in the coordinates of the original photo."""
    if min(gray.shape[:2]) < 19:
        return []
    boxes, factor, img = [], 1.0, gray
    while True:
        wins, xs, ys = extract_windows(img, 19, step)
        keep = np.zeros(len(wins), dtype=bool)
        for s in range(0, len(wins), chunk):                        # chunks, to save memory
            keep[s:s + chunk] = cascade_pass(cascade, wins[s:s + chunk], feats)
        for x, y in zip(xs[keep], ys[keep]):                        # back to original-photo coordinates
            boxes.append((x * factor, y * factor, 19 * factor))
        factor *= scale
        w, h = int(gray.shape[1] / factor), int(gray.shape[0] / factor)
        if min(w, h) < 19:
            break
        img = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    return boxes


def merge_boxes(boxes, iou_thr=0.3, min_neighbors=3):
    """Group overlapping hits. Returns [((x1, y1, x2, y2), n_hits), ...] for groups with at
    least min_neighbors hits."""
    S = np.zeros((0, 5))                                # per group: summed x1, y1, x2, y2 and hit count
    for x, y, s in boxes:
        b = np.array([x, y, x + s, y + s], dtype=float)
        if len(S):
            C = S[:, :4] / S[:, 4:5]                    # current average box of every group
            iw = np.clip(np.minimum(C[:, 2], b[2]) - np.maximum(C[:, 0], b[0]), 0, None)
            ih = np.clip(np.minimum(C[:, 3], b[3]) - np.maximum(C[:, 1], b[1]), 0, None)
            inter = iw * ih
            union = (C[:, 2] - C[:, 0]) * (C[:, 3] - C[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            iou = inter / union                         # overlap of this hit with every group
            j = iou.argmax()
            if iou[j] > iou_thr:
                S[j] += np.append(b, 1)                 # join the best-overlapping group
                continue
        S = np.vstack([S, np.append(b, 1)])             # otherwise start a new group
    return [(S[k, :4] / S[k, 4], int(S[k, 4])) for k in range(len(S)) if S[k, 4] >= min_neighbors]


def detect(gray, cascade, feats, min_neighbors=10, step=2, scale=1.25):
    """Scan a grayscale photo and return the merged face boxes."""
    return merge_boxes(scan(gray, cascade, feats, step=step, scale=scale), min_neighbors=min_neighbors)


def draw(gray, merged, title=""):
    """Show the photo with the final boxes; the number above a box is how many hits formed it."""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 6)); plt.imshow(gray, cmap="gray")
    for (x1, y1, x2, y2), n in merged:
        plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2))
        plt.text(x1, y1 - 3, str(n), color="lime", fontsize=9)
    plt.title(title); plt.axis("off"); plt.show()
