import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # repo root
import numpy as np
from viola_jones.features import make_features
from viola_jones.adaboost import presort, train_stage
from viola_jones.features import normalize, integral_images, feature_matrix
from viola_jones.detect import scan, merge_boxes, detect
rng = np.random.default_rng(0)
feats = make_features(19, 19)

def make_faces(n):
    a = rng.normal(150, 12, (n, 19, 19)); a[:, 5:9, 3:16] -= 70; a[:, 13:16, 6:13] -= 40
    return a.clip(0, 255).astype(np.uint8)
def make_non(n):
    a = rng.normal(120, 40, (n, 19, 19))
    for i in range(n):
        if rng.random() < 0.5:
            r0, c0 = rng.integers(0, 13), rng.integers(0, 5); a[i, r0:r0+4, c0:c0+13] -= rng.uniform(30, 70)
    return a.clip(0, 255).astype(np.uint8)

faces, non = make_faces(300), make_non(500)
X = np.concatenate([faces, non]); y = np.r_[np.ones(300), np.zeros(500)].astype(int)
ii = integral_images(normalize(X)); F = feature_matrix(ii, feats)
stage = train_stage(F, presort(F), y, ii, y, feats, d_min=0.99, f_max=0.2, max_T=6, verbose=False)
print("stage features:", len(stage["alpha"]))

# merge_boxes on hand-made hits: one cluster of 5 jittered boxes + two isolated hits
hits = [(100 + d, 100 + e, 40) for d, e in [(0, 0), (2, 1), (-1, 2), (1, -2), (3, 0)]] + [(10, 10, 20), (200, 30, 25)]
m = merge_boxes(hits, min_neighbors=3)
print("merge_boxes:", [(np.round(b, 1).tolist(), n) for b, n in m])
assert len(m) == 1 and m[0][1] == 5
assert len(merge_boxes(hits, min_neighbors=1)) == 3

# plant a 19x19 face at a known place in a noisy photo and check where the hits are
photo = rng.normal(120, 30, (100, 140)).clip(0, 255).astype(np.uint8)
photo[40:59, 60:79] = make_faces(1)[0]
raw = scan(photo, [stage], feats, step=1)
print("raw hits:", len(raw))
near = [h for h in raw if abs(h[0] - 60) <= 3 and abs(h[1] - 40) <= 3 and abs(h[2] - 19) < 1]
print("hits at the planted spot at scale 1:", len(near))
assert len(near) >= 1
print("hit positions sample:", [(round(x), round(y), round(s)) for x, y, s in raw[:8]])
print("detect at min_neighbors=1:", [(np.round(b, 0).tolist(), n) for b, n in detect(photo, [stage], feats, min_neighbors=1, step=1)][:5])

# a 2x-enlarged face must be found at a larger scale (box size about 38)
photo2 = rng.normal(120, 30, (100, 140)).clip(0, 255).astype(np.uint8)
photo2[30:68, 50:88] = np.kron(make_faces(1)[0], np.ones((2, 2), dtype=np.uint8))
raw2 = scan(photo2, [stage], feats, step=1)
big = [h for h in raw2 if h[2] > 30]
print("hits with box size > 30:", len(big), [(round(x), round(y), round(s)) for x, y, s in big[:5]])
assert any(abs(x - 50) < 8 and abs(y - 30) < 8 for x, y, s in big)
print("SCAN TESTS PASSED")
