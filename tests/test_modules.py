import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # repo root
import numpy as np, time, os, tempfile
import matplotlib; matplotlib.use("Agg")
from viola_jones.features import normalize, integral_images, rect_sum, make_features, feature_matrix, subset
from viola_jones.adaboost import presort, best_weak, adaboost, stage_scores, evaluate, choose_cutoff, train_stage, stage_pass
from viola_jones.data import split, augment, random_patches
from viola_jones.cascade import cascade_pass, get_negatives, train_cascade, survivors_by_stage, report, save_cascade, load_cascade
from viola_jones.detect import extract_windows, scan, merge_boxes, detect, draw, load_gray

rng = np.random.default_rng(0)

# ---- 1. feature count and integral image ----
feats = make_features(19, 19)
print("1. number of features:", len(feats["wt"]), "(your notebook printed 63960)")
assert len(feats["wt"]) == 63960
imgs = rng.integers(0, 256, (5, 19, 19)).astype(np.uint8)
x = normalize(imgs); ii = integral_images(x)
assert np.allclose(rect_sum(ii, 3, 4, 6, 5), x[:, 4:9, 3:9].sum(axis=(1, 2)), atol=1e-3)
print("   integral image / rect_sum match brute force")

# ---- 2. feature_matrix against a direct computation ----
F = feature_matrix(ii, feats)
for j in rng.choice(len(feats["wt"]), 30, replace=False):
    for n in range(5):
        v = 0.0
        for r in range(4):
            if feats["wt"][j, r] != 0:
                xx, yy, ww, hh = (feats[k][j, r] for k in ("x", "y", "w", "h"))
                v += feats["wt"][j, r] * x[n, yy:yy + hh, xx:xx + ww].sum()
        assert abs(F[j, n] - v) < 1e-3, (j, n, F[j, n], v)
print("2. feature_matrix matches direct rectangle sums (30 random features x 5 windows)")

# ---- 3. synthetic faces / non-faces ----
def make_faces(n):
    a = rng.normal(150, 12, (n, 19, 19))
    a[:, 5:9, 3:16] -= 70          # dark eye band
    a[:, 13:16, 6:13] -= 40        # darker mouth
    return a.clip(0, 255).astype(np.uint8)
def make_non(n, size=19):
    a = rng.normal(120, 40, (n, size, size))
    for i in range(n):                       # half of the non-faces contain a face-like dark band somewhere
        if rng.random() < 0.5:
            r0, c0 = rng.integers(0, size - 6), rng.integers(0, size - 14)
            a[i, r0:r0 + 4, c0:c0 + 13] -= rng.uniform(30, 70)
    return a.clip(0, 255).astype(np.uint8)

faces, non = make_faces(600), make_non(900)
f_tr, f_val = split(faces, rng=np.random.default_rng(1)); n_tr, n_val = split(non, rng=np.random.default_rng(2))
print("3. split shapes:", f_tr.shape, f_val.shape, n_tr.shape, n_val.shape)
aug = augment(f_tr[:10], copies=2); assert aug.shape == (20, 19, 19) and aug.dtype == np.uint8
print("   augment ok:", aug.shape)

# ---- 4. best_weak against brute force ----
X = np.concatenate([f_tr, n_tr]); y = np.concatenate([np.ones(len(f_tr)), np.zeros(len(n_tr))]).astype(int)
iiX = integral_images(normalize(X)); FX = feature_matrix(iiX, feats); order = presort(FX)
w = rng.random(len(y)); w /= w.sum()
b = best_weak(FX, order, y, w)
def brute(f, y, w):
    vals = np.unique(f); best = (np.inf, None, None)
    for th in (vals[:-1] + vals[1:]) / 2:
        for p in (1, -1):
            h = (p * f < p * th).astype(int); e = w[h != y].sum()
            if e < best[0]: best = (e, th, p)
    return best
for j in [b["j"], 123, 40000]:
    be = brute(FX[j], y, w)
    fast = best_weak(FX[j:j + 1], order[j:j + 1], y, w)
    assert abs(be[0] - fast["err"]) < 1e-9, (j, be, fast)
print("4. best_weak matches brute force; best feature", b["j"], "error", round(b["err"], 3))

# ---- 5. AdaBoost, stage training ----
t0 = time.time()
st = adaboost(FX, order, y, T=3, verbose=False)
X_val = np.concatenate([f_val, n_val]); y_val = np.concatenate([np.ones(len(f_val)), np.zeros(len(n_val))]).astype(int)
ii_val = integral_images(normalize(X_val))
det, fp = evaluate(st, ii_val, y_val, feats)
print(f"5. adaboost T=3: validation detection {det:.2f}, false-pos {fp:.2f} ({time.time()-t0:.0f}s)")
assert det > fp
stg = train_stage(FX, order, y, ii_val, y_val, feats, d_min=0.99, f_max=0.5, max_T=10, verbose=False)
keep = stage_pass(stg, ii_val, feats)
print(f"   train_stage: {len(stg['alpha'])} features, cutoff {stg['thr']:.2f}, "
      f"val detection {keep[y_val==1].mean():.2f}, false-pos {keep[y_val==0].mean():.2f}")
assert keep[y_val == 1].mean() >= 0.98

# ---- 6. cascade helpers and a tiny training run ----
bg = make_non(300, size=40)
assert cascade_pass([], non, feats).all()
neg, msg = get_negatives([stg], n_tr, bg, 100, feats, batch=2000, max_batches=3, rng=np.random.default_rng(3))
print("6. get_negatives:", len(neg), "|", msg)
tmp = tempfile.mkdtemp(); path = os.path.join(tmp, "c.pkl")
casc = train_cascade(f_tr, f_val, n_tr, n_val, bg[:200], bg[200:], feats, np.random.default_rng(4),
                     n_tr_neg=200, n_va_neg=60, max_stages=3, max_T=12, save_path=path,
                     min_tr_neg=50, min_va_neg=30)
print("   train_cascade produced", len(casc), "stage(s)")
c2 = load_cascade(path); assert len(c2) == len(casc)
assert np.array_equal(cascade_pass(casc, faces, feats), cascade_pass(c2, faces, feats))
report(casc, f_val, n_val, feats, "tiny cascade")
en, cn = survivors_by_stage(casc, n_val, feats); print("   entered/alive per stage:", en, cn)

# ---- 7. scanning a synthetic photo with one planted face ----
photo = rng.normal(120, 30, (120, 160)).clip(0, 255).astype(np.uint8)
face = make_faces(1)[0]
big = np.kron(face, np.ones((2, 2), dtype=np.uint8))      # a 38x38 face
photo[40:78, 60:98] = big
wins, xs, ys = extract_windows(photo, 19, 2); print("7. windows at scale 1:", wins.shape)
t0 = time.time(); raw = scan(photo, casc, feats); merged = merge_boxes(raw, min_neighbors=2)
print(f"   scan: {len(raw)} raw hits -> {len(merged)} boxes ({time.time()-t0:.1f}s); top counts:",
      sorted([n for _, n in merged], reverse=True)[:3])
m2 = detect(photo, casc, feats, min_neighbors=2); assert len(m2) == len(merged)
assert scan(photo[:10, :10], casc, feats) == []
draw(photo, merged, "test")
import cv2
cv2.imwrite(os.path.join(tmp, "p.png"), photo); g = load_gray(os.path.join(tmp, "p.png")); assert g.shape == photo.shape
print("   detect, draw, load_gray ok")
print("ALL CHECKS PASSED")
