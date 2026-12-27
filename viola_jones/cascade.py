"""Attentional cascade: stacking stages, mining negatives, training and scoring.

Paper section 4 (the cascade is a degenerate decision tree: a window must pass every stage)
and 4.1 (each stage is trained on the negatives that the previous stages let through).
"""
import gc
import pickle

import numpy as np

from .adaboost import presort, stage_pass, train_stage
from .data import random_patches
from .features import feature_matrix, integral_images, normalize


def save_cascade(cascade, path):
    """Save a list of stages. (Only load pickle files you created yourself.)"""
    with open(path, "wb") as fh:
        pickle.dump(cascade, fh)


def load_cascade(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def cascade_pass(cascade, windows, feats):
    """True for each raw window (N, 19, 19) that survives every stage so far.

    Only the windows still alive are evaluated at each stage, which is what makes it fast.
    """
    if len(cascade) == 0:
        return np.ones(len(windows), dtype=bool)
    ii = integral_images(normalize(windows))
    alive = np.arange(len(windows))                      # indices still in the race
    for st in cascade:
        if len(alive) == 0:
            break
        alive = alive[stage_pass(st, ii[alive], feats)]  # keep only those that pass this stage
    out = np.zeros(len(windows), dtype=bool)
    out[alive] = True
    return out


def get_negatives(cascade, cbcl_negs, cifar_imgs, n_want, feats, batch=20000, max_batches=60, rng=None):
    """Non-face windows that survive the cascade so far: the dataset's own non-faces first,
    then random windows mined from extra face-free images until n_want are found (or the
    batch limit is reached). Returns (windows, message)."""
    rng = np.random.default_rng() if rng is None else rng
    cbcl_keep = cbcl_negs[cascade_pass(cascade, cbcl_negs, feats)]
    kept, total = [cbcl_keep], len(cbcl_keep)
    tried = kept_c = b = 0
    while total < n_want and b < max_batches:
        cand = random_patches(cifar_imgs, batch, rng=rng)    # fresh random windows
        surv = cand[cascade_pass(cascade, cand, feats)]
        kept.append(surv); total += len(surv)
        tried += batch; kept_c += len(surv); b += 1
    out = np.concatenate(kept)
    out = out[rng.permutation(len(out))[:n_want]]
    msg = f"CBCL survivors {len(cbcl_keep)}/{len(cbcl_negs)}"
    if tried:
        msg += f" | CIFAR survivors {kept_c}/{tried} ({kept_c / tried:.4f} of random windows)"
    return out, msg


def train_cascade(face_tr, face_val, non_tr, non_val, bg_train, bg_val, feats, rng,
                  n_tr_neg=3000, n_va_neg=1000, max_stages=8,
                  d_min=0.99, f_max=0.5, max_T=50, cascade=None, save_path=None,
                  min_tr_neg=500, min_va_neg=200):
    """Train stages one after another (paper Sec. 4.1) and return the list of stages.

    face_tr / face_val: face windows (N, 19, 19) for training and validation
    non_tr / non_val:   the dataset's own non-face windows for training and validation
    bg_train / bg_val:  pools of face-free images to mine extra negatives from
    cascade:            optionally continue from stages you already have
    save_path:          if given, the cascade is saved after every stage
    Stops early when fewer than min_tr_neg (training) or min_va_neg (validation) negatives
    survive the stages so far.
    """
    cascade = [] if cascade is None else list(cascade)
    for k in range(len(cascade) + 1, max_stages + 1):
        print(f"\n===== stage {k} =====")
        neg_tr, msg_tr = get_negatives(cascade, non_tr, bg_train, n_tr_neg, feats, rng=rng)
        neg_va, msg_va = get_negatives(cascade, non_val, bg_val, n_va_neg, feats, rng=rng)
        print("train negatives:", len(neg_tr), "|", msg_tr)
        print("valid negatives:", len(neg_va), "|", msg_va)
        if len(neg_tr) < min_tr_neg or len(neg_va) < min_va_neg:
            print("Too few negatives survive -> stopping here.")
            break

        # training set for this stage: all faces + the surviving negatives
        X = np.concatenate([face_tr, neg_tr])
        y = np.concatenate([np.ones(len(face_tr)), np.zeros(len(neg_tr))]).astype(int)
        ii = integral_images(normalize(X))
        F = feature_matrix(ii, feats)
        order = presort(F)

        # validation set for this stage
        Xv = np.concatenate([face_val, neg_va])
        yv = np.concatenate([np.ones(len(face_val)), np.zeros(len(neg_va))]).astype(int)
        iiv = integral_images(normalize(Xv))

        st = train_stage(F, order, y, iiv, yv, feats, d_min=d_min, f_max=f_max, max_T=max_T)
        cascade.append(st)
        print("features in this stage:", len(st["alpha"]))
        print("cascade so far -> share of validation faces kept:",
              round(cascade_pass(cascade, face_val, feats).mean(), 3))

        if save_path:
            save_cascade(cascade, save_path)
        del F, order, ii
        gc.collect()
    return cascade


def survivors_by_stage(cascade, windows, feats):
    """How many windows enter each stage and how many are still alive after it."""
    ii = integral_images(normalize(windows))
    alive = np.arange(len(windows)); counts = []; entered = []
    for st in cascade:
        entered.append(len(alive))
        alive = alive[stage_pass(st, ii[alive], feats)]
        counts.append(len(alive))
    return entered, counts


def report(cas, faces, nonfaces, feats, name):
    """Detection rate, false-positive rate and average features evaluated per non-face window."""
    ef, cf = survivors_by_stage(cas, faces, feats)
    en, cn = survivors_by_stage(cas, nonfaces, feats)
    T = [len(st["alpha"]) for st in cas]
    print(f"{name}: detection {cf[-1]/len(faces):.3f} | false-pos {cn[-1]/len(nonfaces):.4f} | "
          f"avg features per non-face window {sum(e*t for e, t in zip(en, T))/len(nonfaces):.1f}")
