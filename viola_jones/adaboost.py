"""Weak classifiers, AdaBoost, and one cascade stage.

Paper section 3 (AdaBoost, Table 1) and section 4.1 (a stage is an AdaBoost classifier
trained by adding features until its detection / false-positive targets are met).

A trained stage is a plain dict of arrays:
    j       row numbers of the chosen features in the list from features.make_features
    theta   threshold of each chosen feature
    parity  +1 means "face if f < theta", -1 means "face if f > theta"
    alpha   voting power of each chosen feature
    thr     (added by train_stage) cutoff on the weighted vote
"""
import numpy as np

from .features import feature_matrix, subset


def presort(F, chunk=2000):
    """For each feature (row of F), the order of the windows from smallest to largest value."""
    if F.shape[1] >= 65536:
        raise ValueError("presort stores indices as uint16: use fewer than 65,536 windows")
    order = np.empty(F.shape, dtype=np.uint16)
    for s in range(0, F.shape[0], chunk):
        order[s:s + chunk] = np.argsort(F[s:s + chunk], axis=1)
    return order


def best_weak(F, order, y, w, chunk=1000):
    """Over ALL features, find the (feature, theta, parity) with the lowest weighted error.

    F: (n_features, N) feature table, order: presort(F), y: labels (1 face, 0 non-face),
    w: example weights. Uses cumulative sums over the sorted values (paper Sec. 3.1), so every
    possible threshold of every feature is checked in one pass.
    """
    T_pos = w[y == 1].sum(); T_neg = w[y == 0].sum()
    best = dict(err=np.inf)
    for s in range(0, F.shape[0], chunk):
        e = min(s + chunk, F.shape[0])
        o = order[s:e].astype(np.intp)
        Fs = np.take_along_axis(F[s:e], o, axis=1)        # feature values, sorted per row
        ws, ys = w[o], y[o]                               # weights and labels in that order
        S_pos = np.cumsum(ws * ys, axis=1)                # weight of faces at or below position i
        S_neg = np.cumsum(ws * (1 - ys), axis=1)          # weight of non-faces at or below i
        err_below = S_neg + (T_pos - S_pos)               # rule "face if f < theta"  -> parity +1
        err_above = S_pos + (T_neg - S_neg)               # rule "face if f > theta"  -> parity -1
        errs = np.stack([err_below[:, :-1], err_above[:, :-1]])   # threshold sits between i and i+1
        errs[:, Fs[:, 1:] == Fs[:, :-1]] = np.inf         # cannot split two equal values
        k, row, pos = np.unravel_index(errs.argmin(), errs.shape)
        if errs[k, row, pos] < best["err"]:
            best = dict(err=float(errs[k, row, pos]), j=s + row,
                        theta=float(0.5 * (Fs[row, pos] + Fs[row, pos + 1])),
                        parity=1 if k == 0 else -1)
    return best


def adaboost(F, order, y, T, verbose=True):
    """Plain AdaBoost (paper Table 1) for a fixed number of rounds T. Returns a stage dict
    without a cutoff; use train_stage for cascade stages."""
    l, m = (y == 1).sum(), (y == 0).sum()
    w = np.where(y == 1, 1 / (2 * l), 1 / (2 * m)).astype(np.float64)   # initial weights
    stage = dict(j=[], theta=[], parity=[], alpha=[])
    for t in range(T):
        w = w / w.sum()                                    # step 1: normalise weights
        b = best_weak(F, order, y, w)                      # steps 2-3: best feature, theta, parity, error
        eps = np.clip(b["err"], 1e-10, 1 - 1e-10)
        beta = eps / (1 - eps)
        alpha = np.log(1 / beta)
        h = (b["parity"] * F[b["j"]] < b["parity"] * b["theta"]).astype(int)   # votes of the chosen rule
        e = (h != y).astype(int)                           # e_i = 1 if wrong, 0 if right
        w = w * beta ** (1 - e)                            # step 4: shrink the weights of correct examples
        for k, v in (("j", b["j"]), ("theta", b["theta"]), ("parity", b["parity"]), ("alpha", alpha)):
            stage[k].append(v)
        if verbose:
            print(f"round {t+1}: feature {b['j']}, error {eps:.3f}, alpha {alpha:.2f}")
    return {k: np.array(v) for k, v in stage.items()}


def stage_scores(stage, ii, feats):
    """Sum of alpha_t * h_t(x) for every window (ii = integral images of the normalised windows)."""
    Fsel = feature_matrix(ii, subset(feats, stage["j"]))          # (T, N): only the chosen features
    p, th = stage["parity"][:, None], stage["theta"][:, None]
    H = (p * Fsel < p * th).astype(np.float32)                    # (T, N) votes
    return stage["alpha"] @ H                                     # (N,)


def evaluate(stage, ii, y, feats, thr=None):
    """(detection rate, false-positive rate) of a stage. Default cutoff: 1/2 * sum(alpha)."""
    s = stage_scores(stage, ii, feats)
    if thr is None:
        thr = 0.5 * stage["alpha"].sum()
    pred = s >= thr
    return pred[y == 1].mean(), pred[y == 0].mean()


def choose_cutoff(scores, y, d_min):
    """Highest cutoff that still keeps at least d_min of the real faces."""
    pos = np.sort(scores[y == 1])              # face scores, smallest first
    k = int(np.floor((1 - d_min) * len(pos)))  # how many faces we are allowed to lose
    return pos[k]                              # faces scoring >= this are kept


def train_stage(F, order, y, ii_val, y_val, feats, d_min=0.99, f_max=0.5, max_T=50, verbose=True):
    """Train one cascade stage (paper Sec. 4.1).

    Adds one AdaBoost round at a time, re-picks the cutoff so that at least d_min of the
    validation faces are kept, and stops as soon as the validation false-positive rate is
    <= f_max (max_T is only a safety cap). Returns the stage dict including its cutoff 'thr'.
    """
    l, m = (y == 1).sum(), (y == 0).sum()
    w = np.where(y == 1, 1 / (2 * l), 1 / (2 * m)).astype(np.float64)   # initial weights
    stage = dict(j=[], theta=[], parity=[], alpha=[])
    for t in range(max_T):
        # ---- one AdaBoost round ----
        w = w / w.sum()
        b = best_weak(F, order, y, w)
        eps = np.clip(b["err"], 1e-10, 1 - 1e-10)
        beta = eps / (1 - eps)
        alpha = np.log(1 / beta)
        h = (b["parity"] * F[b["j"]] < b["parity"] * b["theta"]).astype(int)
        w = w * beta ** (1 - (h != y).astype(int))
        for k, v in (("j", b["j"]), ("theta", b["theta"]), ("parity", b["parity"]), ("alpha", alpha)):
            stage[k].append(v)

        # ---- check the stage after every round ----
        cur = {k: np.array(v) for k, v in stage.items()}
        s_val = stage_scores(cur, ii_val, feats)
        thr = choose_cutoff(s_val, y_val, d_min)
        pred = s_val >= thr
        det, fpr = pred[y_val == 1].mean(), pred[y_val == 0].mean()
        if verbose:
            print(f"round {t+1}: feature {b['j']}, error {eps:.3f}, alpha {alpha:.2f} | "
                  f"cutoff {thr:.2f}, detection {det:.3f}, false-pos {fpr:.3f}")
        if fpr <= f_max:
            break
    cur["thr"] = thr                            # the cutoff is now part of the stage
    return cur


def stage_pass(stage, ii, feats):
    """True for every window that survives this stage (score >= the stage's cutoff)."""
    return stage_scores(stage, ii, feats) >= stage["thr"]
