"""AUC, GAUC (DIN paper eq. 10) and logloss."""
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def gauc(y, p, user):
    """Per-user AUC averaged with impression counts as weights.

    Users whose labels are all 0 or all 1 have no defined AUC and are skipped.
    """
    order = np.argsort(user, kind="stable")
    y, p, user = y[order], p[order], user[order]
    bounds = np.flatnonzero(np.diff(user)) + 1
    total = weight = 0.0
    for ys, ps in zip(np.split(y, bounds), np.split(p, bounds)):
        if 0 < ys.sum() < len(ys):
            total += len(ys) * roc_auc_score(ys, ps)
            weight += len(ys)
    return total / weight if weight else float("nan")


def evaluate(y, p, user, tasks):
    """y, p: (n, n_tasks) arrays -> {task: {auc, gauc, logloss}}"""
    return {
        t: {
            "auc": float(roc_auc_score(y[:, i], p[:, i])),
            "gauc": float(gauc(y[:, i], p[:, i], user)),
            "logloss": float(log_loss(y[:, i], p[:, i].astype(np.float64))),
        }
        for i, t in enumerate(tasks)
    }
