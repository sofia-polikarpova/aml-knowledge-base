"""Метрики на группе срезов с bootstrap-интервалами (resampling узлов).

Если seed несколько, метрика в каждой bootstrap-выборке считается для каждого seed на ОДНОЙ
и той же выборке узлов, затем усредняется по seed. Так интервал учитывает и шум выборки узлов,
и разброс между запусками."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

METRICS = ["pr_auc", "f1", "precision", "recall"]


def _one(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return {
        "pr_auc": average_precision_score(y, p),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _mean_over_seeds(y, P, thr) -> dict:
    rows = [_one(y, p, thr) for p in P]
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def bootstrap_group(y: np.ndarray, P: np.ndarray, thr: float = 0.5, n_boot: int = 1000,
                    seed: int = 0) -> dict:
    """y: (n,) 0/1; P: (n_seeds, n) вероятности illicit.
    Возвращает {метрика: (оценка, нижняя 2.5%, верхняя 97.5%)}, плюс 'n', 'n_illicit', 'prevalence'."""
    y = np.asarray(y)
    P = np.atleast_2d(P)
    out = {"n": int(len(y)), "n_illicit": int(y.sum()), "prevalence": float(y.mean())}
    if y.sum() == 0:
        return out | {k: (np.nan, np.nan, np.nan) for k in METRICS}
    point = _mean_over_seeds(y, P, thr)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        r = _mean_over_seeds(y[idx], P[:, idx], thr)
        for k in METRICS:
            boots[k].append(r[k])
    for k in METRICS:
        lo, hi = np.percentile(boots[k], [2.5, 97.5]) if boots[k] else (np.nan, np.nan)
        out[k] = (point[k], float(lo), float(hi))
    return out
