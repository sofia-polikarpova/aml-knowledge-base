import numpy as np
from sklearn.metrics import f1_score


def tune_threshold_f1(y_true, probs, grid=None):
    """Порог по максимуму F1 на валидации (как в бакалаврской, сетка 0.05..0.95)."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    best_t, best = 0.5, -1.0
    for t in grid:
        s = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if s > best:
            best, best_t = s, float(t)
    return best_t, best
