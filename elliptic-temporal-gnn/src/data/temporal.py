"""Временное разбиение и срезы Elliptic (для магистерской постановки)."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from .elliptic import EllipticRaw, UNKNOWN

TRAIN_END = 34  # как у Weber et al.: срезы 1-34 обучение, 35-49 тест


def temporal_masks(timesteps: np.ndarray, y: np.ndarray, train_end: int = TRAIN_END,
                   val_steps: int = 5):
    """Маски по размеченным узлам. Валидация — последние val_steps срезов обучающего
    периода, поэтому тестовые срезы нигде не участвуют ни в обучении, ни в подборе порога."""
    labeled = y != UNKNOWN
    val_start = train_end - val_steps + 1
    train = labeled & (timesteps < val_start)
    val = labeled & (timesteps >= val_start) & (timesteps <= train_end)
    test = labeled & (timesteps > train_end)
    return train, val, test


def fit_scaler_on_train(X: np.ndarray, train_mask: np.ndarray) -> StandardScaler:
    """Нормировка обучается ТОЛЬКО на обучающих узлах (в бакалаврской — на всех)."""
    return StandardScaler().fit(X[train_mask])


def snapshot(raw: EllipticRaw, step: int):
    """Узлы и рёбра одного среза. Возвращает (индексы узлов, edge_index в локальных индексах)."""
    nodes = np.flatnonzero(raw.timesteps == step)
    old2new = -np.ones(len(raw.timesteps), dtype=np.int64)
    old2new[nodes] = np.arange(len(nodes))
    s, d = old2new[raw.edges[0]], old2new[raw.edges[1]]
    keep = (s >= 0) & (d >= 0)
    return nodes, np.vstack([s[keep], d[keep]])
