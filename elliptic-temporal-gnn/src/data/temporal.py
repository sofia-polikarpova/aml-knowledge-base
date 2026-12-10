"""Временное разбиение и срезы Elliptic (для магистерской постановки)."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data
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


def build_temporal_dataset(raw: EllipticRaw, train_end: int = TRAIN_END, val_steps: int = 0,
                           features: str = "all", scale: bool = True) -> dict:
    """Единая точка входа для временной постановки.

    features: 'all' (165) или 'local' (первые 93 признака без агрегированных, аналог LF у Weber).
    Нормировка (если scale=True) обучается только на обучающих узлах.
    val_steps=0 -> валидации нет (режим как у Weber: обучение на срезах 1..train_end)."""
    X = raw.X[:, :93] if features == "local" else raw.X
    tr, va, te = temporal_masks(raw.timesteps, raw.y, train_end, val_steps)
    if scale:
        sc = StandardScaler().fit(X[tr])
        X = sc.transform(X).astype(np.float32)
    return {"X": X, "y": raw.y, "timesteps": raw.timesteps,
            "train": tr, "val": va, "test": te}


def to_pyg_full(raw: EllipticRaw, d: dict, symmetrize: bool = True) -> Data:
    """Весь граф Elliptic одним объектом PyG. Рёбра есть только внутри одного среза,
    поэтому информация между обучающими и тестовыми срезами по рёбрам не течёт."""
    ei = raw.edges
    if symmetrize:
        ei = np.concatenate([ei, ei[::-1]], axis=1)
    y = np.where(raw.y == UNKNOWN, 0, raw.y)  # метка нужна только на размеченных узлах (по маске)
    return Data(x=torch.tensor(d["X"]), edge_index=torch.tensor(ei, dtype=torch.long),
                y=torch.tensor(y, dtype=torch.long))