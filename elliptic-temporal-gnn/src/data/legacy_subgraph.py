"""Воспроизведение бакалаврского протокола: случайная стратифицированная
подвыборка размеченных узлов + случайное 60/20/20.

ВАЖНО: подвыборка узлов разрушает рёбра (рёбра Elliptic существуют только
внутри одного среза), поэтому на 3 000 узлах остаётся ~324 направленных ребра.
Этот модуль нужен ТОЛЬКО для воспроизведения бакалаврских цифр.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data, HeteroData

from .elliptic import EllipticRaw, UNKNOWN


def build_legacy_subgraph(raw: EllipticRaw, sample_size: int = 3000, seed: int = 42,
                          scaler_fit: str = "all") -> dict:
    """scaler_fit='all' — как в бакалаврской (scaler обучен на ВСЕХ узлах, это утечка
    в мягкой форме); 'sample' — только на выбранных узлах."""
    scaler = StandardScaler()
    if scaler_fit == "all":
        X_all = np.nan_to_num(scaler.fit_transform(raw.X), nan=0.0).astype(np.float32)
    else:
        X_all = raw.X

    labeled = np.flatnonzero(raw.y != UNKNOWN)
    if sample_size < len(labeled):
        chosen, _ = train_test_split(
            np.arange(len(labeled)), train_size=sample_size,
            stratify=raw.y[labeled], random_state=seed)
    else:  # sample_size больше числа размеченных узлов -> берутся ВСЕ размеченные
        chosen = np.arange(len(labeled))
    nodes = labeled[np.asarray(chosen, dtype=np.int64)]

    X = X_all[nodes]
    if scaler_fit != "all":
        X = np.nan_to_num(scaler.fit_transform(X), nan=0.0).astype(np.float32)
    y = raw.y[nodes]

    old2new = -np.ones(len(raw.y), dtype=np.int64)
    old2new[nodes] = np.arange(len(nodes))
    s, d = old2new[raw.edges[0]], old2new[raw.edges[1]]
    keep = (s >= 0) & (d >= 0)
    pairs = np.vstack([s[keep], d[keep]])
    edge_index = torch.tensor(np.concatenate([pairs, pairs[::-1]], axis=1), dtype=torch.long)

    return {"X": X.astype(np.float32), "y": y.astype(np.int64),
            "edge_index": edge_index, "nodes": nodes}


def make_random_splits(y: np.ndarray, seed: int = 42, train_size: float = 0.6):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, train_size=train_size, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
    return tr, va, te


def build_masks(n: int, train_idx, val_idx, test_idx):
    masks = []
    for ids in (train_idx, val_idx, test_idx):
        m = torch.zeros(n, dtype=torch.bool)
        m[torch.as_tensor(ids)] = True
        masks.append(m)
    return tuple(masks)


def to_pyg(sub: dict) -> Data:
    return Data(x=torch.tensor(sub["X"]), edge_index=sub["edge_index"],
                y=torch.tensor(sub["y"]))


def to_hetero(data: Data) -> HeteroData:
    h = HeteroData()
    h["tx"].x = data.x.clone()
    h["tx"].y = data.y.clone()
    h["tx", "interact", "tx"].edge_index = data.edge_index.clone()
    return h
