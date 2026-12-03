"""Загрузка полного Elliptic Bitcoin Dataset (без подвыборок и масштабирования)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = "elliptic_txs_features.csv"
EDGES = "elliptic_txs_edgelist.csv"
CLASSES = "elliptic_txs_classes.csv"

# В исходных данных класс '1' = illicit, '2' = licit, 'unknown' = нет метки
ILLICIT, LICIT, UNKNOWN = 1, 0, -1


@dataclass
class EllipticRaw:
    tx_ids: np.ndarray      # (N,)  идентификаторы транзакций
    timesteps: np.ndarray   # (N,)  номер среза 1..49
    X: np.ndarray           # (N,165) признаки без id и номера среза, НЕ нормированные
    y: np.ndarray           # (N,)  1 illicit / 0 licit / -1 unknown
    edges: np.ndarray       # (2,E) индексы узлов (не id), направленные как в файле


def load_elliptic(data_dir: str | Path) -> EllipticRaw:
    data_dir = Path(data_dir)
    feats = pd.read_csv(data_dir / FEATURES, header=None)
    edges = pd.read_csv(data_dir / EDGES)
    classes = pd.read_csv(data_dir / CLASSES)

    tx_ids = feats[0].astype(int).to_numpy()
    timesteps = feats[1].astype(int).to_numpy()
    X = feats.iloc[:, 2:].astype(float).to_numpy()
    X[np.isinf(X)] = np.nan
    X = np.nan_to_num(X, nan=0.0).astype(np.float32)

    cmap = {"1": ILLICIT, "2": LICIT}
    label_map = {
        int(t): cmap[str(c)]
        for t, c in zip(classes["txId"], classes["class"])
        if str(c) in cmap
    }
    y = np.array([label_map.get(int(t), UNKNOWN) for t in tx_ids], dtype=np.int64)

    idx = {int(t): i for i, t in enumerate(tx_ids)}
    src = edges["txId1"].astype(int).map(idx)
    dst = edges["txId2"].astype(int).map(idx)
    ok = (~src.isna()) & (~dst.isna())
    edge_arr = np.vstack([src[ok].astype(int).to_numpy(), dst[ok].astype(int).to_numpy()])
    return EllipticRaw(tx_ids, timesteps, X, y, edge_arr)
