"""python scripts/run_experiment.py --config configs/gcn_static.yaml"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.elliptic import load_elliptic
from src.data.legacy_subgraph import (build_legacy_subgraph, build_masks,
                                      make_random_splits, to_hetero, to_pyg)
from src.evaluation.metrics import compute_metrics
from src.evaluation.threshold import tune_threshold_f1
from src.models.gat import GAT
from src.models.gcn import GCN
from src.models.han import HANModel
from src.models.tabular import make_mlp, make_rf
from src.training.train_static import gnn_forward, han_forward, train_node_classifier
from src.utils.seed import set_seed


def load_cfg(path):
    cfg = yaml.safe_load(open(path))
    if "base" in cfg:
        cfg = {**yaml.safe_load(open(cfg["base"])), **cfg}
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_cfg(ap.parse_args().config)
    seed = cfg["seed"]
    set_seed(seed)

    raw = load_elliptic(cfg["data_dir"])
    sub = build_legacy_subgraph(raw, cfg["sample_size"], seed, cfg["scaler_fit"])
    tr, va, te = make_random_splits(sub["y"], seed)
    masks = build_masks(len(sub["y"]), tr, va, te)
    data, hetero = to_pyg(sub), None
    print(f"nodes={data.num_nodes} directed_edges={data.num_edges}")

    rows = []
    for name, p in cfg["models"].items():
        set_seed(seed)
        kw = dict(lr=p["lr"], weight_decay=p["weight_decay"], epochs=p["epochs"], patience=p["patience"])
        if name == "gcn":
            model, fwd = GCN(data.num_node_features, p["hidden"]), gnn_forward(data)
        elif name == "gat":
            model, fwd = GAT(data.num_node_features), gnn_forward(data)
        else:
            hetero = to_hetero(data)
            model = HANModel(data.num_node_features, hetero.metadata())
            fwd = han_forward(hetero)
        _, m = train_node_classifier(model, fwd, data.y, *masks, **kw)
        rows.append({"model": name, **m})

    Xs, ys = sub["X"], sub["y"]
    for name in cfg.get("tabular", []):
        clf = make_rf(seed) if name == "rf" else make_mlp(seed)
        clf.fit(Xs[tr], ys[tr])
        thr, _ = tune_threshold_f1(ys[va], clf.predict_proba(Xs[va])[:, 1])
        rows.append({"model": name, **compute_metrics(ys[te], clf.predict_proba(Xs[te])[:, 1], thr)})

    df = pd.DataFrame(rows)
    print(df[["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "threshold"]].round(3).to_string(index=False))
    out = Path("experiments") / (Path(cfg.get("name", "legacy")).stem + ".csv")
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
