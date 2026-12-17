"""Статичная GCN на ВРЕМЕННОМ разбиении Elliptic: обучение на срезах 1..train_end-val_steps,
валидация на последних val_steps срезах обучающего периода, тест на срезах после train_end.

    python scripts/run_gcn_temporal.py --data-dir data/raw --seeds 42 43 44
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.elliptic import load_elliptic
from src.data.temporal import build_temporal_dataset, to_pyg_full
from src.evaluation.per_timestep import per_step_metrics
from src.models.gcn import GCN
from src.training.train_static import gnn_forward, train_node_classifier
from src.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--train-end", type=int, default=34)
    ap.add_argument("--val-steps", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--class-weights", type=float, nargs=2, default=None,
                    metavar=("LICIT", "ILLICIT"), help="например 0.3 0.7 как у Weber; по умолчанию balanced")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--features", choices=["all", "local"], default="all",
                    help="all = 165 признаков; local = 93 локальных (без 72 агрегированных по соседям)")
    ap.add_argument("--no-edges", action="store_true",
                    help="убрать все рёбра (остаются только self-loops): та же сеть, но без графа")
    ap.add_argument("--tag", default="", help="суффикс в именах файлов результатов, например _noedges")
    ap.add_argument("--out", default="experiments")
    a = ap.parse_args()

    raw = load_elliptic(a.data_dir)
    d = build_temporal_dataset(raw, a.train_end, a.val_steps, a.features)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    data = to_pyg_full(raw, d).to(dev)
    print(f"устройство: {dev} | признаков: {data.num_node_features}")
    if a.no_edges:
        data.edge_index = torch.empty((2, 0), dtype=torch.long, device=dev)
        print("РЁБРА УБРАНЫ: модель видит только признаки самого узла")
    tr, va, te = (torch.tensor(d[k]) for k in ("train", "val", "test"))
    print(f"узлов={data.num_nodes} рёбер={data.num_edges} | train={int(tr.sum())} "
          f"val={int(va.sum())} test={int(te.sum())}")

    rows, step_tables, pred_tables = [], [], []
    for seed in a.seeds:
        set_seed(seed)
        model = GCN(data.num_node_features, a.hidden).to(dev)
        t0 = time.time()
        model, m = train_node_classifier(
            model, gnn_forward(data), data.y, tr, va, te,
            lr=a.lr, weight_decay=a.weight_decay, epochs=a.epochs,
            patience=a.patience, class_weights=a.class_weights, verbose=True)
        rows.append({"seed": seed, **m})
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(data.x, data.edge_index), dim=1)[:, 1].cpu().numpy()
        pred = (probs >= m["threshold"]).astype(int)
        st = per_step_metrics(d["timesteps"][d["test"]], d["y"][d["test"]], pred[d["test"]])
        st.insert(0, "seed", seed)
        step_tables.append(st)
        pred_tables.append(pd.DataFrame({
            "model": f"gcn{a.tag}", "seed": seed, "step": d["timesteps"][d["test"]],
            "y": d["y"][d["test"]], "prob": probs[d["test"]]}))
        print(f"seed {seed}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"F1@0.5={m['f1_at_05']:.3f} PR-AUC={m['pr_auc']:.3f} thr={m['threshold']:.2f} "
              f"| время {time.time() - t0:.0f} с")

    df = pd.DataFrame(rows)
    cols = ["precision", "recall", "f1", "f1_at_05", "pr_auc", "roc_auc"]
    print("\nсреднее ± std по seed:")
    for c in cols:
        print(f"  {c}: {df[c].mean():.3f} ± {df[c].std(ddof=0):.3f}")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"gcn_temporal{a.tag}.csv", index=False)
    pd.concat(step_tables).to_csv(out / f"gcn_temporal{a.tag}_per_step.csv", index=False)
    pd.concat(pred_tables).to_csv(out / f"preds_gcn{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
