"""Табличные baseline-ы на ВРЕМЕННОМ разбиении Elliptic (без графа).

Режим Weber (по умолчанию): обучение на срезах 1-34, тест на 35-49, порог 0.5.
Проверка пайплайна: Random Forest на всех признаках должен дать F1(illicit) около 0.79
(у Weber et al. 0.788; небольшие расхождения нормальны — другие гиперпараметры и версии).

    python scripts/run_tabular_temporal.py --data-dir data/raw
    python scripts/run_tabular_temporal.py --data-dir data/raw --features local
    python scripts/run_tabular_temporal.py --data-dir data/raw --val-steps 5   # порог по валидации
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.elliptic import load_elliptic
from src.data.temporal import build_temporal_dataset
from src.evaluation.metrics import compute_metrics
from src.evaluation.per_timestep import per_step_metrics
from src.evaluation.threshold import tune_threshold_f1
from src.models.tabular import make_mlp, make_rf, make_rf_weber
from src.utils.seed import set_seed


def make_models(seed):
    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=seed),
        "rf": make_rf(seed),
        "rf_weber": make_rf_weber(seed),
        "mlp": make_mlp(seed),
    }
    try:
        from xgboost import XGBClassifier
        models["xgb"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                      eval_metric="logloss", random_state=seed, n_jobs=-1)
    except ImportError:
        print("xgboost не установлен, пропускаю (pip install xgboost)")
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--features", choices=["all", "local"], default="all")
    ap.add_argument("--val-steps", type=int, default=0)
    ap.add_argument("--train-end", type=int, default=34)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments")
    a = ap.parse_args()
    set_seed(a.seed)

    raw = load_elliptic(a.data_dir)
    d = build_temporal_dataset(raw, a.train_end, a.val_steps, a.features)
    X, y, ts = d["X"], d["y"], d["timesteps"]
    print(f"train={d['train'].sum()} val={d['val'].sum()} test={d['test'].sum()} "
          f"| illicit в train={int(y[d['train']].sum())}, в test={int(y[d['test']].sum())} "
          f"| признаков={X.shape[1]}")

    rows, step_tables, pred_tables = [], [], []
    for name, clf in make_models(a.seed).items():
        clf.fit(X[d["train"]], y[d["train"]])
        thr = 0.5
        if a.val_steps > 0:
            thr, _ = tune_threshold_f1(y[d["val"]], clf.predict_proba(X[d["val"]])[:, 1])
        probs = clf.predict_proba(X[d["test"]])[:, 1]
        rows.append({"model": name, **compute_metrics(y[d["test"]], probs, thr)})
        st = per_step_metrics(ts[d["test"]], y[d["test"]], (probs >= thr).astype(int))
        st.insert(0, "model", name)
        step_tables.append(st)
        pred_tables.append(pd.DataFrame({
            "model": f"{name}_{a.features}_v{a.val_steps}", "seed": a.seed,
            "step": ts[d["test"]], "y": y[d["test"]], "prob": probs}))

    df = pd.DataFrame(rows)
    print(df[["model", "precision", "recall", "f1", "f1_at_05", "pr_auc", "roc_auc", "threshold"]]
          .round(3).to_string(index=False))

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    tag = f"tabular_{a.features}_val{a.val_steps}_seed{a.seed}"
    df.to_csv(out / f"{tag}.csv", index=False)
    pd.concat(step_tables).to_csv(out / f"{tag}_per_step.csv", index=False)
    pd.concat(pred_tables).to_csv(out / f"preds_{tag}.csv", index=False)
    print(f"Сохранено: {out / (tag + '.csv')}, {tag}_per_step.csv и preds_{tag}.csv")


if __name__ == "__main__":
    main()
