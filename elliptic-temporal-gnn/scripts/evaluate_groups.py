"""Метрики по группам тестовых срезов с bootstrap-интервалами.

    python scripts/evaluate_groups.py --preds experiments/preds_gcn.csv experiments/preds_tabular_all_val0_seed42.csv \
        --groups 35-42 43-49

Файлы с предсказаниями создают run_tabular_temporal.py и run_gcn_temporal.py.
Группа вида 43-43 = один срез. Группы с числом illicit < 20 помечаются '!'."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.bootstrap import bootstrap_group

MIN_ILLICIT = 20


def parse_group(s: str):
    a, b = s.split("-")
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=["35-42", "43-49"])
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="experiments/groups.csv")
    a = ap.parse_args()

    df = pd.concat([pd.read_csv(f) for f in a.preds], ignore_index=True)
    rows = []
    for g in a.groups:
        lo, hi = parse_group(g)
        for model, dm in df.groupby("model", sort=False):
            dm = dm[(dm.step >= lo) & (dm.step <= hi)]
            if dm.empty:
                continue
            seeds = sorted(dm.seed.unique())
            first = dm[dm.seed == seeds[0]].reset_index(drop=True)
            # одинаковый порядок узлов у всех seed (так сохраняют наши скрипты)
            P = np.vstack([dm[dm.seed == s].prob.to_numpy() for s in seeds])
            r = bootstrap_group(first.y.to_numpy(), P, a.thr, a.n_boot)
            row = {"group": g, "model": model, "seeds": len(seeds), "n": r["n"],
                   "n_illicit": r["n_illicit"], "prevalence": r["prevalence"]}
            for k in ["pr_auc", "f1", "precision", "recall"]:
                row[k], row[k + "_lo"], row[k + "_hi"] = r[k]
            rows.append(row)

    res = pd.DataFrame(rows)
    for g, dg in res.groupby("group", sort=False):
        warn = "  ! мало illicit, метрики шумные" if dg.n_illicit.iloc[0] < MIN_ILLICIT else ""
        print(f"\n=== срезы {g}: узлов {dg.n.iloc[0]}, illicit {dg.n_illicit.iloc[0]} "
              f"({dg.prevalence.iloc[0]:.1%}){warn}")
        print(f"{'модель':28s} {'PR-AUC [95% ДИ]':26s} {'F1 [95% ДИ]':26s} {'prec':>6s} {'rec':>6s}")
        for _, r in dg.iterrows():
            print(f"{r.model:28s} {r.pr_auc:.3f} [{r.pr_auc_lo:.3f}, {r.pr_auc_hi:.3f}]   "
                  f"{r.f1:.3f} [{r.f1_lo:.3f}, {r.f1_hi:.3f}]   {r.precision:.3f}  {r.recall:.3f}")
    Path(a.out).parent.mkdir(exist_ok=True)
    res.to_csv(a.out, index=False)
    print(f"\nСохранено: {a.out}")


if __name__ == "__main__":
    main()
