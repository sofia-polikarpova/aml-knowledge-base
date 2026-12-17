"""Диагностика: почему граф помогает (или не помогает) GCN на Elliptic.

    python scripts/graph_stats.py --data-dir data/raw

Печатает: (1) плотность графа, (2) гомофилию рёбер среди размеченных узлов,
(3) долю illicit по срезам, (4) сдвиг признаков (дрейф) между обучающими и тестовыми срезами
отдельно для локальных (93) и агрегированных (72) признаков.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.elliptic import load_elliptic
from src.data.temporal import build_temporal_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--train-end", type=int, default=34)
    a = ap.parse_args()

    raw = load_elliptic(a.data_dir)
    n, y, ts = len(raw.y), raw.y, raw.timesteps
    s, d = raw.edges
    lab = y != -1

    print("=" * 60)
    print("1. ПЛОТНОСТЬ ГРАФА")
    deg = np.bincount(np.concatenate([s, d]), minlength=n)
    print(f"узлов {n}, рёбер {len(s)}, средняя степень {deg.mean():.2f}")
    print(f"узлов без рёбер: {(deg == 0).mean():.1%}")
    print(f"размеченных узлов: {lab.mean():.1%}, illicit среди размеченных: {y[lab].mean():.1%}")
    for name, mask in [("illicit", y == 1), ("licit", y == 0), ("без метки", ~lab)]:
        print(f"  средняя степень, {name}: {deg[mask].mean():.2f}")
    nb_lab = np.zeros(n, dtype=int)
    np.add.at(nb_lab, s, lab[d].astype(int))
    np.add.at(nb_lab, d, lab[s].astype(int))
    print(f"размеченных узлов с хотя бы одним размеченным соседом: {(nb_lab[lab] > 0).mean():.1%}")

    print("=" * 60)
    print("2. ГОМОФИЛИЯ (только рёбра, где оба конца размечены)")
    m = lab[s] & lab[d]
    ys, yd = y[s][m], y[d][m]
    tot = m.sum()
    ii = int(((ys == 1) & (yd == 1)).sum())
    ll = int(((ys == 0) & (yd == 0)).sum())
    mixed = tot - ii - ll
    p = y[lab].mean()
    print(f"таких рёбер: {tot} ({tot / len(s):.1%} от всех)")
    print(f"  illicit-illicit {ii}, licit-licit {ll}, смешанные {mixed}")
    print(f"доля рёбер между узлами ОДНОГО класса: {(ii + ll) / tot:.3f} "
          f"(при случайном соединении ожидалось бы {p**2 + (1 - p)**2:.3f})")
    a_, b_ = np.concatenate([ys, yd]), np.concatenate([yd, ys])
    print(f"P(сосед illicit | узел illicit) = {b_[a_ == 1].mean():.3f}")
    print(f"P(сосед illicit | узел licit)   = {b_[a_ == 0].mean():.3f}   (базовая доля illicit {p:.3f})")

    print("=" * 60)
    print("3. ПО СРЕЗАМ (узлов, рёбер на узел, доля размеченных, доля illicit среди размеченных)")
    def row(step_mask, label):
        nn = step_mask.sum()
        e = (step_mask[s]).sum()
        lm = step_mask & lab
        print(f"{label:>10} | узлов {nn:6d} | рёбер/узел {e / nn:5.2f} | размечено {lm.sum() / nn:5.1%} "
              f"| illicit {y[lm].mean() if lm.sum() else float('nan'):6.1%}")
    row(ts <= a.train_end, "1-%d" % a.train_end)
    row(ts > a.train_end, "%d-49" % (a.train_end + 1))
    for t in range(a.train_end + 1, 50):
        row(ts == t, f"срез {t}")

    print("=" * 60)
    print("4. ДРЕЙФ ПРИЗНАКОВ: среднее отклонение признаков на тесте от обучающих срезов")
    print("   (признаки стандартизованы по обучающим узлам; 0 = нет сдвига)")
    ds = build_temporal_dataset(raw, a.train_end, 0, "all", scale=True)
    X, tr, te = ds["X"], ds["train"], ds["test"]
    mu_te = X[te].mean(0)
    sd_te = X[te].std(0)
    for name, sl in [("локальные (93)", slice(0, 93)), ("агрегированные (72)", slice(93, 165))]:
        print(f"  {name:22s}: средний |сдвиг среднего| {np.abs(mu_te[sl]).mean():.3f}, "
              f"средний std на тесте {sd_te[sl].mean():.3f}")
    top = np.argsort(-np.abs(mu_te))[:8]
    print("  8 самых сдвинутых признаков (индекс, группа, сдвиг):")
    for i in top:
        print(f"    {i:3d}  {'локальный' if i < 93 else 'агрегированный':14s} {mu_te[i]:+.2f}")

    print("-" * 60)
    print("   То же, но ТОЛЬКО среди licit-узлов (чтобы исключить эффект смены доли illicit):")
    tr_l, te_l = tr & (y == 0), te & (y == 0)
    sh = X[te_l].mean(0) - X[tr_l].mean(0)
    for name, sl in [("локальные (93)", slice(0, 93)), ("агрегированные (72)", slice(93, 165))]:
        print(f"  {name:22s}: средний |сдвиг среднего| {np.abs(sh[sl]).mean():.3f}")
    top = np.argsort(-np.abs(sh))[:8]
    print("  8 самых сдвинутых признаков среди licit (индекс, группа, сдвиг):")
    for i in top:
        print(f"    {i:3d}  {'локальный' if i < 93 else 'агрегированный':14s} {sh[i]:+.2f}")

    print("=" * 60)
    print("5. ЧИСЛО РАЗМЕЧЕННЫХ illicit-УЗЛОВ В КАЖДОМ ТЕСТОВОМ СРЕЗЕ (чтобы знать, где метрики шумные)")
    for t in range(a.train_end + 1, 50):
        mm = (ts == t) & lab
        print(f"  срез {t}: размечено {int(mm.sum()):5d}, illicit {int(y[mm].sum()):4d}")


if __name__ == "__main__":
    main()
