import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def per_step_metrics(timesteps, y_true, y_pred) -> pd.DataFrame:
    """Precision / recall / F1 для illicit-класса отдельно по каждому срезу.
    Если в срезе нет illicit-узлов, метрики не определены (NaN)."""
    timesteps, y_true, y_pred = map(np.asarray, (timesteps, y_true, y_pred))
    rows = []
    for t in np.unique(timesteps):
        m = timesteps == t
        n_ill = int(y_true[m].sum())
        if n_ill == 0:
            p = r = f = np.nan
        else:
            p = precision_score(y_true[m], y_pred[m], zero_division=0)
            r = recall_score(y_true[m], y_pred[m], zero_division=0)
            f = f1_score(y_true[m], y_pred[m], zero_division=0)
        rows.append({"step": int(t), "n_labeled": int(m.sum()), "n_illicit": n_ill,
                     "precision": p, "recall": r, "f1": f})
    return pd.DataFrame(rows)
