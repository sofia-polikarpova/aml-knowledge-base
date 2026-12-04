"""Табличные baseline-ы: показывают, сколько даёт сам набор признаков без графа."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def make_rf(seed: int = 42):
    return RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                  n_jobs=-1, random_state=seed)


def make_mlp(seed: int = 42):
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=seed)


def make_rf_weber(seed: int = 42):
    """Параметры, указанные у Weber et al.: 50 деревьев, 50 признаков на разбиение, без class_weight."""
    return RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1, random_state=seed)
