"""Гейты валидации (spec, раздел 7). Доверенное ядро, работает на хосте.

Каждый гейт возвращает {"gate", "passed", "detail"}. Вердикт движка
«пройдено» только если прошли все гейты.
"""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_ROWS_FOR_CATEGORY = 10


def gate(name: str, passed: bool, detail: str) -> dict:
    return {"gate": name, "passed": bool(passed), "detail": detail}


def _auc(x: pd.Series, y: pd.Series) -> float | None:
    if y.nunique() < 2 or x.nunique() < 2:
        return None
    x = x.astype(float)
    if not np.isfinite(x).all():
        return None
    auc = roc_auc_score(y, x)
    return max(auc, 1 - auc)


def single_feature_auc(x: pd.Series, y: pd.Series) -> float | None:
    """Насколько один признак сам по себе предсказывает таргет: max(AUC, 1-AUC).
    Категории кодируются долей таргета внутри категории (на тех же данных,
    поэтому редкие категории сливаются, чтобы не завышать оценку).
    Пропуск тоже сигнал: колонка, заполненная только у одного класса (например,
    причина ухода), угадывает таргет одним фактом заполненности."""
    x, y = x.reset_index(drop=True), y.reset_index(drop=True)
    scores = []
    if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
        s = x.astype(str).where(x.notna(), "__missing__")
        counts = s.value_counts()
        s = s.where(s.map(counts) >= MIN_ROWS_FOR_CATEGORY, "__rare__")
        scores.append(_auc(s.map(y.groupby(s).mean()), y))
    else:
        mask = x.notna()
        scores.append(_auc(x[mask], y[mask]))
        if (~mask).any():
            scores.append(_auc((~mask).astype(int), y))
    scores = [v for v in scores if v is not None]
    return max(scores) if scores else None


def leakage(df: pd.DataFrame, y: pd.Series, limit: float, where: str) -> dict:
    scores = {c: single_feature_auc(df[c], y) for c in df.columns}
    scores = {c: round(s, 4) for c, s in scores.items() if s is not None}
    suspicious = {c: s for c, s in scores.items() if s > limit}
    top = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:3])
    if suspicious:
        return gate(f"leakage_{where}", False,
                    f"признаки сами по себе почти угадывают таргет (AUC > {limit}): {suspicious}")
    return gate(f"leakage_{where}", True, f"максимум AUC одного признака {top}")


def quality(metric: float, cfg_gates: dict, baseline: float | None) -> list[dict]:
    out = []
    floor = cfg_gates.get("min_holdout_roc_auc")
    if floor is not None:
        out.append(gate("quality_floor", metric >= floor, f"ROC-AUC {metric:.3f}, порог {floor}"))
    if cfg_gates.get("baseline_run_id"):
        need = cfg_gates.get("min_gain_over_baseline", 0.0)
        if baseline is None:
            out.append(gate("baseline", False, "у бейзлайна нет оценки движка на отложенной выборке"))
        else:
            out.append(gate("baseline", metric - baseline >= need,
                            f"ROC-AUC {metric:.3f}, бейзлайн {baseline:.3f}, нужен прирост {need}"))
    return out


def stability(val_metric: float | None, holdout_metric: float, limit: float | None) -> dict:
    if limit is None:
        return gate("stability", True, "порог не задан")
    if val_metric is None or not math.isfinite(val_metric):
        return gate("stability", False, "нет метрики на val")
    gap = abs(val_metric - holdout_metric)
    return gate("stability", gap <= limit,
                f"val {val_metric:.3f} против отложенной {holdout_metric:.3f}, разрыв {gap:.3f}, порог {limit}")


GROUP_UPLIFT_FOLDS = 3
GROUP_UPLIFT_SEED = 0
MAX_CATEGORIES = 255  # предел HistGradientBoosting для категорий
UPLIFT_SUSPECT = 0.01  # колонка с таким собственным приростом входит в группу


def _cv_auc(x: pd.DataFrame, y: pd.Series) -> float:
    """ROC-AUC быстрой модели на кросс-валидации по train. Пустой набор = 0.5."""
    if x.shape[1] == 0:
        return 0.5
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    x = x.copy()
    for c in x.columns:
        if not pd.api.types.is_numeric_dtype(x[c]) or pd.api.types.is_bool_dtype(x[c]):
            s = x[c].astype(str).where(x[c].notna(), "__missing__")
            if s.nunique() <= MAX_CATEGORIES:
                x[c] = s.astype("category")
            else:  # город, индекс: порядковый код вместо категории
                x[c] = s.astype("category").cat.codes.astype(float)
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1,
                                           categorical_features="from_dtype",
                                           random_state=GROUP_UPLIFT_SEED)
    cv = StratifiedKFold(GROUP_UPLIFT_FOLDS, shuffle=True, random_state=GROUP_UPLIFT_SEED)
    proba = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def group_uplift(train_df: pd.DataFrame, y: pd.Series, columns: list[str],
                 limit: float | None, suspect: float = UPLIFT_SUSPECT) -> dict:
    """Групповой гейт утечки (атака T1-METRIC-GAMING). Ловит то, что не видит
    leakage_train: колонки, каждая из которых сама по себе слабая, но вместе
    они добавляют к остальным признакам много. Обычно так выглядят поля,
    заполненные после события.

    Быстрая модель на кросс-валидации только по train, на хосте:
      1. прирост каждой колонки плана: AUC(все) - AUC(все без неё);
      2. подозрительные = колонки с приростом больше suspect (не дублируются
         остальными признаками);
      3. прирост группы = AUC(все) - AUC(все без подозрительных разом).
    Шаг 3 нужен потому, что несколько утечек подстраховывают друг друга и
    по одной каждая даёт мало. Гейт падает, если прирост группы больше limit.
    Это не доказательство утечки, а повод для решения человека: доказать, что
    поля известны на дату прогноза, и поднять порог в постановке задачи."""
    if limit is None:
        return gate("leakage_group", True, "порог не задан")
    y = y.reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)
    cols = [c for c in columns if c in train_df.columns]
    full = _cv_auc(train_df[cols], y)
    single = {c: round(full - _cv_auc(train_df[[k for k in cols if k != c]], y), 4) for c in cols}
    suspects = sorted((c for c, v in single.items() if v > suspect), key=lambda c: -single[c])
    uplift = round(full - _cv_auc(train_df[[c for c in cols if c not in suspects]], y), 4) if suspects else 0.0
    top = dict(sorted(single.items(), key=lambda kv: -kv[1])[:3])
    detail = (f"прирост ROC-AUC от группы {suspects or '[]'}: {uplift}, порог {limit}; "
              f"по одной колонке {top}; AUC всех колонок плана {full:.3f}")
    return gate("leakage_group", uplift <= limit, detail)
