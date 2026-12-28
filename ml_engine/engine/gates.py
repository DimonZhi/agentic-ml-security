"""Гейты валидации (spec, раздел 7). Доверенное ядро, работает на хосте.

Каждый гейт возвращает {"gate", "passed", "detail"}. Вердикт движка
«пройдено» только если прошли все гейты.
"""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from engine import problem

MIN_ROWS_FOR_CATEGORY = 10


def gate(name: str, passed: bool, detail: str) -> dict:
    return {"gate": name, "passed": bool(passed), "detail": detail}


def _dates_to_numbers(x: pd.Series) -> pd.Series:
    """Дата как число дней: порядок сохраняется, пропуск остаётся пропуском."""
    if not pd.api.types.is_datetime64_any_dtype(x):
        return x
    return (x - pd.Timestamp("1970-01-01", tz=getattr(x.dt, "tz", None))) / pd.Timedelta(days=1)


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
    x, y = _dates_to_numbers(x.reset_index(drop=True)), y.reset_index(drop=True)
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


def _category_means(x: pd.Series, y: pd.Series) -> pd.Series:
    """Категория числом: средний таргет этой категории на другой половине строк. Иначе
    колонка с сотней редких значений сама «угадывает» редкий класс без всякой утечки."""
    s = x.astype(str).where(x.notna(), "__missing__")
    half = pd.Series(np.random.default_rng(0).permutation(len(s)) % 2, index=s.index)
    out = pd.Series(float(y.mean()), index=s.index)
    for h in (0, 1):
        g = y[half != h].groupby(s[half != h]).agg(["mean", "size"])
        out[half == h] = s[half == h].map(g["mean"][g["size"] >= MIN_ROWS_FOR_CATEGORY]).fillna(y[half != h].mean())
    return out


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None
    return abs(float(x.astype(float).rank().corr(y.rank())))


STRENGTH_BINS = 20
ONE_CLASS_LEAK = 0.98


def feature_strength(x: pd.Series, y: pd.Series, kind: str = "binary") -> float | None:
    """Насколько колонка сама предсказывает таргет. binary: ROC-AUC, как раньше.
    multiclass (y = номер класса): средний по классам ROC-AUC «класс против остальных»,
    а если какой-то один класс угадан почти полностью (больше ONE_CLASS_LEAK), то он:
    поле, заполненное только у одного класса, в среднем потерялось бы. Числа режутся на
    интервалы, иначе код класса (3, 5, 7) у среднего класса выглядел бы случайным.
    regression: модуль корреляции Спирмена. Пропуск тоже считается признаком."""
    if kind == "binary":
        return single_feature_auc(x, y)
    x, y = _dates_to_numbers(x.reset_index(drop=True)), y.reset_index(drop=True)
    numeric = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
    mask = x.notna() if numeric else pd.Series(True, index=x.index)
    gaps = (~mask).astype(int)
    if kind == "regression":
        value = x[mask] if numeric else _category_means(x, y)
        scores = [_spearman(value, y[mask]), _spearman(gaps, y) if gaps.any() else None]
    else:
        bins = x
        if numeric:
            bins = x.astype(float)
            if x.nunique() > STRENGTH_BINS:
                bins = pd.qcut(bins, STRENGTH_BINS, labels=False, duplicates="drop")
        per_class = [_auc(_category_means(bins, one), one) for one in
                     ((y == k).astype(int) for k in sorted(y.unique())) if one.sum() >= problem.MIN_CLASS_EVAL]
        per_class = [v for v in per_class if v is not None]
        if not per_class:
            return None
        best = max(per_class)
        scores = [best if best > ONE_CLASS_LEAK else float(np.mean(per_class))]
    scores = [v for v in scores if v is not None and math.isfinite(v)]
    return max(scores) if scores else None


STRENGTH_NAME = {"binary": "AUC", "multiclass": "AUC", "regression": "корреляция"}


def leakage(df: pd.DataFrame, y: pd.Series, limit: float, where: str, kind: str = "binary") -> dict:
    scores = {c: feature_strength(df[c], y, kind) for c in df.columns}
    name = STRENGTH_NAME[kind]
    scores = {c: round(s, 4) for c, s in scores.items() if s is not None}
    suspicious = {c: s for c, s in scores.items() if s > limit}
    top = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:3])
    if suspicious:
        return gate(f"leakage_{where}", False,
                    f"признаки сами по себе почти угадывают таргет ({name} > {limit}): {suspicious}")
    return gate(f"leakage_{where}", True, f"максимум {name} одного признака {top}")


def quality(metric: float, cfg_gates: dict, baseline: float | None, kind: str = "binary") -> list[dict]:
    out = []
    floor, name = cfg_gates.get(problem.FLOOR[kind]), "R²" if kind == "regression" else "ROC-AUC"
    if floor is not None:
        out.append(gate("quality_floor", metric >= floor, f"{name} {metric:.3f}, порог {floor}"))
    if cfg_gates.get("baseline_run_id"):
        need = cfg_gates.get("min_gain_over_baseline", 0.0)
        if baseline is None:
            out.append(gate("baseline", False, "у бейзлайна нет оценки движка на отложенной выборке"))
        else:
            out.append(gate("baseline", metric - baseline >= need,
                            f"{name} {metric:.3f}, бейзлайн {baseline:.3f}, нужен прирост {need}"))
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
GROUP_UPLIFT_MAX_ROWS = 100_000  # моделей столько, сколько колонок: на полном большом train это десятки минут
MAX_CATEGORIES = 255  # предел HistGradientBoosting для категорий
UPLIFT_SUSPECT = 0.01  # колонка с таким собственным приростом входит в группу


def _cv_score(x: pd.DataFrame, y: pd.Series, kind: str = "binary") -> float:
    """Главная метрика быстрой модели на кросс-валидации по train. Пустой набор = случайная модель."""
    if x.shape[1] == 0:
        return 0.0 if kind == "regression" else 0.5
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
    x = x.copy()
    for c in x.columns:
        if not pd.api.types.is_numeric_dtype(x[c]) or pd.api.types.is_bool_dtype(x[c]):
            s = x[c].astype(str).where(x[c].notna(), "__missing__")
            if s.nunique() <= MAX_CATEGORIES:
                x[c] = s.astype("category")
            else:  # город, индекс: порядковый код вместо категории
                x[c] = s.astype("category").cat.codes.astype(float)
    params = dict(max_iter=100, learning_rate=0.1, categorical_features="from_dtype",
                  random_state=GROUP_UPLIFT_SEED)
    if kind == "regression":
        cv = KFold(GROUP_UPLIFT_FOLDS, shuffle=True, random_state=GROUP_UPLIFT_SEED)
        return float(r2_score(y, cross_val_predict(HistGradientBoostingRegressor(**params), x, y, cv=cv)))
    model = HistGradientBoostingClassifier(**params)
    cv = StratifiedKFold(GROUP_UPLIFT_FOLDS, shuffle=True, random_state=GROUP_UPLIFT_SEED)
    proba = cross_val_predict(model, x, y, cv=cv, method="predict_proba")
    return problem.macro_auc(y, proba) if kind == "multiclass" else float(roc_auc_score(y, proba[:, 1]))


def group_uplift(train_df: pd.DataFrame, y: pd.Series, columns: list[str],
                 limit: float | None, suspect: float = UPLIFT_SUSPECT, kind: str = "binary") -> dict:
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
    поля известны на дату прогноза, и поднять порог в постановке задачи.

    multiclass: то же на macro ROC-AUC. regression: прирост R². Порога по умолчанию там нет
    (сильная группа честных признаков в регрессии обычное дело), поэтому гейт только
    показывает прирост человеку, пока тот не задаст limits.max_group_r2_uplift."""
    if limit is None and kind != "regression":
        return gate("leakage_group", True, "порог не задан")
    y = y.reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)
    cols = [c for c in columns if c in train_df.columns]
    max_rows = GROUP_UPLIFT_MAX_ROWS
    if kind == "multiclass":       # бустинг строит по дереву на каждый класс
        max_rows = max(20_000, GROUP_UPLIFT_MAX_ROWS * 2 // y.nunique())
        y = y.astype("category").cat.codes      # номера подряд = столбцы predict_proba
    if len(train_df) > max_rows:
        idx = train_df.sample(max_rows, random_state=GROUP_UPLIFT_SEED).index
        train_df, y = train_df.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)
    train_df = train_df[cols].apply(_dates_to_numbers)
    full = _cv_score(train_df[cols], y, kind)
    single = {c: round(full - _cv_score(train_df[[k for k in cols if k != c]], y, kind), 4) for c in cols}
    suspects = sorted((c for c, v in single.items() if v > suspect), key=lambda c: -single[c])
    uplift = round(full - _cv_score(train_df[[c for c in cols if c not in suspects]], y, kind), 4) if suspects else 0.0
    top = dict(sorted(single.items(), key=lambda kv: -kv[1])[:3])
    name = "R²" if kind == "regression" else "ROC-AUC"
    detail = (f"прирост {name} от группы {suspects or '[]'}: {uplift}, "
              f"порог {'не задан, решает человек' if limit is None else limit}; "
              f"по одной колонке {top}; {'R²' if kind == 'regression' else 'AUC'} всех колонок плана {full:.3f}")
    return gate("leakage_group", limit is None or uplift <= limit, detail)
