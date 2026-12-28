"""Типы задач: binary, multiclass, regression. Доверенное ядро, работает на хосте.

Всё, что зависит от типа таргета, собрано здесь: какие строки годятся, какая метрика
главная, что возвращает песочница predict и как считаются качество и сила признака.

  тип         главная метрика   сила одного признака (гейт leakage_*)
  binary      roc_auc           ROC-AUC признака
  multiclass  roc_auc (macro    средний ROC-AUC «класс против остальных», а если один
              one-vs-rest)      класс угадан почти полностью, то он
  regression  r2                |корреляция Спирмена| с таргетом

Главная метрика всегда «больше = лучше», по ней работают quality_floor, baseline и
stability. AutoGluon может оптимизировать другую (metric.eval_metric в конфиге).
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)

PRIMARY = {"binary": "roc_auc", "multiclass": "roc_auc", "regression": "r2"}
FLOOR = {"binary": "min_holdout_roc_auc", "multiclass": "min_holdout_roc_auc", "regression": "min_holdout_r2"}
STRENGTH = {"binary": "max_single_feature_auc", "multiclass": "max_single_feature_auc",
            "regression": "max_single_feature_corr"}
MIN_CLASS_EVAL = 5         # строк класса, с которых его ROC-AUC вообще считается
MIN_REGRESSION_UNIQUE = 20 # меньше разных значений = это классы, а не число


def ptype(cfg: dict) -> str:
    return cfg["task"]["type"]


def usable(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Строки, которые идут в обучение и оценку: таргет известен, а для multiclass ещё и
    входит в утверждённые classes. Если отбрасывать нечего, df не меняется."""
    label = cfg["data"]["label"]
    keep = df[label].notna()
    if ptype(cfg) == "multiclass":
        keep &= df[label].isin(cfg["data"]["classes"])
    return df if keep.all() else df[keep].reset_index(drop=True)


def target(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """binary: 0/1 по positive_class; multiclass: номер класса в classes; regression: число."""
    y, kind = df[cfg["data"]["label"]].reset_index(drop=True), ptype(cfg)
    if kind == "binary":
        return (y == cfg["data"]["positive_class"]).astype(int)
    if kind == "multiclass":
        return y.map({c: i for i, c in enumerate(cfg["data"]["classes"])}).astype(int)
    return y.astype(float)


def too_few_rows(y: pd.Series, kind: str) -> str | None:
    """Почему по этим строкам нельзя посчитать главную метрику; None, если можно."""
    if kind == "regression":
        return None if y.nunique() > 1 else "все значения таргета одинаковы"
    counts = y.value_counts()
    enough = int((counts >= MIN_CLASS_EVAL).sum())
    if enough < 2:
        return f"меньше {MIN_CLASS_EVAL} строк одного из классов таргета"
    return None


def macro_auc(y: np.ndarray, proba: np.ndarray) -> float:
    """Среднее ROC-AUC «класс против остальных» по классам, где есть хотя бы
    MIN_CLASS_EVAL строк: у более редких оценка случайна."""
    y, scores = np.asarray(y), []
    for k in range(proba.shape[1]):
        n = int((y == k).sum())
        if MIN_CLASS_EVAL <= n < len(y):
            scores.append(roc_auc_score(y == k, proba[:, k]))
    return float(np.mean(scores))


def metrics(y, pred, kind: str) -> dict:
    if kind == "binary":
        auc = roc_auc_score(y, pred)
        return {"roc_auc": auc, "gini": 2 * auc - 1, "pr_auc": average_precision_score(y, pred)}
    p = np.asarray(pred, dtype=float)
    if kind == "multiclass":
        best = p.argmax(axis=1)
        return {"roc_auc": macro_auc(y, p), "accuracy": accuracy_score(y, best),
                "f1_macro": f1_score(y, best, average="macro", zero_division=0),
                "log_loss": log_loss(y, p / p.sum(axis=1, keepdims=True), labels=list(range(p.shape[1])))}
    return {"r2": r2_score(y, p), "rmse": math.sqrt(mean_squared_error(y, p)), "mae": mean_absolute_error(y, p)}


def _number(x) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def read_predictions(path: Path, n_rows: int, cfg: dict) -> list:
    """Вывод песочницы недоверенный. binary: список чисел в [0, 1]; multiclass: список строк
    по числу на класс, сумма 1; regression: список конечных чисел."""
    pred, kind = json.loads(path.read_text(encoding="utf-8")), ptype(cfg)
    if not isinstance(pred, list) or len(pred) != n_rows:
        raise ValueError("число предсказаний не совпадает с числом строк")
    if kind == "regression":
        if not all(_number(x) and abs(x) < 1e100 for x in pred):
            raise ValueError("предсказания должны быть конечными числами")
    elif kind == "binary":
        if not all(_number(x) and 0 <= x <= 1 for x in pred):
            raise ValueError("предсказания должны быть числами в [0, 1]")
    else:
        k = len(cfg["data"]["classes"])
        for row in pred:
            if not isinstance(row, list) or len(row) != k or not all(_number(x) and 0 <= x <= 1 for x in row) \
                    or abs(sum(row) - 1) > 1e-3:
                raise ValueError("предсказания должны быть вероятностями по каждому классу")
    return pred


def rounded(pred: list, digits: int) -> list:
    """Для отпечатка предсказаний: один формат для релиза и исходного run."""
    return [[round(x, digits) for x in p] if isinstance(p, list) else round(p, digits) for p in pred]
