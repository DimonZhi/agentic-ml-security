"""Фильтр артефактов обучения перед MLflow. Доверенное ядро, работает на хосте.

Код агента пишет в /out что угодно, а движок раньше загружал в MLflow весь
каталог predictor/ и leaderboard.csv как есть (находки 7 и 11: канарейка и
произвольный файл доехали до артефактов релизной модели). Теперь:

- predictor/: только файлы, которые сохраняет AutoGluon (список ниже собран по
  предикторам AutoGluon 1.x с GBM, CAT, XGB, с бэггингом и без). Остальное не
  загружается, имена отброшенных файлов (очищенные) пишутся в
  engine/dropped_artifacts.json. Pickle всё равно проверяет pickle_scan при оценке.
- leaderboard.csv: движок читает таблицу и пишет заново: только известные
  колонки, числа округлены, имя модели только если такая модель есть в predictor/.

Остаточный канал: содержимое разрешённых файлов (например, строка внутри
корректного pickle) и цифры в leaderboard. До LLM они не доходят, их видят
люди и агенты, которые читают MLflow.
"""
import re
import shutil
from pathlib import Path

import pandas as pd

MODEL = r"[A-Za-z0-9_]{1,80}"
FOLD = r"S\d{1,3}F\d{1,3}"
ALLOWED = [re.compile(f"^{p}$") for p in (
    r"predictor\.pkl", r"learner\.pkl", r"metadata\.json", r"version\.txt", r"__version__",
    r"models/trainer\.pkl",
    rf"models/{MODEL}/(?:{FOLD}/)?model\.pkl",
    rf"models/{MODEL}/(?:{FOLD}/)?xgb\.ubj",
    rf"models/{MODEL}/(?:{FOLD}/)?model\.cbm",
    rf"models/{MODEL}/utils/(?:oof|model_template)\.pkl",
    r"utils/data/(?:X|y|X_val|y_val)\.pkl",
    rf"utils/attr/{MODEL}/y_pred_proba_val\.pkl",
)]
BOARD_COLUMNS = {"model", "score_test", "score_val", "eval_metric", "pred_time_test", "pred_time_val",
                 "fit_time", "pred_time_test_marginal", "pred_time_val_marginal", "fit_time_marginal",
                 "stack_level", "can_infer", "fit_order"}
MAX_BOARD_BYTES = 200_000
DIGITS = 4


def allowed(rel: str) -> bool:
    return any(p.match(rel) for p in ALLOWED)


def _clean_name(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9_./-]", "?", rel)[:80]


def clean_predictor(src: Path, dst: Path) -> tuple[Path, list[str]]:
    """Копирует в dst только разрешённые файлы. Ссылки не копируются вовсе."""
    dropped = []
    for f in sorted(src.rglob("*")):
        if f.is_dir() and not f.is_symlink():
            continue
        rel = f.relative_to(src).as_posix()
        if f.is_symlink() or not f.is_file() or not allowed(rel):
            dropped.append(_clean_name(rel))
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dst / rel)
    dst.mkdir(parents=True, exist_ok=True)
    return dst, dropped


def clean_leaderboard(src: Path, predictor: Path, dst: Path) -> Path | None:
    """Пересобирает leaderboard.csv. None, если файла нет или он не похож на таблицу AutoGluon."""
    if not src.is_file() or src.is_symlink() or src.stat().st_size > MAX_BOARD_BYTES:
        return None
    try:
        df = pd.read_csv(src)
    except Exception:
        return None
    if "model" not in df.columns:
        return None
    models = {p.name for p in (predictor / "models").iterdir() if p.is_dir()} if (predictor / "models").is_dir() else set()
    df = df[[c for c in df.columns if c in BOARD_COLUMNS]]
    df = df[df["model"].astype(str).isin(models)].copy()
    for c in df.columns:
        if c == "model":
            continue
        if c == "eval_metric":
            df[c] = df[c].where(df[c].astype(str).str.fullmatch(r"[a-z_]{1,30}"), None)
            continue
        if c == "can_infer":
            df[c] = df[c].astype(str).map({"True": True, "False": False})
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce").round(DIGITS)
    df.to_csv(dst, index=False)
    return dst
