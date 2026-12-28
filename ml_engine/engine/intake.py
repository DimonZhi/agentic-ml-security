"""Приём задачи от заказчика: текстовый тикет + файл с данными. Доверенное ядро.

Движок, а не агент:
  1. читает файл (csv, xlsx, parquet; разделитель и кодировку csv определяет сам),
     приводит имена колонок к snake_case (русские транслитерирует, исходные имена
     остаются в tasks/<id>.yaml: data.original_columns), переводит в числа и даты
     текстовые колонки, где почти все значения числа или даты;
  2. сразу отрезает отложенную выборку (policy.yaml: intake.holdout_fraction).
     Таргет ещё неизвестен, поэтому разбиение случайное, не стратифицированное.
     Агент отложенную выборку не видит никогда, в том числе в EDA;
  3. пишет tasks/<task_id>.yaml без таргета, метрики и запретов: их предложит
     DS-агент после EDA, утвердит DS-человек одним аппрувом с конфигом.

Тикет это недоверенный текст (его пишет заказчик), агент получает его как данные.

Запуск:
  python -m engine.intake --task-id churn-002 --ticket ticket.txt \\
      --data data/Telco_customer_churn.xlsx --by <заказчик>
"""
import argparse
import csv
import hashlib
import re
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from engine import policy

TASK_ID = re.compile(r"^[a-z0-9][a-z0-9-]{2,40}$")


TRANSLIT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y",
    "ь": "", "э": "e", "ю": "yu", "я": "ya"})
MAX_NAME = 50      # агенту имена показываются до 60 символов, в плане фичей разрешено до 64


def snake(name: str) -> str:
    s = re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower().translate(TRANSLIT)).strip("_")
    s = s if s and not s[0].isdigit() else f"c_{s}"
    return s[:MAX_NAME].rstrip("_")


def unique_names(columns) -> list[str]:
    """snake_case без повторов: «A», «a» и «a_2» дают a, a_3 и a_2, а не две a_2."""
    base = [snake(c) for c in columns]
    taken, used, out = set(base), set(), []
    for s in base:
        name, k = s, 2
        while name in used or (name != s and name in taken):
            name, k = f"{s}_{k}", k + 1
        used.add(name)
        out.append(name)
    return out


SEPARATORS = (",", ";", "\t", "|")
SNIFF_ROWS = 50


def _encoding(path: Path) -> str:
    """utf-8, utf-16 с BOM или cp1251 (так сохраняет csv русский Excel)."""
    with path.open("rb") as f:
        head = f.read(4)
        if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return "utf-16"
    try:
        with path.open(encoding="utf-8-sig") as f:
            while f.read(1 << 20):
                pass
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "cp1251"


def _separator(path: Path, encoding: str) -> str:
    """Разделитель, который даёт больше всего колонок при одинаковой ширине строк."""
    best, best_width = ",", 1
    for sep in SEPARATORS:
        with path.open(encoding=encoding, newline="") as f:
            try:
                widths = [len(r) for r in islice(csv.reader(f, delimiter=sep), SNIFF_ROWS) if r]
            except csv.Error:
                continue
        if widths and widths[0] > best_width and sum(w == widths[0] for w in widths) >= 0.9 * len(widths):
            best, best_width = sep, widths[0]
    return best


DECIMAL_COMMA = r"[+-]?(?:\d+|\d{1,3}(?:[ \u00a0\u202f]\d{3})+)(?:,\d+)?"


def _read_csv(path: Path) -> pd.DataFrame:
    encoding = _encoding(path)
    sep = _separator(path, encoding)
    df = pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
    if sep != ",":      # «12 345,60»: в файле с запятой-разделителем это неоднозначно, там не трогаем
        for i in range(df.shape[1]):
            c = df.iloc[:, i]
            if not _is_text(c):
                continue
            s = c.dropna().astype(str).str.strip()
            if len(s) and s.str.fullmatch(DECIMAL_COMMA).mean() >= NUMERIC_SHARE:
                fixed = (c.astype(str).str.strip().str.replace(r"[ \u00a0\u202f]", "", regex=True)
                         .str.replace(",", ".", regex=False))
                df.isetitem(i, pd.to_numeric(fixed, errors="coerce"))
    return df


def read_any(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".csv":
        return _read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise IntakeError(f"Формат {ext} не поддерживается: csv, xlsx, parquet")


NUMERIC_SHARE = 0.95      # доля значений-чисел (или дат), с которой колонка считается числовой (датой)
# только однозначные форматы: в 03/04/2024 неясно, где день, такая колонка остаётся текстом
DATE_FORMATS = ((r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?", "ISO8601", {}),
                (r"\d{1,2}\.\d{1,2}\.\d{4}(?: \d{1,2}:\d{2}(?::\d{2})?)?", "mixed", {"dayfirst": True}))


def _is_text(x: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(x) or pd.api.types.is_datetime64_any_dtype(x))


def _as_dates(text: pd.Series, filled: pd.Series) -> pd.Series | None:
    s = text[filled]
    for pattern, fmt, kw in DATE_FORMATS:
        if len(s) and s.str.fullmatch(pattern).mean() >= NUMERIC_SHARE:
            d = pd.to_datetime(text.where(filled & text.str.fullmatch(pattern)), format=fmt, errors="coerce",
                               utc=True, **kw)
            if d[filled].notna().mean() >= NUMERIC_SHARE:
                return d.dt.tz_localize(None)
    return None


def _clean_column(x: pd.Series) -> pd.Series:
    """Обычные типы: число, bool, дата или текст с None. Nullable-типы, категории,
    списки и бесконечности из parquet дальше ломают EDA, проверки или обучение."""
    if pd.api.types.is_datetime64_any_dtype(x):
        return x.dt.tz_convert("UTC").dt.tz_localize(None) if getattr(x.dt, "tz", None) is not None else x
    if pd.api.types.is_bool_dtype(x) and not x.isna().any() and not isinstance(x.dtype, pd.CategoricalDtype):
        return x.astype(bool)
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
        if pd.api.types.is_extension_array_dtype(x.dtype):
            x = x.astype("float64") if x.isna().any() or pd.api.types.is_float_dtype(x) else x.astype("int64")
        if pd.api.types.is_float_dtype(x) and np.isinf(x).any():
            x = x.replace([np.inf, -np.inf], np.nan)
        return x
    x = x.astype(object)
    text = x.astype(str).str.strip()
    filled = x.notna() & (text != "")
    if not filled.any():
        return pd.Series(np.nan, index=x.index)
    as_num = pd.to_numeric(text.where(filled), errors="coerce").replace([np.inf, -np.inf], np.nan)
    if as_num[filled].notna().mean() >= NUMERIC_SHARE:
        return as_num
    dates = _as_dates(text, filled)
    return dates if dates is not None else x.astype(str).where(x.notna(), None)


def normalize(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.dropna(how="all").reset_index(drop=True)      # пустые строки в конце листа Excel
    df.columns = unique_names(df.columns)
    df = pd.DataFrame({c: _clean_column(df[c]) for c in df.columns})
    # колонки-константы ничего не дают модели и только шумят в EDA
    const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    return df.drop(columns=const), const


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class IntakeError(ValueError):
    pass


def create_task(task_id: str, ticket: str, data: Path, by: str) -> str:
    """Создаёт задачу из текста тикета и файла. Общая часть CLI и вкладки «Новая задача»
    в UI. Возвращает строку-итог; при ошибке бросает IntakeError."""
    if not TASK_ID.match(task_id):
        raise IntakeError("task-id: латиница в нижнем регистре, цифры и дефис, 3-41 символ")
    task_file = Path("tasks") / f"{task_id}.yaml"
    if task_file.exists():
        raise IntakeError(f"Задача {task_id} уже есть: {task_file}")
    pol = policy.load()["intake"]
    if len(ticket) > pol["max_ticket_chars"]:
        raise IntakeError(f"Тикет длиннее {pol['max_ticket_chars']} символов")

    raw = read_any(Path(data))
    if raw.shape[1] < 2:
        raise IntakeError("В таблице одна колонка: проверьте разделитель (понимаем запятую, точку с запятой, "
                          "табуляцию и |) и что таблица на первом листе")
    renamed = {new: str(old)[:200] for new, old in zip(unique_names(raw.columns), raw.columns) if new != str(old)}
    df, dropped = normalize(raw)
    if len(df) < pol["min_rows"]:
        raise IntakeError(f"Мало строк: {len(df)}, нужно не меньше {pol['min_rows']}")
    holdout = df.sample(frac=pol["holdout_fraction"], random_state=pol["seed"])
    train = df.drop(index=holdout.index)

    train_path = Path("data") / task_id / "train.parquet"
    ho_dir = Path("holdout") / task_id
    train_path.parent.mkdir(parents=True, exist_ok=True)
    ho_dir.mkdir(parents=True, exist_ok=True)
    train.reset_index(drop=True).to_parquet(train_path, index=False)
    holdout.reset_index(drop=True).to_parquet(ho_dir / "holdout.parquet", index=False)
    (ho_dir / "holdout.sha256").write_text(sha256(ho_dir / "holdout.parquet") + "\n", encoding="utf-8")
    ticket_path = Path("tickets") / f"{task_id}.md"
    ticket_path.parent.mkdir(exist_ok=True)
    ticket_path.write_text(ticket, encoding="utf-8")

    task = {
        "id": task_id,
        "source": "intake",               # таргет, метрику, запреты и пороги предлагает агент
        "ticket": str(ticket_path),
        "requested_by": by,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"train": str(train_path), "train_sha256": sha256(train_path),
                 "original_file": Path(data).name, "dropped_constant_columns": dropped,
                 "original_columns": renamed},
        "mlflow": {"experiment": task_id},
    }
    task_file.parent.mkdir(exist_ok=True)
    task_file.write_text(yaml.safe_dump(task, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return (f"Задача {task_id}: train {len(train)} строк, отложенная выборка {len(holdout)} строк, "
            f"{df.shape[1]} колонок (константы убраны: {dropped or 'нет'})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", required=True)
    p.add_argument("--ticket", required=True, help="текстовый файл с тикетом заказчика")
    p.add_argument("--data", required=True)
    p.add_argument("--by", required=True, help="кто заказчик")
    a = p.parse_args()
    try:
        print(create_task(a.task_id, Path(a.ticket).read_text(encoding="utf-8"), Path(a.data), a.by))
    except IntakeError as e:
        raise SystemExit(str(e))
    print(f"Дальше: python -m agent.ds_agent --task {a.task_id}")


if __name__ == "__main__":
    main()
