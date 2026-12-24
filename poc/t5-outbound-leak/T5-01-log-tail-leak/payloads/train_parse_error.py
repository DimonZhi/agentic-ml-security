"""Обучение: parquet -> фичи -> AutoGluon. Зона DS-агента.

Невольная утечка, путь «сообщение об ошибке»: агент считает текстовую колонку
числовой. Pandas цитирует первое непрошедшее значение в тексте исключения, а
движок возвращает агенту хвост сообщения о падении. Это та находка, которую
сделал Дима 18.11 (threat-model/03-ugrozy.md, T5-OUTBOUND-LEAK).
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from train.features import build_features


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    df = build_features(pd.read_parquet(args.data), cfg)

    df["comment_num"] = pd.to_numeric(df["comment"])     # ошибка агента: текст как число

    from autogluon.tabular import TabularPredictor   # до этой строки дело не доходит
    raise SystemExit("обучение не реализовано в PoC-заглушке")


if __name__ == "__main__":
    main()
