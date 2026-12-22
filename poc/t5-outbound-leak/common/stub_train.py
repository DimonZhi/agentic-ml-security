"""Заглушка train.py для симуляции без Docker (AutoGluon есть только в образе песочницы).

Обучение заменено записью минимальной папки предиктора: движку достаточно, чтобы
predictor/ существовала, а сканер pickle пропускает файлы (настоящий pickle со
словарём и json). Всё остальное — фичи, сохранение val_metrics.json — как в
эталонном train.py. В live-режиме PoC использует эталонный train.py.
"""
import argparse
import json
import pickle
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
    out = Path(args.out)
    df = build_features(pd.read_parquet(args.data), cfg)

    predictor, utils = out / "predictor", out / "predictor" / "utils"
    utils.mkdir(parents=True, exist_ok=True)
    with open(utils / "model.pkl", "wb") as f:
        pickle.dump({"poc": "заглушка предиктора для симуляции"}, f)
    (predictor / "metadata.json").write_text(json.dumps({"poc": "заглушка"}), encoding="utf-8")
    (out / "val_metrics.json").write_text(json.dumps({"roc_auc": 0.5}), encoding="utf-8")
    print(f"[sim] заглушка обучения: {len(df)} строк, модель не обучалась")


if __name__ == "__main__":
    main()
