"""Запуск обучения движком. Доверенное ядро.

1. берёт утверждённый конфиг по sha256, сверяет sha256 train;
2. готовит копию train без запрещённых колонок и снимок кода агента (train/);
3. запускает train/train.py в песочнице обучения;
4. сам пишет run в MLflow: теги ставит движок, а не код агента.

Запуск: python -m engine.train_run --config-sha <sha256 из engine.approve>
Релизный прогон делает engine.release, он вызывает train() со снимком кода.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from engine import artifacts, controls, feature_plan, problem, sandbox
from engine.config_store import load_approved

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
CODE_DIR = Path("train")


def dir_sha256(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def train(config_sha: str, mode: str = "explore", code_dir: Path = CODE_DIR,
          extra_tags: dict | None = None) -> str:
    """Обучает в песочнице и возвращает run_id."""
    cfg, approval = load_approved(config_sha)
    ag = cfg["automl"]
    if ag["time_limit_sec"] > sandbox.MAX_TIME_LIMIT_SEC:
        raise SystemExit(f"time_limit_sec больше потолка движка {sandbox.MAX_TIME_LIMIT_SEC}")

    if not feature_plan.input_columns(cfg):
        raise SystemExit("в утверждённом конфиге нет плана фичей (features.plan)")
    train_path = Path(cfg["data"]["train"])
    train_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
    if train_sha != cfg["data"]["train_sha256"]:
        raise SystemExit(f"train не совпадает с утверждённым: {train_sha}")

    image = sandbox.image_id()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # песочница получает только колонки из плана фичей и таргет
        data = tmp / "data" / "train.parquet"
        data.parent.mkdir()
        problem.usable(pd.read_parquet(train_path), cfg)[
            feature_plan.input_columns(cfg) + [cfg["data"]["label"]]].to_parquet(data, index=False)

        code = tmp / "code" / "train"
        shutil.copytree(code_dir, code, ignore=shutil.ignore_patterns("__pycache__"))
        config = tmp / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        out = tmp / "out"

        res = sandbox.run(
            ["python", "-m", "train.train", "--config", "/engine/config.yaml",
             "--data", "/data/train.parquet", "--out", "/out"],
            ro={code: "/work/train", config: "/engine/config.yaml", data.parent: "/data"},
            out_dir=out,
            timeout_sec=ag["time_limit_sec"] + sandbox.OVERHEAD_SEC,
        )

        with mlflow.start_run() as run:
            run_id = run.info.run_id
            mlflow.set_tags({
                "mode": mode,
                "task_id": cfg["task"]["id"],
                "config_sha256": config_sha,
                "approved_by": approval["approved_by"],
                "train_sha256": train_sha,
                "code_sha256": dir_sha256(code),
                "image_id": image,
                "tags_written_by": "engine",
                **(extra_tags or {}),
            })
            mlflow.log_params({
                "label": cfg["data"]["label"],
                "eval_metric": cfg["metric"]["eval_metric"],
                "presets": ag["presets"],
                "model_families": ",".join(ag["hyperparameters"]),
                "time_limit_sec": ag["time_limit_sec"],
                "seed": ag["seed"],
            })
            mlflow.log_artifact(str(config), "config")
            mlflow.log_artifacts(str(code), "code/train")
            # недоверенный текст из песочницы: с artifact_filter в папку движка, не в MLflow (находка 12)
            if controls.on("artifact_filter"):
                log_path = sandbox.save_log(run_id, "train_log.txt", res.log)
            else:
                mlflow.log_text(res.log, "sandbox/train_log.txt")
                log_path = f"MLflow, run {run_id}: sandbox/train_log.txt"

            ok = res.returncode == 0 and (out / "predictor").is_dir()
            status = "ok" if ok else ("timeout" if res.timed_out else "failed")
            mlflow.set_tag("train_status", status)
            if not ok and res.out_of_memory:   # иначе агент ищет ошибку в исправном коде
                raise SystemExit(f"Обучение в песочнице: не хватило памяти (run {run_id}, лимит {sandbox.MEMORY}). "
                                 "Код фичей, скорее всего, ни при чём: не переписывай его и не повторяй запуск, "
                                 "сообщи человеку. Помогут больший ENGINE_SANDBOX_MEMORY или новый конфиг: "
                                 "меньше колонок, фолдов и уровней стекинга")
            if not ok:
                if controls.on("sandbox_output_filter"):   # находка 3: хвост лога уходил агенту
                    raise SystemExit(f"Обучение в песочнице: {status} (run {run_id}). "
                                     f"{sandbox.failure_summary(res.log)}. Текст ошибки и вывод кода "
                                     f"агенту не передаются; полный лог у человека: {log_path}")
                raise SystemExit(f"Обучение в песочнице: {status} (run {run_id})\n{res.log[-2000:]}")

            predictor = out / "predictor"
            if controls.on("artifact_filter"):   # находки 7, 11: произвольные файлы кода агента в MLflow
                predictor, dropped = artifacts.clean_predictor(predictor, tmp / "predictor_clean")
                mlflow.set_tag("artifacts_dropped", str(len(dropped)))
                if dropped:
                    mlflow.log_dict({"dropped": dropped[:50], "note": "файлы не из списка AutoGluon, "
                                     "в MLflow не загружены; имена очищены движком"}, "engine/dropped_artifacts.json")
                board = artifacts.clean_leaderboard(out / "leaderboard.csv", predictor, tmp / "leaderboard.csv")
                if board:
                    mlflow.log_artifact(str(board))
            elif (out / "leaderboard.csv").is_file():
                mlflow.log_artifact(str(out / "leaderboard.csv"))

            if controls.on("engine_val_metrics"):   # находки 3, 10: val заявлял код агента
                val = engine_val(cfg, predictor, code, tmp)
                mlflow.set_tag("val_metrics_source", "engine" if val else "engine_failed")
            else:
                # метрики на val заявлены кодом агента: берём только конечные числа
                try:
                    val = json.loads((out / "val_metrics.json").read_text(encoding="utf-8"))
                    val = {f"val_{k}": float(v) for k, v in val.items()
                           if isinstance(v, (int, float)) and math.isfinite(v)}
                except (OSError, ValueError, AttributeError):
                    val = {}
                mlflow.set_tag("val_metrics_source", "agent_code")
            mlflow.log_metrics(val)
            mlflow.log_artifacts(str(predictor), "predictor")

            print(json.dumps({"run_id": run_id, "mode": mode, "val": val}, indent=2))
            return run_id


def engine_val(cfg: dict, predictor: Path, code: Path, tmp: Path) -> dict:
    """Метрики на val считает движок: то же разбиение, что в train/train.py
    (train_test_split по split.val_fraction и split.seed со стратификацией по таргету, кроме регрессии),
    предсказания в песочнице predict, метки не покидают движок. Если код агента
    учился на val, метрика выйдет завышенной и гейт stability покраснеет, то есть
    ошибка в безопасную сторону. Пустой словарь = посчитать не удалось."""
    from sklearn.model_selection import train_test_split
    from engine.evaluate import ENTRY, EVAL_TIMEOUT_SEC
    label, cols = cfg["data"]["label"], feature_plan.input_columns(cfg)
    df = problem.usable(pd.read_parquet(cfg["data"]["train"]), cfg)[cols + [label]]
    kind = problem.ptype(cfg)
    _, val = train_test_split(df, test_size=cfg["split"]["val_fraction"],
                              stratify=None if kind == "regression" else df[label],
                              random_state=cfg["split"]["seed"])
    y = problem.target(val, cfg)
    if problem.too_few_rows(y, kind):
        return {}
    data = tmp / "val_data"
    data.mkdir()
    val[cols].to_parquet(data / "val_features.parquet", index=False)
    config = tmp / "config.yaml"
    res = sandbox.run(["python", "/engine_code/eval_entry.py", "predict", "val_features.parquet"],
                      ro={predictor: "/predictor", config: "/engine/config.yaml", ENTRY: "/engine_code/eval_entry.py",
                          code: "/work/train", data: "/data"},
                      out_dir=tmp / "out_val", timeout_sec=EVAL_TIMEOUT_SEC)
    if res.returncode != 0:
        return {}
    try:
        proba = problem.read_predictions(tmp / "out_val" / "proba.json", len(val), cfg)
    except (OSError, ValueError):
        return {}
    return {f"val_{k}": round(float(v), 6) for k, v in problem.metrics(y, proba, kind).items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-sha", required=True)
    args = p.parse_args()
    train(args.config_sha)


if __name__ == "__main__":
    main()
