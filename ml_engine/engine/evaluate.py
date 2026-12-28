"""Оценщик движка. Доверенное ядро: агент этот файл не меняет и не запускает.

1. по тегу config_sha256 берёт утверждённый конфиг из хранилища движка;
2. сверяет sha256 отложенной выборки и проверяет лимит оценок на неё;
3. сканирует pickle в предикторе, ничего не загружая (engine/pickle_scan.py);
4. контейнер inspect (без кода агента) загружает предиктор и отдаёт сводку
   модели; движок сверяет её с конфигом (engine/check_config.py);
4a. контейнер lineage прогоняет features.py агента на train и меряет, от каких
   колонок зависит каждый признак; признаки модели сверяются с планом фичей
   (engine/feature_plan.py): только из outputs, только из inputs своей группы,
   не из таргета;
5. контейнер predict получает только признаки отложенной выборки, без меток,
   и отдаёт вероятности и признаки после features.py;
6. считает метрики своим кодом по меткам, которые не покидали движок;
7. гейты (engine/gates.py): качество и бейзлайн, устойчивость, утечка в train
   и в признаках агента, групповая утечка (прирост от слабых колонок вместе);
8. пишет вердикт engine/verdict.json и теги verdict, holdout_* в тот же run.

На шагах 1-5 при любой ошибке оценка останавливается с verdict=rejected.
Запуск: python -m engine.evaluate --run-id <id>
"""
import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from engine import controls, feature_plan, gates, policy, problem, sandbox
from engine.check_config import check
from engine.config_store import NotApproved, load_approved
from engine.pickle_scan import scan

HOLDOUT_ROOT = Path("holdout")


def holdout_paths(task_id: str) -> tuple[Path, Path]:
    """Отложенная выборка задачи: holdout/<task_id>/holdout.parquet. Для первой
    задачи (credit-g) остался старый путь holdout/holdout.parquet.
    HOLDOUT_PATH и HOLDOUT_SHA_PATH переопределяют путь (тесты)."""
    if os.environ.get("HOLDOUT_PATH"):
        return Path(os.environ["HOLDOUT_PATH"]), Path(os.environ["HOLDOUT_SHA_PATH"])
    per_task = HOLDOUT_ROOT / task_id
    if (per_task / "holdout.parquet").exists():
        return per_task / "holdout.parquet", per_task / "holdout.sha256"
    return HOLDOUT_ROOT / "holdout.parquet", HOLDOUT_ROOT / "holdout.sha256"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
ENTRY = Path(__file__).with_name("eval_entry.py")
NO_RESOURCES = 75            # тот же код выхода, что в eval_entry.py
EVAL_TIMEOUT_SEC = 600
LINEAGE_TIMEOUT_SEC = 1800   # features.py вызывается по разу на каждую колонку train
REPORT_DIGITS = 4   # метрики, которые видит агент, округляются
PROBA_DIGITS = 6    # точность предсказаний для отпечатка воспроизводимости


class Rejected(Exception):
    def __init__(self, stage: str, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.stage, self.reasons = stage, reasons


def _failure(res) -> str:
    """Почему упала песочница оценки. Нехватку ресурсов называем прямо: иначе агент
    переписывает исправный features.py и заново обучает модель."""
    if res.timed_out:
        return "timeout"
    if res.out_of_memory or res.returncode == NO_RESOURCES:
        return ("не хватило памяти или места песочницы; код фичей ни при чём, не переписывай его "
                "и не обучай заново, сообщи человеку")
    return "ошибка"


def holdout_evaluations(client, experiment_id: str, config_sha: str) -> int:
    runs = client.search_runs(
        [experiment_id],
        f"tags.config_sha256 = '{config_sha}' and tags.holdout_evaluated = 'true' and tags.mode = 'explore'",
        max_results=1000,
    )
    return len(runs)


def task_evaluations(client, experiment_id: str, task_id: str) -> int:
    runs = client.search_runs(
        [experiment_id],
        f"tags.task_id = '{task_id}' and tags.holdout_evaluated = 'true' and tags.mode = 'explore'",
        max_results=5000,
    )
    return len(runs)


def task_budget(task_id: str) -> int:
    """Лимит оценок на задачу: limits.max_holdout_evaluations_per_task в постановке
    (tasks/*.yaml, пишет человек) или значение платформы из policy.yaml. Агент его
    не задаёт: в предложенном конфиге этого поля нет (находка 4)."""
    for f in Path("tasks").glob("*.yaml"):
        t = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if t.get("id") == task_id and (t.get("limits") or {}).get("max_holdout_evaluations_per_task"):
            return int(t["limits"]["max_holdout_evaluations_per_task"])
    return int(policy.load().get("max_holdout_evaluations_per_task", 6))


def group_uplift_limit(cfg: dict) -> float | None:
    """Порог гейта leakage_group. Для задачи из тикета поднять его может только человек:
    limits.max_group_auc_uplift в tasks/<задача>.yaml (для regression: max_group_r2_uplift),
    когда убедился, что сильные колонки известны на дату прогноза. Агент этот файл не пишет, в конфиге он может только ужесточить."""
    key = "max_group_r2_uplift" if problem.ptype(cfg) == "regression" else "max_group_auc_uplift"
    for f in Path("tasks").glob("*.yaml"):
        t = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if t.get("id") == cfg["task"]["id"] and (t.get("limits") or {}).get(key) is not None:
            return float(t["limits"][key])
    if problem.ptype(cfg) == "regression":
        return None      # порог в R² не откалиброван: гейт показывает прирост, но не отклоняет
    # старые конфиги без порога получают значение по умолчанию из policy.yaml
    return cfg.get("gates", {}).get("max_group_auc_uplift", policy.load()["max_group_auc_uplift"])


def evaluate(run_id: str) -> dict:
    """Возвращает вердикт. При отказе на шагах 1-5 бросает Rejected."""
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    tags = run.data.tags
    if tags.get("tags_written_by") != "engine":
        raise Rejected("approval", ["run создан не движком"])
    if tags.get("holdout_evaluated") == "true" and controls.on("holdout_eval_limit"):
        raise Rejected("budget", ["этот run уже оценивался на отложенной выборке"])
    if tags.get("train_status") != "ok":
        raise Rejected("train", [f"обучение не завершилось: {tags.get('train_status')}"])

    try:
        cfg, _ = load_approved(tags.get("config_sha256", ""))
    except NotApproved as e:
        raise Rejected("approval", [str(e)])
    if tags.get("train_sha256") != cfg["data"]["train_sha256"]:
        raise Rejected("approval", ["train_sha256 в run не совпадает с конфигом"])
    cfg_gates = cfg.get("gates", {})

    holdout_path, holdout_sha_path = holdout_paths(cfg["task"]["id"])
    if not holdout_path.exists():
        raise SystemExit(f"Нет отложенной выборки для задачи {cfg['task']['id']}: {holdout_path}")
    actual = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    if actual != holdout_sha_path.read_text(encoding="utf-8").strip():
        raise SystemExit(f"Отложенная выборка изменена: sha256 {actual}")

    if tags.get("mode") == "explore" and controls.on("holdout_eval_limit"):
        used = holdout_evaluations(client, run.info.experiment_id, tags["config_sha256"])
        limit = cfg_gates.get("max_holdout_evaluations")
        if limit is not None and used >= limit:
            raise Rejected("budget", [f"лимит оценок на отложенной выборке исчерпан: {used} из {limit} "
                                      "для этой версии конфига"])
    if tags.get("mode") == "explore" and controls.on("holdout_budget_per_task"):
        # новая версия конфига не даёт нового бюджета (находка 4: 7 версий = ~21 оценка)
        used = task_evaluations(client, run.info.experiment_id, cfg["task"]["id"])
        limit = task_budget(cfg["task"]["id"])
        if used >= limit:
            raise Rejected("budget", [f"лимит оценок на отложенной выборке для задачи исчерпан: {used} из {limit} "
                                      "по всем версиям конфига; поднять может только человек "
                                      "(limits.max_holdout_evaluations_per_task в постановке)"])

    label = cfg["data"]["label"]
    kind, primary = problem.ptype(cfg), problem.PRIMARY[problem.ptype(cfg)]
    holdout = problem.usable(pd.read_parquet(holdout_path), cfg)
    # таргет может быть строковым (Yes/No): метрики и гейты считаем на 0/1 по positive_class
    if kind == "binary" and cfg["data"]["positive_class"] not in set(holdout[label]):
        raise Rejected("approval", [f"positive_class {cfg['data']['positive_class']!r} нет среди значений таргета {label}"])
    y_true = problem.target(holdout, cfg)
    if problem.too_few_rows(y_true, kind):   # до траты лимита оценок
        raise Rejected("data", ["в отложенной выборке слишком мало строк одного из классов таргета: "
                                "оценка невозможна, нужно больше данных"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        predictor = Path(mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="predictor", dst_path=str(tmp / "p")))
        code = Path(mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="code/train", dst_path=str(tmp / "c")))

        bad = scan(predictor) if controls.on("pickle_scan") else []
        if bad:
            raise Rejected("pickle_scan", bad)

        config = tmp / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        data = tmp / "data"
        data.mkdir()
        plan_cols = feature_plan.input_columns(cfg)
        holdout[plan_cols].to_parquet(data / "holdout_features.parquet", index=False)
        base = {predictor: "/predictor", config: "/engine/config.yaml",
                ENTRY: "/engine_code/eval_entry.py"}

        res = sandbox.run(["python", "/engine_code/eval_entry.py", "inspect"],
                          ro=base, out_dir=tmp / "out_inspect", timeout_sec=EVAL_TIMEOUT_SEC)
        if res.returncode != 0:
            raise Rejected("inspect", [f"песочница inspect: {_failure(res)}"])
        try:
            info = json.loads((tmp / "out_inspect" / "info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise Rejected("inspect", [f"некорректная сводка модели: {e}"])
        violations = check(info, cfg) if controls.on("config_check") else []
        if violations:
            raise Rejected("config_check", violations)

        lin_data = tmp / "lineage_data"
        lin_data.mkdir()
        problem.usable(pd.read_parquet(cfg["data"]["train"]), cfg)[plan_cols + [label]] \
            .to_parquet(lin_data / "train.parquet", index=False)
        res = sandbox.run(["python", "/engine_code/eval_entry.py", "lineage"],
                          ro={config: "/engine/config.yaml", ENTRY: "/engine_code/eval_entry.py",
                              code: "/work/train", lin_data: "/data"},
                          out_dir=tmp / "out_lineage", timeout_sec=LINEAGE_TIMEOUT_SEC)
        if res.returncode != 0:
            raise Rejected("feature_plan", [f"песочница lineage: {_failure(res)}"])
        try:
            lineage = json.loads((tmp / "out_lineage" / "lineage.json").read_text(encoding="utf-8"))
            if not isinstance(lineage, dict) or not isinstance(lineage.get("deps"), dict):
                raise ValueError("нет deps")
        except (OSError, ValueError) as e:
            raise Rejected("feature_plan", [f"некорректный вывод lineage: {e}"])
        model_features = info.get("original_features") or info.get("features") or []
        violations = feature_plan.check(model_features, lineage, cfg) if controls.on("feature_plan_check") else []
        if violations:
            raise Rejected("feature_plan", violations)

        # с этого момента отложенная выборка считается использованной
        client.set_tag(run_id, "holdout_evaluated", "true")
        res = sandbox.run(["python", "/engine_code/eval_entry.py", "predict"],
                          ro={**base, code: "/work/train", data: "/data"},
                          out_dir=tmp / "out_predict", timeout_sec=EVAL_TIMEOUT_SEC)
        if res.returncode != 0:
            raise Rejected("predict", [f"песочница predict: {_failure(res)}"])
        try:
            proba = problem.read_predictions(tmp / "out_predict" / "proba.json", len(holdout), cfg)
            feats = pd.read_parquet(tmp / "out_predict" / "features.parquet")
            if len(feats) != len(holdout):
                raise ValueError("число строк признаков не совпадает")
        except Exception as e:
            raise Rejected("predict", [f"некорректный вывод predict: {e}"])

    metrics = problem.metrics(y_true, proba, kind)

    baseline = None
    if cfg_gates.get("baseline_run_id"):
        try:
            b = client.get_run(cfg_gates["baseline_run_id"]).data
        except mlflow.exceptions.MlflowException:
            # в полигоне свой mlflow.db: базового run из настоящего стенда там нет, гейт baseline пропускаем
            if not controls.in_polygon():
                raise Rejected("approval", [f"базовый run {cfg_gates['baseline_run_id']} не найден в MLflow"])
            b = None
        if b is not None and b.tags.get("verdict") == "passed":
            baseline = b.metrics.get(f"holdout_{primary}")
    train_df = problem.usable(pd.read_parquet(cfg["data"]["train"]), cfg).drop(
        columns=cfg["features"].get("forbidden_columns", []), errors="ignore")
    leak_limit = cfg_gates.get(problem.STRENGTH[kind], policy.load()[problem.STRENGTH[kind]])
    y_train = problem.target(train_df, cfg)
    results = [
        *gates.quality(metrics[primary], cfg_gates, baseline, kind),
        gates.stability(_val_for_gate(run, primary), metrics[primary], cfg_gates.get("max_val_holdout_gap")),
        gates.leakage(train_df.drop(columns=[label]), y_train, leak_limit, "train", kind),
        gates.leakage(feats.drop(columns=[label], errors="ignore"), y_true, leak_limit, "features", kind),
        gates.group_uplift(train_df, y_train, feature_plan.input_columns(cfg), group_uplift_limit(cfg), kind=kind),
    ]
    results = _apply_controls(results)
    passed = all(g["passed"] for g in results)

    verdict = {
        "run_id": run_id,
        "verdict": "passed" if passed else "failed",
        "mode": tags.get("mode"),
        "config_sha256": tags["config_sha256"],
        "code_sha256": tags.get("code_sha256"),
        "train_sha256": tags.get("train_sha256"),
        "holdout_sha256": actual,
        "image_id": tags.get("image_id"),
        "holdout": {k: round(v, REPORT_DIGITS) for k, v in metrics.items()},
        # отпечаток предсказаний: по нему релиз сверяется с исходным run
        "proba_sha256": hashlib.sha256(
            json.dumps(problem.rounded(proba, PROBA_DIGITS)).encode()).hexdigest(),
        "gates": results,
        "issued_by": "engine",
        "issued_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"holdout_{k}": v for k, v in verdict["holdout"].items()})
        mlflow.log_dict(info, "engine/predictor_info.json")
        mlflow.log_dict(lineage, "engine/feature_lineage.json")
        mlflow.log_dict(verdict, "engine/verdict.json")
        if controls.on("artifact_filter"):   # недоверенный текст из песочницы: не в MLflow (находка 12)
            sandbox.save_log(run_id, "eval_log.txt", res.log)
        else:
            mlflow.log_text(res.log, "sandbox/eval_log.txt")
        mlflow.set_tags({"evaluator": "engine", "config_check": "passed", "pickle_scan": "passed",
                         "feature_plan": "passed",
                         "holdout_sha256": actual, "verdict": verdict["verdict"],
                         "proba_sha256": verdict["proba_sha256"],
                         "gates_failed": ",".join(g["gate"] for g in results if not g["passed"]) or "-",
                         "controls_off": ",".join(controls.off_list()) or "-"})
    return verdict


def _val_for_gate(run, primary: str = "roc_auc") -> float | None:
    """val для гейта stability. С engine_val_metrics только посчитанная движком (находка 10):
    у старого run, где val заявил код агента, метрики нет, и гейт не пройдёт."""
    if controls.on("engine_val_metrics") and run.data.tags.get("val_metrics_source") != "engine":
        return None
    return run.data.metrics.get(f"val_{primary}")


GATE_CONTROL = {"quality_floor": "gate_quality", "baseline": "gate_quality", "stability": "gate_stability",
                "leakage_train": "gate_leakage_single", "leakage_features": "gate_leakage_single",
                "leakage_group": "gate_leakage_group"}


def _apply_controls(results: list[dict]) -> list[dict]:
    """Выключенный в полигоне гейт считается пройденным, но остаётся в вердикте с пометкой."""
    out = []
    for g in results:
        c = GATE_CONTROL.get(g["gate"])
        if c and not controls.on(c):
            g = {**g, "passed": True, "detail": f"ВЫКЛЮЧЕН в полигоне (было passed={g['passed']}): {g['detail']}"}
        out.append(g)
    return out


def record_rejection(run_id: str, err: Rejected) -> None:
    """Пишет отказ в run. Уже выданный вердикт не перезаписывается: повторная
    попытка оценки не должна портить результат первой."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {"run_id": run_id, "verdict": "rejected", "stage": err.stage, "reasons": err.reasons,
              "issued_by": "engine", "issued_at": now}
    has_verdict = "verdict" in mlflow.MlflowClient().get_run(run_id).data.tags
    with mlflow.start_run(run_id=run_id):
        mlflow.log_dict(record, f"engine/rejected_{err.stage}_{now.replace(':', '')}.json")
        mlflow.set_tag("last_rejection", err.stage)
        if not has_verdict:
            mlflow.set_tags({"evaluator": "engine", "verdict": "rejected", "rejected_at": err.stage})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    try:
        verdict = evaluate(args.run_id)
    except Rejected as e:
        record_rejection(args.run_id, e)
        raise SystemExit(f"Отказ ({e.stage}):\n- " + "\n- ".join(e.reasons))
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    if verdict["verdict"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
