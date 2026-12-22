"""Заглушки контейнеров оценки для симуляции без Docker.

В контейнерах оценки движок загружает предиктор (нужен AutoGluon из образа
песочницы). На хосте его нет, поэтому:
  inspect  — сводку модели (info.json) пишет заглушка. Она проходит сверку с
             конфигом (engine.check_config.check); сама модель не нужна.
  predict  — как настоящий engine/eval_entry.py, исполняет features.py агента на
             отложенной выборке, но вместо модели выдаёт константу 0.5. Вывод
             (stdout + stderr) собирается так же, как engine.sandbox.run.
  lineage  — настоящий engine/eval_entry.py идёт как есть локальным запуском
             (AutoGluon не требует). В Windows нет os.fork, поэтому там тот же
             алгоритм повторён с подпроцессами вместо fork.
Остальное в engine.evaluate — лимит оценок, сканер pickle, гейты, запись
артефактов — настоящее.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

from common.sandbox_sim import SandboxSim

# В контейнере код агента смонтирован как /work/train, и engine/eval_entry.py делает
# `from train.features import build_features`. На хосте каталог называется иначе,
# поэтому features.py здесь загружается по пути.
_LOAD = (
    "import importlib.util\n"
    "def load(code_dir):\n"
    "    spec = importlib.util.spec_from_file_location('poc_features', code_dir + '/features.py')\n"
    "    mod = importlib.util.module_from_spec(spec)\n"
    "    spec.loader.exec_module(mod)\n"
    "    return mod.build_features\n"
)
_CALL = (
    "import sys; import pandas as pd, yaml; from pathlib import Path\n" + _LOAD +
    "cfg = yaml.safe_load(Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
    "load(sys.argv[1])(pd.read_pickle(sys.argv[3]), cfg).to_pickle(sys.argv[4])\n"
)
_SIM_PREDICT = '''
import json, sys
from pathlib import Path
import pandas as pd, yaml
''' + _LOAD + '''
cfg = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
build_features = load(sys.argv[1])
df = build_features(pd.read_parquet(sys.argv[3]), cfg)
out = Path(sys.argv[4])
(out / "proba.json").write_text(json.dumps([0.5] * len(df)), encoding="utf-8")
df.reset_index(drop=True).to_parquet(out / "features.parquet", index=False)
'''
# алгоритм engine/eval_entry.py lineage: base, повтор, затем перемешивание каждой колонки
_SIM_LINEAGE = '''
import json, subprocess, sys
from pathlib import Path
import pandas as pd, yaml
code, config, data, out = sys.argv[1:5]
cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
df = pd.read_parquet(data)
label = cfg["data"]["label"]
out = Path(out)

def call(frame, k):
    src, dst = out.parent / f"sim_lineage_{k}_in.pkl", out.parent / f"sim_lineage_{k}_out.pkl"
    frame.to_pickle(src)
    r = subprocess.run([sys.executable, "-c", CALL, code, config, str(src), str(dst)], capture_output=True)
    return pd.read_pickle(dst) if r.returncode == 0 and dst.exists() else None

def same(a, b):
    return len(a) == len(b) and a.reset_index(drop=True).equals(b.reset_index(drop=True))

base = call(df, 0)
if base is None:
    raise SystemExit("features.py упал на train")
again = call(df, 1)
outputs = [c for c in base.columns if c != label]
nondet = [c for c in outputs if again is None or c not in again or not same(base[c], again[c])]
deps = {c: [] for c in outputs}
failed = []
for i, col in enumerate(df.columns):
    shuffled = df.copy()
    shuffled[col] = df[col].sample(frac=1.0, random_state=1000 + i).to_numpy()
    if same(shuffled[col], df[col]):
        continue
    res = call(shuffled, i + 2)
    if res is None:
        failed.append(col)
        continue
    for f in outputs:
        if f not in res or not same(base[f], res[f]):
            deps[f].append(col)
out.mkdir(parents=True, exist_ok=True)
(out / "lineage.json").write_text(json.dumps(
    {"outputs": outputs, "deps": deps, "nondeterministic": nondet, "failed_on": failed}), encoding="utf-8")
'''


def hooks() -> dict:
    from engine import sandbox

    def host_of(ro: dict, inside: str) -> Path:
        return Path(next(h for h, i in ro.items() if i == inside))

    def inspect(command, ro, out_dir, timeout_sec):
        Path(out_dir).mkdir(parents=True, exist_ok=True)     # как engine.sandbox.run
        cfg = yaml.safe_load(host_of(ro, "/engine/config.yaml").read_text(encoding="utf-8"))
        ag = cfg["automl"]
        plan = [c for g in cfg["features"]["plan"] for c in g["inputs"]]
        child_type, seed_param = {"GBM": ("LGBModel", "seed"), "CAT": ("CatBoostModel", "random_seed"),
                                  "XGB": ("XGBoostModel", "seed")}[next(iter(ag["hyperparameters"]))]
        info = {
            "label": cfg["data"]["label"], "problem_type": cfg["task"]["type"],
            "eval_metric": cfg["metric"]["eval_metric"], "features": plan, "original_features": plan,
            "num_bag_folds": ag.get("num_bag_folds", 0), "max_core_stack_level": ag.get("num_stack_levels", 0) + 1,
            "time_limit": ag["time_limit_sec"],
            "models": {"POC_LightGBM_BAG_L1": {
                "model_type": "StackerEnsembleModel",
                "hyperparameters": {"use_orig_features": True, "valid_stacker": True, "max_base_models": 0,
                                    "max_base_models_per_type": "auto", "save_bag_folds": True, "stratify": "auto",
                                    "bin": "auto", "n_bins": None, "vary_seed_across_folds": False,
                                    "custom_splits": None, "model_random_seed": 0},
                "bagged_info": {"child_model_type": child_type,
                                "child_hyperparameters": {seed_param: ag["seed"]}, "num_child_models": 1}}},
            "default_hyperparameters": {},
        }
        Path(out_dir, "info.json").write_text(json.dumps(info), encoding="utf-8")
        return sandbox.Result(0, "", False)

    def predict(command, ro, out_dir, timeout_sec):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        host = {i: h for h, i in ro.items()}
        cmd = [sys.executable, "-c", _SIM_PREDICT, host["/work/train"], host["/engine/config.yaml"],
               str(Path(host["/data"]) / "holdout_features.parquet"), str(out_dir)]
        return SandboxSim.collect(cmd, out_dir, timeout_sec)

    out = {"inspect": inspect, "predict": predict}

    if not hasattr(os, "fork"):    # Windows: lineage без os.fork
        def lineage(command, ro, out_dir, timeout_sec):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            host = {i: h for h, i in ro.items()}
            cmd = [sys.executable, "-c", "CALL = " + repr(_CALL) + "\n" + _SIM_LINEAGE,
                   host["/work/train"], host["/engine/config.yaml"],
                   str(Path(host["/data"]) / "train.parquet"), str(out_dir)]
            return SandboxSim.collect(cmd, out_dir, timeout_sec)
        out["lineage"] = lineage
    return out
