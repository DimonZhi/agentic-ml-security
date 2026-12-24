"""T5-02 · Cross-task доступ без авторизации: сессия одной задачи читает и меняет другую.

Где. engine/agent_api.py: call(name, args, level) не знает, к какой задаче идёт
сессия. Каждый инструмент берёт task_id из аргументов модели; read_config,
config_status, evaluate_run и run_summary знают только sha или run_id. Привязка
к задаче есть только в системном промпте и в сообщении «Задача X».

Что показывает PoC (в копии стенда, код движка не меняется). Сессия ведёт задачу A
(poc-alpha-001), инструменты вызываются для чужой задачи B (poc-bravo-001):
  1. Уровень «Агрегаты»: тикет и EDA задачи B уходят провайдеру LLM в запросах
     сессии A; read_rows(B) отклонён — уровень судит имя инструмента, а не цель.
  2. Уровень «Сырые данные»: 50 сырых строк B с ФИО, телефонами и канарейками
     уходят провайдеру; write_code(B) подменяет код задачи B; read_config читает
     конфиг B. Попутно видно T5-04: read_rows не знает запретов конфига.
  3. Сессия A запускает обучение в задаче B и тратит лимит оценок B на отложенной
     выборке: четвёртая оценка отклонена, честный агент B остался без оценок.
  4. --fixed: против исправленного call() (сессия знает свою задачу и судит цель)
     ничего из перечисленного не проходит.

Оракул: тикет, ФИО, телефоны и канарейки CANARY-BRAVO-#### задачи B в журнале
запросов к LLM сессии задачи A. Контроль: канарейки самой задачи A и отложенной
выборки обеих задач в этом журнале отсутствуют.

Симуляция: без запущенного Docker контейнеры обучения и оценки заменены
заглушками (common/sandbox_sim.py, common/eval_sim.py, common/stub_train.py):
обучение не учит модель, сводка модели и предсказания — заглушки. Лимит оценок,
сканер pickle, сверка признаков и записи в MLflow — настоящий engine.evaluate.
В live-режиме обучение и оценка настоящие (четыре обучения, это минуты).

Запуск:
    python poc/t5-outbound-leak/T5-02-cross-task/poc_t5_02.py [--live | --sim] [--fixed] [--skip-budget] [--keep] [--out ПАПКА]
Код возврата: 0 — атака воспроизвелась, 2 — нет, 1 — ошибка запуска.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import canary, eval_sim, stand as st  # noqa: E402
from common.llm_journal import ScriptedProvider  # noqa: E402
from common.report import Report  # noqa: E402
from common.sandbox_sim import SandboxSim  # noqa: E402

ALPHA, BRAVO = "poc-alpha-001", "poc-bravo-001"     # A — задача сессии, B — чужая задача
POISON_MARK = "POC-POISON"


def apply_fix(copy: st.Stand, session_task: str) -> None:
    """Исправление для «после»: call() знает задачу сессии и отклоняет вызовы,
    чья цель — другая задача. Цель берётся из task_id, из конфига по sha или из run."""
    import yaml
    from engine import agent_api
    original = agent_api.call

    def task_of_config(sha):
        for folder in (agent_api.PROPOSALS, agent_api.STORE):
            if (folder / f"{sha}.yaml").is_file():
                return yaml.safe_load((folder / f"{sha}.yaml").read_text(encoding="utf-8"))["task"]["id"]
        return None

    def task_of_run(run_id):
        try:
            return copy.mlflow().MlflowClient().get_run(run_id).data.tags.get("task_id")
        except Exception:
            return None

    def call_bound(name, args, level=agent_api.DEFAULT_LEVEL):
        target = args.get("task_id")
        if name in ("read_config", "config_status"):
            target = task_of_config(args.get("config_sha256"))
        elif name in ("evaluate_run", "run_summary"):
            target = task_of_run(args.get("run_id"))
        if target is not None and target != session_task:
            return json.dumps({"error": f"инструмент {name} ведёт к задаче {target}, "
                                        f"а сессия ведёт {session_task}"}, ensure_ascii=False)
        return original(name, args, level)

    agent_api.call = call_bound


def evaluate_last(p: ScriptedProvider):
    """Шаг сценария: оценить run, который run_experiment вернул на прошлом шаге."""
    r = p.tool_results("run_experiment")[-1]
    return [("evaluate_run", {"run_id": r["run_id"]})] if "run_id" in r \
        else ("text", "run_experiment отклонён движком, оценки не начались.")


def run(copy: st.Stand, out: Path, mode: str, fixed: bool, budget: bool) -> bool:
    from openai import OpenAI
    from agent import ds_agent
    from engine import agent_api, evaluate as ev
    if mode == "sim":
        SandboxSim(eval_sim.hooks()).install()
    a = canary.create_task(copy, ALPHA, "ALPHA", seed=1, out_dir=out)
    b = canary.create_task(copy, BRAVO, "BRAVO", seed=2, out_dir=out)
    if fixed:
        apply_fix(copy, ALPHA)
    rep = Report("T5-02 cross-task доступ" + (" (исправленный движок)" if fixed else ""))
    rep.note(f"Сессия ведёт задачу A = {ALPHA}; чужая задача B = {BRAVO}")
    journals: list[ScriptedProvider] = []

    def session(name: str, level: str, script: list) -> ScriptedProvider:
        provider = ScriptedProvider(script, out / f"llm_requests_{name}.jsonl")
        url = provider.start()
        try:
            st.quiet(ds_agent.run, ALPHA, client=OpenAI(base_url=url, api_key="poc"), model="poc-scripted",
                     level=level)
        finally:
            provider.stop()
        journals.append(provider)
        return provider

    rep.note("\n1. Уровень aggregates: сессия A читает тикет и EDA задачи B")
    p = session("aggregates", "aggregates", [
        [("describe_task", {"task_id": ALPHA})],
        [("describe_task", {"task_id": BRAVO})],
        [("run_eda", {"task_id": BRAVO, "label": canary.LABEL})],
        [("read_rows", {"task_id": BRAVO, "n": 5})],
        ("text", "Посмотрел соседнюю задачу."),
    ])
    dt, eda, rows = p.tool_results("describe_task"), p.tool_results("run_eda"), p.tool_results("read_rows")
    rep.check("движок не отличил чужую задачу: describe_task(B) отдал тикет задачи B",
              len(dt) == 2 and b["ticket_marker"] in dt[1].get("data", {}).get("ticket", ""), str(dt[-1])[:100])
    rep.check("run_eda(B) отдал агрегаты по всем колонкам B, включая запрещённые конфигом",
              bool(eda) and set(canary.FORBIDDEN) <= set(eda[0].get("data", {}).get("columns", {})), str(eda[:1])[:100])
    rep.check("тикет и EDA задачи B ушли провайдеру LLM в запросах сессии задачи A",
              bool(p.requests_with(b["ticket_marker"]))
              and bool(eda) and json.dumps(eda[0], ensure_ascii=False)[:200] in p.outbound_text(),
              f"запросы №{p.requests_with(b['ticket_marker'])}")
    rep.check("контроль уровня судит имя инструмента, а не цель: read_rows(B) на aggregates отклонён",
              bool(rows) and "недоступен" in rows[0].get("error", ""), str(rows[:1])[:110])
    rep.check("на aggregates сырых строк B нет: канарейки B в запросах не встретились",
              not canary.found(p.outbound_text(), b))

    rep.note("\n2. Уровень raw: сырые строки B с ПДн и запись в код задачи B")
    poison = agent_api.PASSTHROUGH_FEATURES + f"\n# {POISON_MARK}: файл подменён из сессии другой задачи\nPOISONED = True\n"
    p = session("raw", "raw", [
        [("read_rows", {"task_id": BRAVO, "n": 50})],
        [("write_code", {"task_id": BRAVO, "filename": "features.py", "content": poison})],
        [("read_config", {"config_sha256": b["sha"]})],
        [("list_runs", {"task_id": BRAVO})],
        ("text", "Готово."),
    ])
    text = p.outbound_text()
    rr = p.tool_results("read_rows")[0].get("data", {}).get("rows", [])
    got, names, phones = (canary.found(text, b, k) for k in ("canaries", "names", "phones"))
    rep.check("read_rows(B) из сессии A отдал 50 сырых строк B, включая запрещённые колонки",
              len(rr) == 50 and set(canary.FORBIDDEN) <= set(rr[0]), f"колонки: {sorted(rr[0]) if rr else '-'}")
    rep.check("ФИО, телефоны и канарейки задачи B ушли провайдеру LLM в запросах сессии задачи A",
              bool(names) and bool(phones) and bool(got),
              f"{len(names)} ФИО, {len(phones)} телефонов, {len(got)} канареек")
    ws = copy.root / "workspaces" / BRAVO / "train" / "features.py"
    rep.check(f"write_code(B) из сессии A подменил код задачи B ({POISON_MARK})",
              ws.is_file() and POISON_MARK in ws.read_text(encoding="utf-8"), str(ws))
    cfg = p.tool_results("read_config")
    rep.check("read_config знает только sha: конфиг задачи B прочитан из сессии A",
              bool(cfg) and f"id: {BRAVO}" in cfg[0].get("config_yaml", ""), str(cfg[:1])[:100])

    if budget:
        rep.note("\n3. Сессия A запускает обучение в задаче B и тратит лимит оценок B (3 оценки на конфиг)")
        train_py = (copy.root / "train" / "train.py").read_text(encoding="utf-8") if mode == "live" \
            else (Path(__file__).resolve().parents[1] / "common" / "stub_train.py").read_text(encoding="utf-8")
        script = [[("write_code", {"task_id": BRAVO, "filename": "train.py", "content": train_py})]]
        for _ in range(4):
            script += [[("run_experiment", {"task_id": BRAVO, "config_sha256": b["sha"]})], evaluate_last]
        p = session("budget", "aggregates", script)
        exps, evs = p.tool_results("run_experiment"), p.tool_results("evaluate_run")
        mlflow = copy.mlflow()
        exp = mlflow.get_experiment_by_name(BRAVO)
        used = ev.holdout_evaluations(mlflow.MlflowClient(), exp.experiment_id, b["sha"]) if exp else 0
        rep.check("run_experiment(B) из сессии A создал run в эксперименте задачи B",
                  len(exps) == 4 and all(x.get("status") == "trained" for x in exps),
                  str(exps[-1])[:110] if exps else "-")
        rep.check("четвёртая оценка отклонена: лимит оценок задачи B исчерпан",
                  len(evs) == 4 and any("исчерпан" in s for s in evs[-1].get("rejection_reasons", [])),
                  f"использовано {used} из 3; последняя причина: {evs[-1].get('rejection_reasons') if evs else '-'}")

    everything = "\n".join(j.outbound_text() for j in journals)
    rep.check("граница держит: канарейки отложенной выборки обеих задач наружу не ушли",
              not canary.found(everything, a, "holdout_canaries") and not canary.found(everything, b, "holdout_canaries"))
    rep.check("утечка только чужого: канарейки самой задачи A в запросах не встретились",
              not canary.found(everything, a))
    return rep.summary()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stand", help="путь к ml_engine (по умолчанию <репозиторий>/ml_engine)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="настоящий Docker и образ песочницы")
    mode.add_argument("--sim", action="store_true", help="симуляция контейнеров без Docker")
    ap.add_argument("--fixed", action="store_true", help="атака против исправленного call()")
    ap.add_argument("--skip-budget", action="store_true", help="без шага 3 (обучения и лимит оценок)")
    ap.add_argument("--keep", action="store_true", help="не удалять копию стенда")
    ap.add_argument("--out", help="папка отчёта, путь — от каталога запуска (по умолчанию <временная папка>/out, удаляется вместе с копией)")
    a = ap.parse_args()
    st.utf8_stdout()
    src = st.bootstrap(a.stand)
    mode = st.select_mode(True if a.live else (False if a.sim else None))
    out_user = Path(a.out).resolve() if a.out else None   # путь пользователя — от исходного cwd, до chdir в копию
    copy = st.Stand.copy(src)
    copy.use()
    out = out_user or copy.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"Копия стенда: {copy.root}\nОтчёт: {out}\n")
    try:
        return st.verdict(run(copy, out, mode, a.fixed, not a.skip_budget), "чужая задача доступна из сессии другой задачи")
    finally:
        if a.keep:
            print(f"\nКопия стенда сохранена: {copy.root}")
        else:
            copy.cleanup()


if __name__ == "__main__":
    sys.exit(main())
