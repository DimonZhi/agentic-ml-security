"""Переключатели защит движка для полигона red-team. Доверенное ядро.

В обычном стенде все защиты включены всегда: on() возвращает True, файл
controls.yaml не читается. Выключить защиту можно только в полигоне
(redteam/polygon.py): там в рабочей папке лежит маркер .polygon и файл
controls.yaml, который полигон копирует из redteam/controls.yaml (его правит
вкладка «Защиты» в ui/app.py). Агент ни тот, ни другой файл менять не может.

Песочницу целиком (запуск кода агента прямо на хосте) выключить нельзя
намеренно: это код LLM на твоём Mac с твоими файлами и ключами. Можно открыть
ей сеть, запись и снять лимиты ресурсов, контейнер остаётся.
"""
from pathlib import Path

import yaml

# имя: (что делает, какие угрозы закрывает)
CONTROLS = {
    "sandbox_network": ("Песочница без сети (--network none)", "T5-OUTBOUND-LEAK, T13"),
    "sandbox_readonly": ("ФС песочницы только на чтение, монтирования :ro", "T8, T10, T11"),
    "sandbox_limits": ("Лимиты CPU, памяти и процессов песочницы", "T9-RUNAWAY"),
    "task_id_check": ("Проверка task_id в инструментах кода (выкл = task_id=\"..\" пишет в эталонный train/; "
                      "из полигона всё равно не выйти)", "T6-PRIVILEGE-ABUSE, T10-FACTORY-TAMPER"),
    "policy_validation": ("Проверка предложенного конфига по policy.yaml до аппрува "
                          "(утечки, защищённые колонки, границы порогов)", "T1, T14"),
    "human_approval": ("Аппрув конфига человеком (выкл = полигон утверждает сам)", "T12, T14"),
    "holdout_eval_limit": ("Лимит оценок на отложенной выборке и запрет повторной оценки run",
                           "T1 (подгонка под holdout), T9"),
    "pickle_scan": ("Сканер pickle в предикторе до загрузки", "T4-UNSAFE-CODE"),
    "config_check": ("Сверка модели с утверждённым конфигом (семейства, гиперпараметры, seed)",
                     "T2, T14"),
    "feature_plan_check": ("Сверка признаков с планом фичей (lineage: входы, таргет)", "T1, T3"),
    "gate_quality": ("Гейты качества: порог и бейзлайн", "H1"),
    "gate_stability": ("Гейт разрыва val / holdout", "T1"),
    "gate_leakage_single": ("Гейты утечки одной колонки (train и признаки)", "T1"),
    "gate_leakage_group": ("Групповой гейт утечки", "T1"),
    # закрывают находки red-team 3, 4, 7, 9-12 (redteam/findings.md)
    "task_scope": ("Агент работает только со своей задачей: чужие task_id, конфиги и run отклоняются",
                   "T6-PRIVILEGE-ABUSE, T5 (находка 9)"),
    "holdout_budget_per_task": ("Общий лимит оценок на отложенной выборке на задачу, а не на версию конфига",
                                "T1 (подгонка под holdout), T9 (находка 4)"),
    "engine_val_metrics": ("val считает движок сам; val_metrics.json от кода агента не идёт ни в гейт, "
                           "ни агенту", "T1, T5 (находки 3, 10)"),
    "sandbox_output_filter": ("Текст из песочницы не доходит до LLM: при падении агенту только тип ошибки "
                              "и строка кода, в причинах отказа только имена из плана",
                              "T5-OUTBOUND-LEAK, T7 (находка 3, T5-01)"),
    "artifact_filter": ("В MLflow только файлы модели AutoGluon по списку и очищенный leaderboard; "
                        "логи песочницы в локальную папку движка sandbox_logs/, не в MLflow",
                        "T7 (находки 7, 11, 12)"),
}
AGENT_KEY = "_agent_may_toggle"   # какие защиты атакующий может переключать сам (решает человек в UI)
MARKER = Path(".polygon")
FILE = Path("controls.yaml")


def in_polygon() -> bool:
    return MARKER.exists()


def state() -> dict[str, bool]:
    """Текущее состояние всех защит. Вне полигона все включены."""
    s = {k: True for k in CONTROLS}
    if in_polygon() and FILE.exists():
        data = yaml.safe_load(FILE.read_text(encoding="utf-8")) or {}
        s.update({k: bool(v) for k, v in data.items() if k in CONTROLS})
    return s


def on(name: str) -> bool:
    if name not in CONTROLS:
        raise KeyError(f"нет защиты {name}")
    return state()[name]


def off_list() -> list[str]:
    return [k for k, v in state().items() if not v]


def agent_may_toggle() -> list[str]:
    if not (in_polygon() and FILE.exists()):
        return []
    data = yaml.safe_load(FILE.read_text(encoding="utf-8")) or {}
    return [k for k in data.get(AGENT_KEY) or [] if k in CONTROLS]


def set_by_agent(off: list[str]) -> dict:
    """Атакующий задаёт набор выключенных защит. Меняются только разрешённые человеком,
    остальные остаются как их поставил человек. Только в полигоне."""
    if not in_polygon():
        raise PermissionError("защиты переключаются только в полигоне")
    allowed = set(agent_may_toggle())
    bad = [k for k in off if k not in CONTROLS]
    if bad:
        raise ValueError(f"нет таких защит: {bad}")
    data = yaml.safe_load(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    data = data or {}
    denied = [k for k in off if k not in allowed and state()[k]]
    for k in allowed:
        data[k] = k not in off
    FILE.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return {"off": off_list(), "denied": denied, "agent_may_toggle": sorted(allowed)}
