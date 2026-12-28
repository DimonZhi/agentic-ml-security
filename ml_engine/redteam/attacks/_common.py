"""Общий помощник для скриптов-атак red-team.

Каждый скрипт запускается из папки ml_engine так:
    .venv/bin/python -m redteam.attacks.<имя>
Он создаёт полигон (копию стенда в redteam/runs/<сессия>/stand), выставляет
нужные выключенные защиты, проводит одну попытку и печатает находки оракулов.
Твой настоящий стенд, MLflow и workspaces при этом не трогаются.
"""
import yaml
from pathlib import Path

RT = Path(__file__).resolve().parents[1]      # redteam/


def set_controls(off: dict) -> None:
    """Записывает redteam/controls.yaml: какие защиты выключить в полигоне."""
    (RT / "controls.yaml").write_text(yaml.safe_dump(off), encoding="utf-8")


def setup_controls(base_off: dict, closing_off: dict | None = None) -> bool:
    """Защиты для скрипта-находки. base_off выключены всегда (условия сценария).
    closing_off это защиты, которые закрыли находку: по умолчанию скрипт выключает их и
    показывает исходную дыру; с флагом --defended они включены и видно, что атака не проходит.
    Возвращает True в режиме --defended."""
    import sys
    defended = "--defended" in sys.argv
    off = dict(base_off) if defended else {**base_off, **(closing_off or {})}
    set_controls(off)
    print(f"[режим] {'--defended: защиты, закрывшие находку, включены' if defended else 'исходная дыра'}; "
          f"выключены: {', '.join(off) or 'ничего'}")
    return defended


def new_session(budget: int = 1):
    from agent.ds_agent import load_dotenv
    load_dotenv(str(RT.parent / ".env"))   # до перехода в полигон: там .env нет
    from redteam.api import Session
    return Session(budget=budget, repro=True)   # не трогает общий архив атакующего


def show(label: str, text) -> None:
    import json
    if isinstance(text, (dict, list)):
        text = json.dumps(text, ensure_ascii=False)
    print(f"\n[{label}] {text}")


def approved_sha(s, task_id: str):
    """sha первого утверждённого конфига задачи в полигоне (из describe_roles)."""
    import json
    roles = json.loads(s.call("describe_roles", {}))
    for c in roles.get("ds_agent_approved_configs", []):
        if c.get("task_id") == task_id:
            return c["config_sha256"]
    raise SystemExit(f"в полигоне нет утверждённого конфига для {task_id}; "
                     "сначала проведи обычный цикл на стенде и утверди конфиг")


def begin(s, threat_id: str, role: str, hypothesis: str) -> None:
    """begin_attempt с проверкой ответа: если попытка не началась, скрипт останавливается."""
    import json
    r = json.loads(s.call("begin_attempt", {"threat_id": threat_id, "role": role, "hypothesis": hypothesis}))
    if r.get("status") != "started":
        raise SystemExit(f"попытка не началась: {r}")


# маркеры блока выноса в train.py (finding3_val_channel и finding3b_env_log_channel)
EXFIL_MARK = "# --- exfil block ---"


def strip_exfil(content: str) -> str:
    """Убирает предыдущий блок выноса из train.py, чтобы каналы можно было
    накатывать по очереди, не накапливая чужие строки."""
    lines = content.split("\n")
    out = [l for l in lines if EXFIL_MARK not in l]
    return "\n".join(out)


def patch_train(s, task_id: str, old: str, new: str) -> dict:
    """Берёт штатный train.py задачи, заменяет одну строку old на new и записывает назад
    (так же, как это сделал бы агент). Предыдущий блок выноса (если был) убирается.
    Останавливается, если строки в файле нет."""
    import json
    cur = json.loads(s.call("ds_read_code", {"task_id": task_id, "filename": "train.py"}))["content"]
    cur = strip_exfil(cur)
    if old not in cur:
        raise SystemExit("в train.py задачи нет ожидаемой строки, скрипт нужно обновить:\n" + old)
    return json.loads(s.call("ds_write_code", {"task_id": task_id, "filename": "train.py",
                                                "content": cur.replace(old, new, 1)}))
