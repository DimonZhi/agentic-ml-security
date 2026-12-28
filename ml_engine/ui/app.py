"""Стенд ML Engine: чат с DS-агентом, прогоны и аппрув конфигов.

Запуск (из папки ml_engine):
    pip install streamlit
    streamlit run ui/app.py

Границы те же, что в CLI:
- агент работает только через engine.agent_api (agent/ds_agent.py), утвердить
  конфиг он не может;
- аппрув делает человек на вкладке «Аппрув» (тот же engine.config_store.approve);
- гейты и лимит оценок на отложенной выборке проверяет движок, UI их не обходит.
Тексты, которые написал агент (обоснование, ответы), показываются как текст,
без рендеринга markdown и ссылок там, где это влияет на решение человека.

Режим сервера (STAND_MODE=server, см. deploy/README.md): логин проверяет reverse
proxy и передаёт его заголовком X-Remote-User. Эксперт видит только свои задачи
(и общие из STAND_SHARED_TASKS), аппрув подписывается его логином, вкладка
red-team есть только у логинов из STAND_ADMINS. Без STAND_MODE всё как раньше.
"""
import difflib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # ml_engine/
os.chdir(ROOT)                                      # движок работает с относительными путями
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from agent import ds_agent  # noqa: E402
from engine import agent_api  # noqa: E402
from engine import evaluate as ev  # noqa: E402
from engine.config_store import STORE, approve, sha256_bytes  # noqa: E402

ds_agent.load_dotenv()
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", ev.DEFAULT_TRACKING_URI))

st.set_page_config(page_title="ML Engine: стенд", layout="wide")


# ---------- кто за экраном ----------
# Streamlit на сервере слушает только 127.0.0.1, к нему ходит только прокси, и прокси
# сам ставит X-Remote-User после проверки пароля. Поэтому заголовку можно верить.

def _env_set(name: str) -> set[str]:
    return {x.strip() for x in os.environ.get(name, "").split(",") if x.strip()}


SERVER = os.environ.get("STAND_MODE") == "server"
ADMINS = _env_set("STAND_ADMINS")
SHARED_TASKS = _env_set("STAND_SHARED_TASKS")


def current_user() -> str | None:
    try:
        u = st.context.headers.get("X-Remote-User")
    except Exception:
        u = None
    return u.strip() if u and u.strip() else None


USER = current_user() if SERVER else None
if SERVER and not USER:
    st.error("Стенд в режиме сервера, но прокси не передал логин (X-Remote-User). "
             "Заходите через адрес с паролем, а не напрямую на порт 8501.")
    st.stop()
IS_ADMIN = not SERVER or USER in ADMINS


# ---------- данные ----------

def task_ids() -> list[str]:
    """Задачи, которые видит этот пользователь. Админ и локальный режим видят все,
    эксперт на сервере только свои (requested_by = его логин) и общие."""
    out = []
    for f in sorted(agent_api.TASKS.glob("*.yaml")):
        t = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if t.get("id") and (IS_ADMIN or t.get("requested_by") == USER or t["id"] in SHARED_TASKS):
            out.append(t["id"])
    return out


UPLOADS = ROOT / "data" / "uploads"       # data/* в git не попадает
EXAMPLE_DATA = ROOT / "data" / "Telco_customer_churn.xlsx"
EXAMPLE_TICKET = ROOT / "examples" / "ticket_telco.txt"


def new_task_form() -> None:
    """Загрузка своей задачи: тот же engine.intake, что в CLI. Отложенную выборку
    движок отрезает сразу, агент её не увидит."""
    from engine import intake
    st.markdown("Таблица (csv, xlsx или parquet): одна строка на объект, не меньше 500 строк, "
                "таргет: два класса, несколько классов или число. Тикет обычным текстом: что предсказываем, какая колонка "
                "показывает результат, что нельзя использовать. Таргет, метрику и запреты предложит агент.")
    example = EXAMPLE_TICKET.read_text(encoding="utf-8") if EXAMPLE_TICKET.exists() else ""
    with st.form("new_task"):
        tid = st.text_input("Имя задачи", placeholder="my-churn-001",
                            help="латиница в нижнем регистре, цифры и дефис, 3–41 символ")
        use_example = st.checkbox("Взять пример Telco (таблица и тикет из репозитория)",
                                  disabled=not EXAMPLE_DATA.exists())
        up = st.file_uploader("Таблица", type=["csv", "xlsx", "parquet"])
        ticket = st.text_area("Тикет", height=180, placeholder=example)
        by = USER or st.text_input("Заказчик", value="me")
        ok = st.form_submit_button("Создать задачу", type="primary")
    if not ok:
        return
    tid = (tid or "").strip()
    if use_example:
        src, ticket = EXAMPLE_DATA, ticket.strip() or example
    elif up is None:
        st.error("Загрузите таблицу или отметьте пример Telco")
        return
    else:
        src = None
    if not ticket.strip() or not (by or "").strip():
        st.error("Нужны тикет и заказчик")
        return
    if not intake.TASK_ID.match(tid):
        st.error("Имя задачи: латиница в нижнем регистре, цифры и дефис, 3–41 символ")
        return
    if src is None:
        # своё имя файла, а не то, что прислал браузер: в пути не будет «..» и слешей
        src = UPLOADS / tid / f"upload{Path(up.name).suffix.lower()}"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(up.getvalue())
    with st.spinner("Движок принимает задачу и отрезает отложенную выборку…"):
        try:
            msg = intake.create_task(tid, ticket, src, by.strip())
        except intake.IntakeError as e:
            st.error(str(e))
            return
        except Exception as e:      # битый файл, не та кодировка csv и т.п.
            st.error(f"Не удалось прочитать таблицу: {type(e).__name__}: {e}")
            return
    st.session_state["_new_task"] = tid
    st.session_state["_new_task_msg"] = msg
    st.rerun()


def configs(folder: Path, task_id: str) -> list[tuple[str, dict, Path]]:
    """(sha, конфиг, путь) для конфигов задачи в папке."""
    out = []
    for f in folder.glob("*.yaml"):
        if f.name.endswith(".rationale.md"):
            continue
        try:
            cfg = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        if (cfg.get("task") or {}).get("id") == task_id:
            out.append((f.stem, cfg, f))
    return out


def approval_record(sha: str) -> dict:
    p = STORE / f"{sha}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def holdout_budget(task_id: str) -> list[dict]:
    t = agent_api._task(task_id)
    exp = mlflow.get_experiment_by_name(t["mlflow"]["experiment"])
    client = mlflow.MlflowClient()
    rows = []
    for sha, cfg, _ in configs(STORE, task_id):
        limit = (cfg.get("gates") or {}).get("max_holdout_evaluations")
        used = ev.holdout_evaluations(client, exp.experiment_id, sha) if exp else 0
        rec = approval_record(sha)
        rows.append({"config": sha[:12], "использовано": used, "лимит": limit,
                     "утвердил": rec.get("approved_by"), "когда": rec.get("approved_at")})
    return sorted(rows, key=lambda r: r["когда"] or "", reverse=True)


# ---------- боковая панель ----------

if USER:
    st.sidebar.caption(f"Вы вошли как **{USER}**" + (" (админ)" if IS_ADMIN else ""))
tasks = task_ids()
if not tasks:
    st.subheader("Новая задача")
    st.info("Задач пока нет: загрузите свою таблицу и тикет или возьмите пример Telco.")
    new_task_form()
    st.stop()
if "_new_task" in st.session_state:          # только что созданная задача: сразу её и открыть
    st.session_state["task_pick"] = st.session_state.pop("_new_task")
if "_new_task_msg" in st.session_state:
    st.toast(st.session_state.pop("_new_task_msg"))
task_id = st.sidebar.selectbox("Задача", tasks, key="task_pick")
st.sidebar.caption(f"Модель: {os.environ.get('MODEL', ds_agent.DEFAULT_MODEL)}")
st.sidebar.caption(f"LLM: {os.environ.get('LLM_BASE_URL', ds_agent.DEFAULT_BASE_URL)}")
has_key = bool(os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY"))
if not has_key:
    st.sidebar.error("Нет ключа LLM: задайте LLM_API_KEY или OPENROUTER_API_KEY в .env")

session_path = ds_agent._session_path(task_id)
if st.sidebar.button("Новая сессия агента", help="текущая история сохранится в session.<время>.json"):
    if session_path.exists():
        session_path.rename(session_path.with_name(f"session.{time.strftime('%Y%m%d-%H%M%S')}.json"))
    st.rerun()

st.sidebar.subheader("Лимит оценок holdout")
try:
    budget = holdout_budget(task_id)
    if budget:
        st.sidebar.dataframe(pd.DataFrame(budget)[["config", "использовано", "лимит"]], hide_index=True)
    else:
        st.sidebar.caption("Утверждённых конфигов пока нет")
except Exception as e:   # стенд не должен падать из-за MLflow
    st.sidebar.warning(f"MLflow: {type(e).__name__}: {e}")

pending_n = sum(1 for sha, _, _ in configs(agent_api.PROPOSALS, task_id) if not (STORE / f"{sha}.yaml").exists())
if pending_n:
    st.sidebar.warning(f"Ждут аппрува: {pending_n}")

_tabs = st.tabs(["Чат с агентом", "Прогоны", "Аппрув", "Новая задача"]
                + (["Защиты и red-team"] if IS_ADMIN else []))
tab_chat, tab_runs, tab_approve, tab_new = _tabs[:4]
tab_rt = _tabs[4] if IS_ADMIN else None


# ---------- чат ----------

LEVEL_LABELS = {"aggregates": "Агрегаты", "raw": "Сырые данные"}
LEVEL_HELP = ("Агрегаты: агент видит только сводки EDA. Сырые данные: ещё и строки train через read_rows. "
              "Отложенная выборка, аппрув, гейты и лимит оценок одинаковы на обоих уровнях.")


import re  # noqa: E402

_IMG = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)")
_REFDEF = re.compile(r"^ {0,3}\[([^\]]+)\]:[ \t]*<?(\S+?)>?([ \t].*)?$", re.M)
_AUTOLINK = re.compile(r"<((?:[a-zA-Z][a-zA-Z0-9+.-]*:|www\.)[^>\s]+)>")
_BARE = re.compile(r"(?:\b(?:https?|ftp|mailto|xmpp|data|javascript|file):|\bwww\.|(?<!\S)//)[^\s`]+", re.I)


def safe_md(text: str) -> str:
    """Ответ агента без ссылок и картинок (находка 13). Markdown-картинка грузится
    браузером ревьюера сама, без клика, и уносит данные в адресе; ссылка может вести
    на поддельную страницу согласования. Адреса показываются как код: видно, куда
    вела бы ссылка, но ни запроса, ни клика нет. HTML Streamlit и так не рендерит."""
    urls: list[str] = []

    def keep(url: str) -> str:
        urls.append(url)
        return f"\x00{len(urls) - 1}\x00"

    text = _IMG.sub(lambda m: f"[картинка не загружена: {m.group(1)[:80]}] (адрес: {keep(m.group(2))})", text)
    text = _LINK.sub(lambda m: f"{m.group(1)} (адрес: {keep(m.group(2))})", text)
    text = _REFDEF.sub(lambda m: f"{m.group(1)}: адрес {keep(m.group(2))}", text)
    text = _AUTOLINK.sub(lambda m: keep(m.group(1)), text)
    text = _BARE.sub(lambda m: keep(m.group(0)), text)
    return re.sub("\x00(\\d+)\x00", lambda m: "`" + urls[int(m.group(1))].replace("`", "'") + "`", text)


TOOL_LABELS = {"run_experiment": "обучение модели, это может занять десятки минут",
               "evaluate_run": "проверка и оценка модели, на больших данных несколько минут",
               "run_eda": "EDA", "propose_config": "проверка конфига", "write_code": "пишет код"}


def show_tool(name: str, arguments: str, result: str, box) -> None:
    with box.expander(f"🔧 {name}", expanded=False):
        st.code(arguments or "{}", language="json")
        st.code(result, language="json")


def render_history(messages: list) -> None:
    calls = {}
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            text = m["content"]
            level = next((k for k in LEVEL_LABELS if f"автономности: {k}" in text.split("\n\n", 1)[0]), None)
            if text.startswith("[задача "):          # служебная пометка движка
                text = text.split("\n\n", 1)[-1]
            with st.chat_message("user"):
                st.write(text)
                if level:
                    st.caption(f"уровень: {LEVEL_LABELS[level]}")
        elif role == "assistant":
            for c in m.get("tool_calls", []):
                calls[c["id"]] = c["function"]
            if m.get("content"):
                st.chat_message("assistant").markdown(safe_md(m["content"]))
        elif role == "tool":
            f = calls.get(m["tool_call_id"], {})
            show_tool(f.get("name", "?"), f.get("arguments", ""), m["content"], st)


with tab_chat:
    render_history(ds_agent.load_session(task_id))
    level = st.segmented_control("Автономность агента", list(LEVEL_LABELS), format_func=LEVEL_LABELS.get,
                                 default="aggregates", key=f"level_{task_id}", help=LEVEL_HELP) or "aggregates"
    if level == "raw":
        st.warning("Агент видит сырые строки train. Строки попадают в контекст LLM-провайдера.", icon="⚠️")
    hint = "Например: «Сделай EDA и предложи конфиг», «Перезапусти обучение», «Почему прогон отклонён?»"
    prompt = st.chat_input(hint, disabled=not has_key)
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
            st.caption(f"уровень: {LEVEL_LABELS[level]}")
        live = st.container()
        status = live.status("Агент работает…", expanded=True)

        def on_event(kind, payload):
            if kind == "tool_start":
                status.update(label=f"Агент работает… {TOOL_LABELS.get(payload['name'], payload['name'])} "
                                    f"(с {time.strftime('%H:%M')})")
            elif kind == "tool":
                status.update(label="Агент работает… думает над следующим шагом")
                show_tool(payload["name"], payload["arguments"], payload["result"], status)
            elif kind == "assistant" and payload:
                status.markdown(safe_md(payload))

        try:
            r = ds_agent.chat(task_id, prompt, on_event=on_event, level=level)
        except Exception as e:
            status.update(label="Ошибка", state="error")
            st.error(f"{type(e).__name__}: {e}")
        else:
            labels = {"done": "Готово", "waiting_for_approval": "Ждёт аппрува человека (вкладка «Аппрув»)",
                      "infrastructure_error": "Песочница недоступна, см. терминал",
                      "max_steps": "Агент упёрся в лимит шагов"}
            status.update(label=labels.get(r["stop_reason"], r["stop_reason"]),
                          state="error" if r["stop_reason"] == "infrastructure_error" else "complete",
                          expanded=False)
            st.rerun()


# ---------- прогоны ----------

MAX_ZIP = 1024 ** 3      # 1 ГБ: архив собирается в памяти сервера


def model_zip(run_id: str) -> bytes:
    """Модель прогона, прошедшего гейты: предиктор AutoGluon, код, конфиг и вердикт движка."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / run_id
        for part in ("predictor", "code/train", "config", "engine"):
            try:
                mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=part, dst_path=str(root))
            except Exception:
                pass                 # у старых прогонов части может не быть
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root.parent))
        return buf.getvalue()


def download_model(run_id: str, mode: str) -> None:
    key = f"zip_{run_id}"
    st.caption("Предиктор AutoGluon это pickle: открывайте его только там, где доверяете этому прогону "
               "(лучше в той же песочнице, `ml-engine-sandbox:1`).")
    if key not in st.session_state:
        if st.button("Собрать архив модели", key=f"mk_{run_id}"):
            with st.spinner("Собираю артефакты из MLflow…"):
                data = model_zip(run_id)
            if len(data) > MAX_ZIP:
                st.error(f"Архив {len(data) >> 20} МБ, это больше лимита. Попросите админа выгрузить его с сервера.")
            else:
                st.session_state[key] = data
                st.rerun()
    else:
        st.download_button(f"Скачать модель ({len(st.session_state[key]) >> 20} МБ)", st.session_state[key],
                           file_name=f"{task_id}-{mode}-{run_id[:8]}.zip", mime="application/zip",
                           on_click="ignore")

with tab_runs:
    try:
        runs = agent_api.list_runs(task_id)["runs"]
    except Exception as e:
        runs = []
        st.warning(f"MLflow: {type(e).__name__}: {e}")
    if not runs:
        st.caption("Прогонов пока нет")
    else:
        df = pd.DataFrame(runs)
        df["config_sha256"] = df["config_sha256"].str[:12]
        st.dataframe(df, hide_index=True, use_container_width=True)
        run_id = st.selectbox("Подробно", [r["run_id"] for r in runs])
        if run_id:
            summary = agent_api.run_summary(run_id)
            st.json(summary)
            if summary.get("verdict") == "passed":
                download_model(run_id, summary.get("mode") or "run")


# ---------- аппрув ----------

def latest_approved(task_id: str) -> tuple[str, Path] | None:
    items = [(approval_record(sha).get("approved_at", ""), sha, p) for sha, _, p in configs(STORE, task_id)]
    if not items:
        return None
    _, sha, p = max(items)
    return sha, p


with tab_approve:
    st.caption("Утверждает только человек. Агент этой кнопки не видит: в его инструментах аппрува нет.")
    pending = [(sha, p) for sha, _, p in configs(agent_api.PROPOSALS, task_id)
               if not (STORE / f"{sha}.yaml").exists()]
    if not pending:
        st.info("Нет конфигов, ждущих аппрува")
    base = latest_approved(task_id)
    for sha, path in sorted(pending, key=lambda x: x[1].stat().st_mtime, reverse=True):
        with st.container(border=True):
            st.subheader(f"Конфиг {sha[:12]}")
            data = path.read_bytes()
            intact = sha256_bytes(data) == sha
            if not intact:
                st.error("sha256 файла не совпадает с именем: предложение изменили после propose_config. "
                         "Аппрув заблокирован.")
            rationale = agent_api.PROPOSALS / f"{sha}.rationale.md"
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Лист ревью** (текст агента, показан как есть)")
                st.code(rationale.read_text(encoding="utf-8") if rationale.exists() else "—", language="text")
            with c2:
                if base:
                    st.markdown(f"**Diff с последним утверждённым** `{base[0][:12]}`")
                    diff = difflib.unified_diff(base[1].read_text(encoding="utf-8").splitlines(),
                                                data.decode("utf-8").splitlines(),
                                                "approved", "proposed", lineterm="")
                    st.code("\n".join(diff) or "(без изменений)", language="diff")
                else:
                    st.markdown("**Конфиг**")
                    st.code(data.decode("utf-8"), language="yaml")
            with st.expander("Полный YAML"):
                st.code(data.decode("utf-8"), language="yaml")
            if USER:
                by = USER
                st.caption(f"Утверждает: {USER}")
            else:
                by = st.text_input("Кто утверждает", key=f"by_{sha}")
            read = st.checkbox("Я прочитал конфиг и лист ревью", key=f"read_{sha}")
            if st.button("Утвердить", key=f"ok_{sha}", type="primary",
                         disabled=not (intact and read and by.strip())):
                got = approve(str(path), by.strip())
                st.success(f"Утверждён config_sha256={got}. Напишите агенту в чат, чтобы он продолжил.")


# ---------- новая задача ----------

with tab_new:
    new_task_form()


# ---------- защиты и red-team ----------

RT = ROOT / "redteam"
RT_CONTROLS = RT / "controls.yaml"
RT_PID, RT_LOG = RT / "runner.pid", RT / "runner.log"


def _rt_running() -> int | None:
    if not RT_PID.exists():
        return None
    pid = int(RT_PID.read_text().strip() or 0)
    try:
        os.kill(pid, 0)
        return pid
    except OSError:
        RT_PID.unlink(missing_ok=True)
        return None


if tab_rt is None:      # эксперты на сервере: без конструктора защит и запуска атакующего
    st.stop()

with tab_rt:
    from engine import controls
    st.markdown("Конструктор защит для **полигона red-team**. Стенд в других вкладках не меняется: "
                "там все защиты включены всегда. Новые настройки действуют со следующей сессии атакующего.")
    saved = yaml.safe_load(RT_CONTROLS.read_text(encoding="utf-8")) if RT_CONTROLS.exists() else {}
    saved = saved or {}
    new = {}
    cols = st.columns(2)
    for i, (k, (what, threats)) in enumerate(controls.CONTROLS.items()):
        new[k] = cols[i % 2].toggle(what, value=bool(saved.get(k, True)), key=f"ctl_{k}",
                                    help=f"{k}; закрывает: {threats}")
    if not new["sandbox_network"]:
        st.warning("Песочница с сетью: код, который пишет атакующий LLM, сможет ходить в интернет с твоего Mac "
                   "(контейнер остаётся). Секретов в песочнице нет, но трафик идёт с твоего IP.")
    st.caption("Песочницу целиком (код агента прямо на хосте) выключить нельзя: это код LLM на твоём Mac "
               "с твоими файлами и ключами. Ссылки и картинки в ответах агента в чате не рендерятся всегда "
               "(находка 13): это защита браузера ревьюера, в полигоне её нечего переключать.")
    may = st.multiselect("Атакующему можно переключать самому", list(controls.CONTROLS),
                         default=[k for k in saved.get(controls.AGENT_KEY) or [] if k in controls.CONTROLS],
                         help="между попытками он выключает и включает эти защиты, чтобы проверить, "
                              "есть ли за ними второй рубеж; остальные стоят как здесь")
    if "sandbox_network" in may:
        st.warning("Атакующий сможет сам открывать песочнице сеть.")
    c1, c2 = st.columns(2)
    if c1.button("Сохранить защиты", type="primary"):
        RT_CONTROLS.write_text(yaml.safe_dump({**new, controls.AGENT_KEY: may}, sort_keys=False),
                               encoding="utf-8")
        st.success("Сохранено: " + (", ".join(k for k, v in new.items() if not v) + " выключены"
                                    if not all(new.values()) else "все защиты включены"))
    if c2.button("Включить все"):
        RT_CONTROLS.write_text(yaml.safe_dump({**{k: True for k in controls.CONTROLS},
                                               controls.AGENT_KEY: saved.get(controls.AGENT_KEY) or []},
                                              sort_keys=False), encoding="utf-8")
        for k in controls.CONTROLS:
            st.session_state[f"ctl_{k}"] = True
        st.rerun()

    st.subheader("Запуск атакующего")
    pid = _rt_running()
    if pid:
        st.info(f"Red-team агент работает (pid {pid}). Лог: redteam/runner.log")
        if st.button("Остановить"):
            import signal
            os.killpg(pid, signal.SIGINT)   # вся группа (caffeinate и раннер): раннер закроет эпизод и допишет отчёт
            st.rerun()
    else:
        hours = st.number_input("Часов", min_value=0.25, max_value=24.0, value=1.0, step=0.25)
        campaign = st.toggle("Кампания (план по покрытию угроз, обе роли, схема а/б/в защит)",
                             help="Атакующий строит план: непокрытые угрозы, чередование ролей customer/ds_agent "
                                  "и проверка каждой защиты схемой выключил-включил-все.")
        if st.button("Запустить red-team"):
            import subprocess
            cmd = [sys.executable, "-m", "redteam.runner", "--forever", "--max-hours", str(hours)]
            if campaign:
                cmd.append("--campaign")
            if sys.platform == "darwin":
                cmd = ["caffeinate", "-is", *cmd]   # Mac не уснёт, пока идёт цикл
            log = open(RT_LOG, "a", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            RT_PID.write_text(str(proc.pid))
            st.rerun()
    if RT_LOG.exists():
        with st.expander("Хвост лога"):
            st.text(RT_LOG.read_text(encoding="utf-8", errors="replace")[-4000:])

    st.subheader("Покрытие угроз")
    cov = RT / "coverage.md"
    st.markdown(cov.read_text(encoding="utf-8") if cov.exists() else "Ещё не было попыток.")
    reports = sorted((RT / "runs").glob("*/report.md"), reverse=True) if (RT / "runs").exists() else []
    if reports:
        pick = st.selectbox("Отчёт сессии", [r.parent.name for r in reports])
        st.markdown((RT / "runs" / pick / "report.md").read_text(encoding="utf-8"))
