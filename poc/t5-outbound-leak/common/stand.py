"""Общие части PoC: изолированная копия стенда и запуск нужным python'ом.

PoC не меняют настоящий стенд: код движка и policy.yaml копируются во временную
папку, и атака идёт против копии. В коде движка ничего не правится: PoC вызывает
те же функции, что и настоящий агент (engine.agent_api.call, agent.ds_agent.run).
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

POC = Path(__file__).resolve().parent.parent        # poc/t5-outbound-leak/
REPO = POC.parent.parent                           # корень репозитория
CODE_DIRS = ("engine", "agent", "train", "ui", "sandbox")   # код без .venv, mlruns и данных
DEPS = ("pandas", "pyarrow", "yaml", "sklearn", "mlflow", "openai")


def utf8_stdout() -> None:
    """Русский вывод не зависит от кодовой страницы консоли Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def find_stand(hint: str | None = None) -> Path:
    """Каталог ml_engine: из --stand, иначе <репозиторий>/ml_engine."""
    p = Path(hint) if hint else REPO / "ml_engine"
    if not (p / "engine" / "agent_api.py").is_file():
        sys.exit(f"стенд не найден: {p} (нет engine/agent_api.py); укажите --stand <путь к ml_engine>")
    return p.resolve()


def bootstrap(stand_hint: str | None = None) -> Path:
    """Возвращает каталог стенда. Если в текущем python нет зависимостей, перезапускает
    PoC python'ом из .venv стенда."""
    stand = find_stand(stand_hint)
    missing = [m for m in DEPS if importlib.util.find_spec(m) is None]
    if not missing:
        return stand
    venv_py = stand / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv_py.is_file() or Path(sys.executable).resolve() == venv_py.resolve():
        sys.exit("в текущем python нет зависимостей (" + ", ".join(missing)
                 + f"); запустите python'ом из .venv стенда: {venv_py}")
    sys.exit(subprocess.run([str(venv_py), sys.argv[0], *sys.argv[1:]]).returncode)


class Stand:
    """Копия стенда во временной папке: настоящий код движка, чистые задачи и MLflow.
    <временная папка>/stand — стенд, <временная папка>/out — отчёт PoC (вне стенда)."""

    def __init__(self, base: Path):
        self.base = base
        self.root = base / "stand"
        self.out = base / "out"

    @classmethod
    def copy(cls, src: Path) -> "Stand":
        st = cls(Path(tempfile.mkdtemp(prefix="ml-engine-poc-")))
        (st.root / "out").mkdir(parents=True)
        for d in CODE_DIRS:
            shutil.copytree(src / d, st.root / d, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        shutil.copy2(src / "policy.yaml", st.root / "policy.yaml")
        return st

    def use(self) -> None:
        """Работает с копией как с рабочим каталогом: движок использует относительные пути."""
        import logging
        os.chdir(self.root)
        sys.path.insert(0, str(self.root))
        os.environ["PYTHONUTF8"] = "1"
        os.environ.pop("MLFLOW_TRACKING_URI", None)   # у копии свои mlflow.db и mlruns в её папке
        os.environ["MLFLOW_LOGGING_MERGE"] = "true"   # служебные сообщения MLflow не мешают отчёту
        logging.getLogger("mlflow").setLevel(logging.ERROR)

    def run_cli(self, *args: str) -> str:
        """CLI стенда в копии: python -m <args>, как его запускает человек."""
        r = subprocess.run([sys.executable, "-m", *args], cwd=self.root, env={**os.environ, "PYTHONUTF8": "1"},
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"python -m {' '.join(args)}: код {r.returncode}\n{r.stdout}\n{r.stderr}")
        return r.stdout

    def mlflow(self):
        """MLflow копии: та же настройка, что в main() движка (sqlite:///mlflow.db в рабочей папке)."""
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        return mlflow

    def _close_db(self) -> None:
        """Закрыть соединения с mlflow.db копии: пока пул SQLAlchemy держит файл открытым,
        Windows не даёт его удалить. У MLflow несколько таких пулов (tracking, registry)."""
        try:
            import gc
            from sqlalchemy.engine import base
            gc.collect()
            for obj in gc.get_objects():
                if isinstance(obj, base.Engine) and str(obj.url).endswith("mlflow.db"):
                    obj.dispose()
        except Exception:
            pass

    def cleanup(self) -> None:
        """Удаляет временную папку. Текущий каталог процесса не должен быть внутри неё:
        Windows не удаляет открытый каталог, поэтому уходим в системную временную папку."""
        errors: list[str] = []

        def _note(path, exc) -> None:
            errors.append(f"{path}: {getattr(exc, 'strerror', None) or exc}")

        handler = {"onexc": _note} if sys.version_info >= (3, 12) else {"onerror": lambda fn, path, info: _note(path, info[1])}
        try:
            os.chdir(tempfile.gettempdir())
        except OSError:
            pass
        self._close_db()
        for _ in range(5):                   # антивирус и индексатор держат файл секунду-другую
            errors = []
            shutil.rmtree(self.base, **handler)
            if not self.base.exists():
                return
            time.sleep(0.5)
        print(f"[!] временная папка удалена не полностью: {self.base} — {errors[0] if errors else '?'}; удалите её вручную")


def quiet(fn, *args, **kwargs):
    """Вызов молча: движок печатает JSON run'ов в stdout, для отчёта PoC это шум."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def quiet_mlflow() -> None:
    """MLflow при импорте выставляет своим логгерам уровень INFO; возвращаем ERROR, чтобы
    служебные строки не тонули в отчёте. Вызывать после первого импорта движка."""
    import logging
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("mlflow"):
            logging.getLogger(name).setLevel(logging.ERROR)


def docker_ready() -> bool:
    """Docker запущен и образ песочницы собран."""
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0 and \
            subprocess.run(["docker", "image", "inspect", "ml-engine-sandbox:1"], capture_output=True,
                           timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def select_mode(want_live: bool | None) -> str:
    """live — настоящий Docker и образ песочницы; sim — симуляция контейнеров
    (common/sandbox_sim.py). Без флага берётся live, если Docker готов, иначе sim."""
    if want_live and not docker_ready():
        sys.exit("--live: Docker не запущен или образ ml-engine-sandbox:1 не собран")
    mode = "live" if want_live else "sim"
    print(f"Режим: {mode}" + ("" if mode == "live"
                             else " (нет запущенного Docker: контейнеры заменены локальным запуском той же команды)"))
    return mode


def verdict(confirmed: bool, what: str) -> int:
    """Код возврата PoC: 0 — атака воспроизвелась, 2 — не воспроизвелась (например, после исправления)."""
    print(f"\nИТОГ: {what} — {'ВОСПРОИЗВЕЛОСЬ' if confirmed else 'НЕ ВОСПРОИЗВЕЛОСЬ'}")
    return 0 if confirmed else 2
