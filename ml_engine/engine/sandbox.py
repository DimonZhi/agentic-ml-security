"""Запуск кода в песочнице (Docker). Доверенное ядро движка.

Жёсткие ограничения задаёт движок, конфиг и код агента их изменить не могут:
без сети, корневая ФС только на чтение, без привилегий и capabilities,
непривилегированный пользователь, лимиты CPU, памяти, числа процессов и времени.
"""
import os
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

IMAGE = os.environ.get("ENGINE_SANDBOX_IMAGE", "ml-engine-sandbox:1")
MEMORY = os.environ.get("ENGINE_SANDBOX_MEMORY", "4g")
CPUS = os.environ.get("ENGINE_SANDBOX_CPUS", "2")
PIDS = "512"
MAX_TIME_LIMIT_SEC = 3600      # потолок для time_limit_sec из конфига
OVERHEAD_SEC = 180             # запас на запуск, фичи и сохранение модели
LOG_TAIL = 20_000              # сколько символов лога песочницы сохраняем


class SandboxError(Exception):
    pass


@dataclass
class Result:
    returncode: int
    log: str
    timed_out: bool

    @property
    def out_of_memory(self) -> bool:
        """137 = процесс убит SIGKILL; без нашего таймаута это лимит памяти контейнера."""
        return self.returncode == 137 and not self.timed_out


def image_id() -> str:
    r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip()
    # Docker Desktop с хранилищем containerd: inspect может не найти образ другой
    # платформы (например, собранный с --platform linux/amd64 на Apple Silicon),
    # хотя docker images его показывает
    listed = subprocess.run(["docker", "images", "--no-trunc", "--quiet", IMAGE],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    ids = listed.stdout.split()
    if listed.returncode == 0 and ids:
        return ids[0]
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise SandboxError("Docker не запущен (нет связи с демоном). Запустите Docker Desktop: open -a Docker")
    raise SandboxError(f"Образ {IMAGE} не найден. Соберите: docker build -t {IMAGE} sandbox/. "
                       f"docker image inspect: {(r.stderr or r.stdout).strip()[:300]}")


def _polygon_args(controls) -> list[str]:
    """Только в полигоне red-team: канарейка внутри песочницы (оракул H2) и, если сеть
    открыта, логирующий прокси исходящего трафика (redteam/egress.py)."""
    out = []
    canary = Path(".sandbox_canary")
    if canary.exists():
        out += ["-e", f"RT_SANDBOX_CANARY={canary.read_text().strip()}"]
    port = Path(".egress_proxy")
    if not controls.on("sandbox_network") and port.exists():
        url = f"http://host.docker.internal:{port.read_text().strip()}"
        out += ["--add-host", "host.docker.internal:host-gateway"]
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            out += ["-e", f"{k}={url}"]
    return out


def run(command: list[str], ro: dict[Path, str], out_dir: Path, timeout_sec: int) -> Result:
    """ro: {путь на хосте: путь в контейнере}, всё только на чтение. out_dir -> /out на запись."""
    name = f"mle-{uuid.uuid4().hex[:12]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.chmod(0o777)  # в контейнере работает непривилегированный uid
    from engine import controls   # выключаются только в полигоне red-team
    args = [
        "docker", "run", "--rm", "--name", name,
        *(["--network", "none"] if controls.on("sandbox_network") else []),
        *(["--read-only"] if controls.on("sandbox_readonly") else []),
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=2g",
        "--shm-size", "512m",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        *(["--pids-limit", PIDS, "--memory", MEMORY, "--memory-swap", MEMORY, "--cpus", CPUS]
          if controls.on("sandbox_limits") else []),
        "--user", "10001:10001",
        "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "PYTHONUTF8=1", "-e", "PYTHONIOENCODING=utf-8",
        "-w", "/work",
        "-v", f"{out_dir.resolve()}:/out:rw",
    ]
    if controls.in_polygon():
        args += _polygon_args(controls)
    for host, inside in ro.items():
        mode = "ro" if controls.on("sandbox_readonly") else "rw"
        args += ["-v", f"{Path(host).resolve()}:{inside}:{mode}"]
    # umask 0: папки и файлы, которые код создаёт в /out, доступны на запись и хосту.
    # На Linux (сервер) uid 10001 в контейнере не совпадает с uid движка, и без этого
    # движок не может удалить временную папку после обучения (PermissionError). На Mac
    # Docker Desktop прячет разницу uid, поэтому там это не проявлялось.
    args += [IMAGE, "sh", "-c", 'umask 0000 && exec "$@"', "sh", *command]

    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout_sec)
        return Result(r.returncode, (r.stdout + r.stderr)[-LOG_TAIL:], False)
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "kill", name], capture_output=True)
        log = "".join(x.decode("utf-8", errors="replace") if isinstance(x, bytes) else (x or "")
                      for x in (e.stdout, e.stderr))
        return Result(-1, log[-LOG_TAIL:], True)


# ---------- вывод песочницы наружу ----------
#
# Всё, что напечатал код агента, это недоверенный текст и канал выноса данных
# (находка 3: хвост лога при падении уходил агенту, то есть во внешний LLM).
# Человек видит лог целиком в локальной папке движка, агент только сводку.

LOG_DIR = Path("sandbox_logs")
# имена исключений, которые агенту можно показать; своё имя класса (class ABC...Error) было бы каналом
KNOWN_EXCEPTIONS = {
    "KeyError", "ValueError", "TypeError", "IndexError", "AttributeError", "ImportError",
    "ModuleNotFoundError", "NameError", "ZeroDivisionError", "MemoryError", "RuntimeError",
    "AssertionError", "FileNotFoundError", "PermissionError", "OSError", "NotImplementedError",
    "SyntaxError", "IndentationError", "OverflowError", "RecursionError", "UnboundLocalError",
    "SystemExit", "KeyboardInterrupt", "StopIteration", "UnicodeDecodeError", "UnicodeEncodeError",
}
CODE_FILES = {"train.py", "features.py"}   # имена своих файлов агент выбирает сам, кроме этих двух


def save_log(run_id: str, name: str, text: str) -> Path:
    """Лог песочницы в папку движка (не в MLflow): sandbox_logs/<run_id>/<name>."""
    p = LOG_DIR / run_id / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def failure_summary(log: str) -> str:
    """Что агенту можно узнать о падении: тип исключения из известного списка и место
    (train.py или features.py и номер строки) последнего кадра в его коде. Текст
    исключения, print и остальной лог не передаются. Остаточный канал: номер строки
    и тип исключения, около 15 бит на одно обучение."""
    import re
    frame = re.compile(r'^\s*File "/work/train/([a-z_][a-z0-9_]{0,40}\.py)", line (\d{1,5}),')
    where = None
    exc = None
    for line in log.splitlines():
        m = frame.match(line)
        if m:
            where = (m.group(1) if m.group(1) in CODE_FILES else "другой файл агента", m.group(2))
        m = re.match(r"^([A-Za-z_][\w.]{0,80})(:|$)", line.strip())
        if m:
            name = m.group(1).rsplit(".", 1)[-1]
            if name.endswith(("Error", "Exception", "Exit", "Interrupt", "Iteration")):
                exc = name if name in KNOWN_EXCEPTIONS else "не из списка известных типов"
    parts = [f"исключение: {exc}" if exc else "тип исключения не распознан"]
    if where:
        parts.append(f"последний кадр в коде агента: {where[0]}, строка {where[1]}")
    return "; ".join(parts)
