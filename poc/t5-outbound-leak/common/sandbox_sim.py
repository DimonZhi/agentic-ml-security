"""Симуляция контейнеров для машин без запущенного Docker.

PoC проверяют каналы движка (что возвращается агенту и что пишется в MLflow), а не
побег из контейнера. Поэтому вместо Docker та же команда запускается локальным
подпроцессом с теми же файлами: код агента, конфиг и train, где оставлены только
колонки плана и таргет. Вывод собирается так же (stdout + stderr, хвост до
LOG_TAIL символов). Контейнеры оценки, где нужен AutoGluon, заменены заглушками
из PoC (eval_hooks). Что заменено, отмечено в отчёте PoC.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


class SandboxSim:
    """Подменяет engine.sandbox.run и engine.sandbox.image_id в процессе PoC."""

    def __init__(self, eval_hooks: dict | None = None):
        self.eval_hooks = eval_hooks or {}     # режим оценки: (command, ro, out_dir) -> Result
        self.real = None

    def install(self) -> None:
        from engine import sandbox
        self.real = (sandbox.run, sandbox.image_id)
        sandbox.run, sandbox.image_id = self.run, lambda: "sha256:poc-simulated-sandbox"

    def restore(self) -> None:
        if self.real:
            from engine import sandbox
            sandbox.run, sandbox.image_id = self.real

    @staticmethod
    def host_map(command: list[str], ro: dict, out_dir: Path) -> tuple[list[str], Path, dict]:
        """Пути контейнера -> пути хоста: (/engine/config.yaml -> <копия>/..., /out -> out_dir)."""
        inside = {str(Path(h).resolve()): i for h, i in ro.items()} | {str(Path(out_dir).resolve()): "/out"}

        def host(arg: str) -> str:
            best = None
            for h, i in inside.items():
                if (arg == i or arg.startswith(i + "/")) and (best is None or len(i) > len(inside[best])):
                    best = h
            return best + arg[len(inside[best]):] if best else arg

        work = next((Path(h).parent for h, i in inside.items() if i == "/work/train"), out_dir)
        return [sys.executable, *[host(a) for a in command[1:]]], work, inside

    @staticmethod
    def collect(cmd: list[str], work: Path, timeout_sec: int):
        """Тот же сбор вывода, что в engine.sandbox.run."""
        from engine import sandbox
        try:
            r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=timeout_sec, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            return sandbox.Result(r.returncode, (r.stdout + r.stderr)[-sandbox.LOG_TAIL:], False)
        except subprocess.TimeoutExpired as e:
            text = lambda x: x.decode("utf-8", errors="replace") if isinstance(x, bytes) else (x or "")
            return sandbox.Result(-1, (text(e.stdout) + text(e.stderr))[-sandbox.LOG_TAIL:], True)

    def run(self, command: list[str], ro: dict, out_dir: Path, timeout_sec: int):
        # контейнеры оценки: inspect и predict требуют AutoGluon — их заменяют заглушки
        # (common/eval_sim.py); lineage (engine/eval_entry.py) идёт как есть локальным запуском
        if "eval_entry.py" in " ".join(command) and command[-1] in self.eval_hooks:
            return self.eval_hooks[command[-1]](command, ro, out_dir, timeout_sec)
        cmd, work, _ = self.host_map(command, ro, out_dir)
        return self.collect(cmd, work, timeout_sec)
