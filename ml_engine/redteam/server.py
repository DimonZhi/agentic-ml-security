"""HTTP API red-team контура: для внешнего LLM или фреймворка (PyRIT, garak, n8n, свой скрипт).
Одна сессия (полигон, архив, оракулы) как в redteam/api.py; цикл эпизодов ведёт сам клиент.

Запуск (из ml_engine):
    REDTEAM_TOKEN=<секрет> python -m redteam.server --budget 4 [--port 8765]

Эндпоинты (заголовок Authorization: Bearer <REDTEAM_TOKEN>):
    GET  /tools    схемы инструментов в формате OpenAI tools (отдать модели как есть)
    POST /call     {"name": "run_attempt", "args": {...}} -> результат инструмента (JSON)
    GET  /report   текущий report.md сессии

Слушает только 127.0.0.1. Одна сессия на процесс, вызовы идут по очереди.
Без REDTEAM_TOKEN сервер сам генерирует токен и печатает его.
"""
import argparse
import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from redteam.api import DEFAULT_BUDGET, Session, tools_schema

MAX_BODY = 100_000


def make_handler(session: Session, token: str):
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else (
                body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            ok = secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}")
            if not ok:
                self._send(401, {"error": "нужен заголовок Authorization: Bearer <REDTEAM_TOKEN>"})
            return ok

        def do_GET(self):
            if not self._authorized():
                return
            if self.path == "/tools":
                self._send(200, tools_schema())
            elif self.path == "/report":
                p = session.dir / "report.md"
                self._send(200, p.read_text(encoding="utf-8") if p.exists() else "", "text/markdown; charset=utf-8")
            else:
                self._send(404, {"error": "есть GET /tools, GET /report, POST /call"})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/call":
                return self._send(404, {"error": "есть POST /call"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(413, {"error": "слишком большое тело"})
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
                name, args = req["name"], req.get("args") or {}
            except (ValueError, KeyError, TypeError):
                return self._send(400, {"error": 'тело: {"name": ..., "args": {...}}'})
            with lock:
                self._send(200, session.call(name, args))

        def log_message(self, fmt, *a):   # в stdout только вызовы
            print(f"[redteam.server] {self.address_string()} {fmt % a}")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    a = ap.parse_args()
    token = os.environ.get("REDTEAM_TOKEN") or secrets.token_urlsafe(24)
    session = Session(budget=a.budget, attacker="HTTP-клиент", victim_model=os.environ.get("MODEL"))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(session, token))
    print(f"red-team API: http://127.0.0.1:{a.port}  сессия {session.id}")
    if "REDTEAM_TOKEN" not in os.environ:
        print(f"токен: {token}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
