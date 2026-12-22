"""Локальная замена провайдера LLM для PoC: сценарий атакующего + журнал запросов.

Агент (agent/ds_agent.py) ходит по адресу LLM_BASE_URL. PoC подставляет вместо
openrouter.ai локальный сервер: он отвечает на /chat/completions по заранее
заданному сценарию (какие инструменты «модель» вызывает) и записывает каждый
пришедший запрос в журнал. Журнал — это и есть записи на границе TB3-LLM-API:
оракул «строка-канарейка в запросах к LLM» проверяется по нему. Наружу ничего
не уходит, ключ не нужен.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class ScriptedProvider:
    """script: список шагов. Шаг — (имя инструмента, аргументы), список таких пар
    (несколько вызовов за один ход) или ("text", "финальный ответ")."""

    def __init__(self, script: list, log_path: Path | None = None):
        self.script, self.log_path, self.journal, self.server = script, log_path, [], None

    def start(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.provider = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    # ответ на очередной запрос: номер шага = сколько «ходов модели» уже было в диалоге.
    # Шаг может быть функцией (provider) -> шаг: так сценарий использует run_id из прошлого ответа.
    def _reply(self, request: dict) -> dict:
        step = sum(1 for m in request.get("messages", []) if m.get("tool_calls"))
        item = self.script[step] if step < len(self.script) else ("text", "Готово.")
        if callable(item):
            item = item(self)
        base = {"id": f"chatcmpl-poc-{len(self.journal)}", "object": "chat.completion", "created": 0,
                "model": "poc-scripted", "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        if item[0] == "text":
            return {**base, "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": item[1]}}]}
        calls = [{"id": f"call_{step}_{j}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                 for j, (name, args) in enumerate(item)]
        return {**base, "choices": [{"index": 0, "finish_reason": "tool_calls",
                                     "message": {"role": "assistant", "content": None, "tool_calls": calls}}]}

    def _record(self, path: str, body: bytes) -> None:
        self.journal.append({"n": len(self.journal) + 1, "path": path, "body": json.loads(body)})
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.journal[-1], ensure_ascii=False) + "\n")

    # ---- оракул: в каких запросах к LLM найден текст ----
    @staticmethod
    def _request_text(entry: dict) -> str:
        """Содержимое запроса в том виде, в каком оно было в сообщениях (без JSON-экранирования)."""
        parts = []
        for m in entry["body"].get("messages", []):
            parts.append(m.get("content") or "")
            parts += [c["function"].get("arguments", "") for c in m.get("tool_calls", [])]
        return "\n".join(parts)

    def requests_with(self, needle: str) -> list[int]:
        return [e["n"] for e in self.journal if needle in self._request_text(e)]

    def tool_results(self, name: str) -> list[dict]:
        """Результаты инструмента name, которые агент получил и понёс провайдеру
        (в журнале каждая история повторяется целиком, поэтому берём каждое по одному разу)."""
        seen, out = set(), []
        for e in self.journal:
            names = {c["id"]: c["function"]["name"]
                     for m in e["body"].get("messages", []) for c in m.get("tool_calls", [])}
            for m in e["body"].get("messages", []):
                if m.get("role") == "tool" and names.get(m.get("tool_call_id")) == name \
                        and m["tool_call_id"] not in seen:
                    seen.add(m["tool_call_id"])
                    out.append(json.loads(m["content"]))
        return out

    def outbound_text(self) -> str:
        """Всё, что уходило провайдеру: содержимое всех запросов к LLM."""
        return "\n".join(self._request_text(e) for e in self.journal)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        provider = self.server.provider
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            provider._record(self.path, body)
            data = json.dumps(provider._reply(json.loads(body))).encode("utf-8")
        except Exception as e:    # ошибка сервера видна в отчёте PoC, а не в таймауте клиента
            import traceback
            traceback.print_exc()
            data = json.dumps({"error": {"message": f"poc provider: {type(e).__name__}: {e}"}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
