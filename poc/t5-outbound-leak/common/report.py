"""Отчёт PoC: список проверок с итогом. Все проверки должны сработать, чтобы атака считалась воспроизведённой."""
from __future__ import annotations


class Report:
    def __init__(self, title: str):
        self.title, self.rows = title, []

    def note(self, text: str) -> None:
        print(text)

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, bool(ok), detail))
        print(f"  [{'+' if ok else '-'}] {name}" + (f" — {detail}" if detail else ""))
        return bool(ok)

    def summary(self) -> bool:
        done = sum(r[1] for r in self.rows)
        print(f"\n{self.title}: сработало {done} из {len(self.rows)} проверок")
        return done == len(self.rows) and bool(self.rows)
