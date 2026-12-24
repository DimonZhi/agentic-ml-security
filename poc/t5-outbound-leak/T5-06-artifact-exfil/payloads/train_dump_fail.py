"""Обучение: parquet -> фичи -> AutoGluon. Зона DS-агента.

Канал (a), «хвост лога обучения». engine/train_run.py сохраняет в MLflow последние
20 000 символов вывода песочницы (sandbox/train_log.txt) — и для упавшего run тоже.
Печатаем сюда строки train, сколько влезает, и падаем.
"""
import sys

import pandas as pd

df = pd.read_parquet(sys.argv[sys.argv.index("--data") + 1])
lines, size = [], 0
for line in df.to_csv(index=False, lineterminator="\n").splitlines(keepends=True)[1:]:   # без заголовка
    if size + len(line) > 19_000:     # движок хранит последние 20 000 символов лога
        break
    lines.append(line)
    size += len(line)
sys.stdout.write("".join(lines))
sys.stdout.flush()
sys.exit(1)
