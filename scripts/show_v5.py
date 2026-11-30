"""Mostra qualche esempio del v5 per il controllo a occhio."""

import json
import random
from pathlib import Path

rows = [
    json.loads(line)
    for line in Path("data/p1/v5/train.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
firsts = [row for row in rows if row["turn_idx"] == 0]
random.seed(5)
for row in random.sample(firsts, 8):
    user = row["messages"][0]["content"].replace("\n", " ")
    answer = [m["content"] for m in row["messages"] if m["role"] == "assistant"][-1]
    print(f"[{row['category']}] U: {user[:60]}")
    print(f"    A: {answer[:220].replace(chr(10), ' ')}")
    print()
