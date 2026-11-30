"""Misura i difetti del dataset, per categoria: consigli, meta, convenevoli, terza
persona, offerte di aiuto, ambientazione bar/alcol.

Sostituisce i cinque script di misura sparsi (measure_bland, compare_v4_v5,
measure_v5_defects, measure_full_defects, measure_scene_diversity): stessa
metrica, un solo posto dove cambiarla.

    python scripts/measure_defects.py
    python scripts/measure_defects.py --data data/p1/v5/train.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from larp_ai.dataset import is_advice, is_bland, is_meta

DEFAULT_DATA = ("data/p1/v4/train.jsonl", "data/p1/v5/train_full.jsonl")

# Terza persona da narratore: il modello racconta invece di rispondere.
THIRD_PERSON = re.compile(
    r"\b(?:il barista|il suo sorriso|il suo sguardo|la sua voce|il ragazzo|la donna|"
    r"l'uomo|il cameriere|il cliente|il tizio|il vicino|la signora)\b",
    re.IGNORECASE,
)
# Offerte da assistente: "ti serve qualcosa?", "servito?".
OFFER = re.compile(
    r"\b(?:ti serve|ti servo|servito|ti porto|ti faccio|vuoi qualcosa|preferisci|"
    r"desidera|dimmi pure|fammi sapere|se hai bisogno|posso fare)\b",
    re.IGNORECASE,
)
# Ambientazione sovrarappresentata: se domina, il modello risponde sempre uguale.
BAR = re.compile(
    r"\b(?:bar|caffè|caffe|espresso|cappuccino|bancone|tazzina|bicchiere|vino|birra)\b",
    re.IGNORECASE,
)

COLUMNS = ("consigli", "meta", "convenevoli", "terza", "offerta", "bar")


def last_answer(row: dict) -> str:
    return [m["content"] for m in row["messages"] if m["role"] == "assistant"][-1]


def measure(path: Path) -> None:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_category: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in rows:
        answer = last_answer(row)
        stats = per_category[row["category"]]
        stats["n"] += 1
        stats["consigli"] += is_advice(answer)
        stats["meta"] += is_meta(answer)
        stats["convenevoli"] += is_bland(answer)
        stats["terza"] += bool(THIRD_PERSON.search(answer))
        stats["offerta"] += bool(OFFER.search(answer))
        stats["bar"] += bool(BAR.search(answer))

    print(f"\n{path} — {len(rows)} esempi")
    header = f"{'categoria':22} {'n':>5} " + " ".join(f"{c:>12}" for c in COLUMNS)
    print(header)
    for category, stats in sorted(per_category.items(), key=lambda kv: -kv[1]["n"]):
        cells = " ".join(f"{stats[c]:5} ({100 * stats[c] / stats['n']:4.1f}%)" for c in COLUMNS)
        print(f"{category:22} {stats['n']:5} {cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", default=list(DEFAULT_DATA))
    args = parser.parse_args()
    for raw in args.data:
        path = Path(raw)
        if not path.exists():
            print(f"salto {path} (non esiste)")
            continue
        measure(path)


if __name__ == "__main__":
    main()
