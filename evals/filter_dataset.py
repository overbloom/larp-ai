"""Applica il filtro deterministico P1 a un JSONL di esempi generati.

Uso:

    python evals/filter_dataset.py \
        --examples data/raw.jsonl \
        --accepted data/accepted.jsonl \
        --rejected data/rejected.jsonl

Gli scartati non si cancellano: `rejected.jsonl` è il pool gratuito per il
futuro DPO, con il motivo accanto a ogni esempio. Il comando non giudica il
contenuto: quello è il lavoro del judge LLM (§4.2), dopo.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from larp_ai.dataset import DatasetError, filter_examples, load_examples, write_examples


def _write_rejected(rows: list[tuple[object, tuple[str, ...]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for example, reasons in rows:
        payload = {
            "conversation_id": example.conversation_id,
            "turn_idx": example.turn_idx,
            "category": example.category,
            "text": example.text,
            "why": list(reasons),
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--rejected", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        examples = load_examples(args.examples)
    except DatasetError as exc:
        print(f"input non valido: {exc}", file=sys.stderr)
        return 1
    if not examples:
        print("nessun esempio da filtrare", file=sys.stderr)
        return 1

    result = filter_examples(examples)
    write_examples(list(result.accepted), args.accepted)
    _write_rejected(list(result.rejected), args.rejected)

    reasons = Counter(reason for _, found in result.rejected for reason in found)
    total = len(examples)
    print(f"esempi: {total}")
    print(f"accettati: {len(result.accepted)} ({len(result.accepted) / total:.1%})")
    print(f"scartati: {len(result.rejected)}")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
