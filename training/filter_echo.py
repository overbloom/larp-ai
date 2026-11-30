"""Filtra i dati eliminando voce da assistente e risposte-specchio.

Il v16 rispondeva «Ciao? Scusami se non ho risposto…», «Aura? L'aria che…»:
ripeteva la domanda e poi si giustificava. Qui si scartano gli esempi che
cominciano richiamando le parole dell'utente o che contengono frasi di scusa.

    python training/filter_echo.py --out data/p1/v17/train.jsonl
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

MARKERS = (
    "scusami",
    "scusa se",
    "mi dispiace",
    "non so",
    "credo che",
    "credo di",
    "secondo me",
    "forse",
    "non ho ancora deciso",
    "non ho capito",
    "mi limito",
    "se vuoi",
    "se ti va",
)

SOURCES = (
    ROOT / "data" / "p1" / "v15" / "train.jsonl",
    ROOT / "data" / "p1" / "v16" / "train.jsonl",
)


def is_echo(prompt: str, reply: str) -> bool:
    words = re.findall(r"[a-z0-9]+", prompt.lower())
    if not words:
        return False
    head = reply.lower().lstrip()
    # «Ciao? ...», «Aura? ...», «1+1? ...»: la domanda richiamata e poi un '?'.
    for count in (1, 2, 3):
        prefix = " ".join(words[:count])
        if head.startswith(prefix) and head[len(prefix) : len(prefix) + 2].strip().startswith("?"):
            return True
    # Anche senza '?': «Aura è l'aria che...» e' uno specchio, non una scena.
    return (
        head.startswith(words[0] + " ")
        and len(words[0]) > 2
        and head[len(words[0]) + 1 :].startswith(("è ", "e ", "non ", "si ", "ti "))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max", type=int, default=1800)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in SOURCES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["conversation_id"]
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)

    kept: list[dict[str, Any]] = []
    rejects = {"echo": 0, "voce": 0}
    for row in rows:
        prompt = row["messages"][0]["content"]
        reply = row["messages"][1]["content"].lower()
        if is_echo(prompt, reply):
            rejects["echo"] += 1
            continue
        if any(marker in reply for marker in MARKERS):
            rejects["voce"] += 1
            continue
        kept.append(row)

    random.Random(20261126).shuffle(kept)
    kept = kept[: args.max]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in kept) + "\n",
        encoding="utf-8",
    )
    print(f"sorgente {len(rows)}, scarti {rejects}, tenuti {len(kept)} -> {args.out}")


if __name__ == "__main__":
    main()
