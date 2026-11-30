"""Unisce dataset per categoria: base + una sorgente sostitutiva per ogni categoria.

    python scripts/merge_dataset.py \
        --base data/p1/v4/train.jsonl \
        --replace small_talk=data/p1/v6/train.jsonl \
        --replace shitposting_comeback=data/p1/v5/train.jsonl \
        --out data/p1/v6/train_full.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--replace",
        action="append",
        default=[],
        metavar="CATEGORIA=FILE",
        help="sostituisce tutte le righe di quella categoria con quelle del file",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sources: dict[str, Path] = {}
    for spec in args.replace:
        category, _, raw_path = spec.partition("=")
        if not raw_path:
            raise SystemExit(f"--replace malformato: {spec}")
        sources[category] = Path(raw_path)

    kept = [row for row in load(args.base) if row["category"] not in sources]
    rows = list(kept)
    for category, path in sources.items():
        # Il file sostitutivo può contenere più categorie: si prende solo la sua.
        rows.extend(row for row in load(path) if row["category"] == category)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    print(f"base tenuto: {len(kept)}")
    for category, path in sources.items():
        count = sum(1 for row in load(path) if row["category"] == category)
        print(f"{category}: {count} da {path}")
    print(f"totale in {args.out}: {len(rows)}")
    print(f"conversazioni: {len({row['conversation_id'] for row in rows})}")


if __name__ == "__main__":
    main()
