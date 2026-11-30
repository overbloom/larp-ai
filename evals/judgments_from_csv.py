#!/usr/bin/env python3
"""Scrive i template CSV per i rater e converte i fogli compilati in JSONL.

Esempio:

    # una volta: crea judgments-r1.csv e judgments-r2.csv
    uv run python evals/judgments_from_csv.py --write-templates

    # dopo che i due rater hanno compilato i fogli
    uv run python evals/judgments_from_csv.py \
        evals/calibration/v0/judgments-r1.csv \
        evals/calibration/v0/judgments-r2.csv

Il convertitore rifiuta fogli incompleti: ogni rater deve coprire tutti i
prompt di ``outputs.jsonl``, con tutti gli 8 assi per entrambi gli output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from larp_ai.calibration import JudgmentError
from larp_ai.judgments_csv import convert, write_templates

BASE = Path(__file__).resolve().parent / "calibration" / "v0"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="*", type=Path, help="CSV compilati, uno per rater")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs.jsonl")
    parser.add_argument("--out", type=Path, default=BASE / "judgments.jsonl")
    parser.add_argument("--min-raters", type=int, default=2)
    parser.add_argument(
        "--write-templates",
        action="store_true",
        help="scrive judgments-r1.csv e judgments-r2.csv invece di convertire",
    )
    parser.add_argument("--dir", type=Path, default=BASE, help="cartella dei template")
    parser.add_argument("--force", action="store_true", help="sovrascrive i template esistenti")
    args = parser.parse_args(argv)

    try:
        if args.write_templates:
            if args.csv:
                raise JudgmentError("--write-templates non accetta CSV da convertire")
            paths = write_templates(args.dir, outputs_path=args.outputs, force=args.force)
            print(
                json.dumps(
                    {"templates": [str(path) for path in paths]},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 0
        if not args.csv:
            raise JudgmentError("passa i CSV da convertire oppure usa --write-templates")
        if args.min_raters < 1:
            raise JudgmentError("--min-raters deve essere almeno 1")
        records = convert(
            args.csv,
            outputs_path=args.outputs,
            out_path=args.out,
            min_raters=args.min_raters,
        )
    except (JudgmentError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "judgments": len(records),
                "raters": sorted({record["rater"] for record in records}),
                "prompts": len({record["prompt_id"] for record in records}),
                "out": str(args.out),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
