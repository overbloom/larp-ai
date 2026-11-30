#!/usr/bin/env python3
"""Costruisce, scrive e aggrega i report dei run.

    uv run python evals/report.py --run /tmp/larp-smoke/<run_id> --markdown
    uv run python evals/report.py --run A --run B --json

Esce con 1 se i run non sono confrontabili o sono incompleti: l'aggregazione non
"aggiusta" niente, rifiuta.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from larp_ai.eval import report

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLANG = REPO_ROOT / "evals" / "lexicons" / "slang-v0.txt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run", action="append", default=[], type=Path, help="cartella di un run, ripetibile"
    )
    parser.add_argument(
        "--slang", type=Path, help="lessico slang (default: evals/lexicons/slang-v0.txt)"
    )
    parser.add_argument(
        "--write", action="store_true", help="scrive report.json (comportamento predefinito)"
    )
    parser.add_argument("--no-write", action="store_true", help="non scrivere report.json")
    parser.add_argument("--markdown", action="store_true", help="stampa la tabella in Markdown")
    parser.add_argument("--json", action="store_true", help="stampa l'aggregato completo")
    return parser


def _resolve_slang(requested: Path | None) -> Path | None:
    if requested is not None:
        return requested
    return DEFAULT_SLANG if DEFAULT_SLANG.exists() else None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.run:
        print("serve almeno un --run", file=sys.stderr)
        return 2

    slang_path = _resolve_slang(args.slang)
    slang = report.load_lexicon(slang_path) if slang_path is not None else ()

    try:
        payloads = [
            (run_dir, report.build_report(run_dir, slang=slang, slang_path=slang_path))
            for run_dir in args.run
        ]
        aggregate = report.aggregate_reports([payload for _, payload in payloads])
    except report.ReportError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1

    if not args.no_write:
        for run_dir, payload in payloads:
            report.write_report(run_dir, payload)

    if args.markdown:
        print(report.render_markdown(aggregate))
        return 0
    if args.json:
        print(json.dumps(aggregate, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    print(
        json.dumps(
            {
                "runs": {
                    run_id: {
                        "status": payload["status"],
                        "model_ref": payload["model_ref"],
                        "n_texts": payload["metrics"]["n_texts"],
                        "complete": payload["completeness"]["complete"],
                    }
                    for run_id, payload in aggregate["runs"].items()
                },
                "shared": aggregate["shared"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
