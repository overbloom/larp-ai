#!/usr/bin/env python3
"""Compone gli output A/B anonimi della calibrazione e il foglio per i rater.

Esempio:

    uv run python evals/build_calibration_outputs.py \
        /tmp/larp-calib/qwen__qwen3.5-0.8b__hf__... \
        /tmp/larp-calib/qwen__qwen3-1.7b__hf__...

La chiave A/B viene scritta fuori dal repository (default
``~/.cache/larp-ai/calibration-v0-key.json``): non va pubblicata prima che i
giudizi siano chiusi.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from larp_ai.calibration_outputs import DEFAULT_SEED, build

BASE = Path(__file__).resolve().parent / "calibration" / "v0"
DEFAULT_KEY = Path.home() / ".cache" / "larp-ai" / "calibration-v0-key.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=2, type=Path, help="le due cartelle di run da confrontare")
    parser.add_argument("--prompts", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=BASE / "outputs.jsonl")
    parser.add_argument("--markdown", type=Path, default=BASE / "rater-sheet.md")
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY, help="chiave A/B, fuori dal repo")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    try:
        records = build(
            args.runs,
            prompts_dir=args.prompts,
            out=args.out,
            markdown=args.markdown,
            key_path=args.key,
            seed=args.seed,
        )
    except (ValueError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "prompts": len(records),
                "outputs": str(args.out),
                "markdown": str(args.markdown),
                "key": str(args.key),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
