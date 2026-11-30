"""Calcola l'accordo fra rater e scrive ``agreement.json``.

Uso (dalla radice del repo):

    uv run python evals/calibration.py \
        --judgments evals/calibration/v0/judgments.jsonl \
        --out evals/calibration/v0/agreement.json

Il report cita l'hash della rubrica: un α senza la versione esatta delle ancore
non è un α pre-registrato.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from larp_ai.calibration import (
    CALIBRATION_PROMPTS,
    JudgmentError,
    agreement_report,
    load_judgments,
    write_agreement,
)

BASE = Path(__file__).resolve().parents[1] / "evals" / "calibration" / "v0"
RUBRIC = Path(__file__).resolve().parents[1] / "evals" / "rubric" / "v0.md"


def _format(alpha: float | None) -> str:
    return "n/d" if alpha is None else f"{alpha:.3f}"


def main(argv: list[str] | None = None) -> int:
    # Su console legacy (cp1252) un "α" non deve far crashare il report già scritto.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, default=BASE / "judgments.jsonl")
    parser.add_argument("--out", type=Path, default=BASE / "agreement.json")
    parser.add_argument("--rubric", type=Path, default=RUBRIC)
    parser.add_argument(
        "--expected-prompts",
        type=int,
        default=CALIBRATION_PROMPTS,
        help="prompt che ogni rater deve aver giudicato (default: 20)",
    )
    args = parser.parse_args(argv)

    try:
        judgments = load_judgments(args.judgments)
        rubric_sha256 = hashlib.sha256(args.rubric.read_bytes()).hexdigest()
        report = agreement_report(
            judgments,
            rubric_sha256=rubric_sha256,
            expected_prompts=args.expected_prompts,
        )
        write_agreement(report, args.out)
    except (JudgmentError, ValueError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1

    axes = report["axes_alpha"]
    print(
        f"{report['n_judgments']} giudizi, {report['n_prompts']} prompt, "
        f"rater: {', '.join(report['raters'])}"
    )
    print(f"α preferenza: {_format(report['preference_alpha'])}")
    print("α assi: " + ", ".join(f"{axis} {_format(value)}" for axis, value in axes.items()))
    if report["not_computable"]:
        print(f"non calcolabili: {', '.join(report['not_computable'])}")
    weakest = report["weakest_axis"] or "n/d"
    print(f"asse più debole: {weakest} ({_format(report['worst_alpha'])})")
    print(f"esito: {report['verdict']} (soglie {report['thresholds']})")
    print(f"scritto: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
