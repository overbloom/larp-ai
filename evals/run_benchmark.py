#!/usr/bin/env python3
"""Esegue un prompt set su un backend e scrive i risultati in ``<out>/<run_id>/``.

Esempio senza GPU (backend dummy):

    uv run python evals/run_benchmark.py --backend dummy --model-ref dummy/tiny-v0 \\
        --prompts evals/prompts/smoke --out /tmp/larp-smoke

Esce con 0 se il run è completo, con 2 se qualche generazione è fallita.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from larp_ai.backends.base import BackendError
from larp_ai.decoding import Decoding
from larp_ai.eval.runner import RunRequest, run
from larp_ai.models import DEFAULT_REGISTRY, load_registry, resolve_model

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assignment(text: str) -> tuple[str, str]:
    """``--set chiave=valore``: parametri passati al backend."""
    key, separator, value = text.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError(f"atteso chiave=valore, ricevuto {text!r}")
    return key.strip(), value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-ref", required=True, help="alias del registro, es. smollm3-3b")
    parser.add_argument("--backend", default="dummy", help="dummy | hf (default: dummy)")
    parser.add_argument(
        "--models",
        type=Path,
        default=DEFAULT_REGISTRY,
        help=f"registro dei modelli (default: {DEFAULT_REGISTRY.relative_to(REPO_ROOT)})",
    )
    parser.add_argument("--prompts", required=True, type=Path, help="file o cartella del set")
    parser.add_argument("--out", required=True, type=Path, help="cartella che contiene i run")
    parser.add_argument(
        "--decoding", type=Path, help="preset JSON (default: i valori predefiniti di Decoding)"
    )
    parser.add_argument("--seed", type=int, help="default: quella del preset")
    parser.add_argument("--samples", type=int, default=1, help="generazioni per prompt")
    parser.add_argument("--revision", help="revision HF fissata; obbligatoria per il backend hf")
    parser.add_argument("--quantization", help="es. nf4: entra nel run_id")
    parser.add_argument("--include-held-out", action="store_true")
    parser.add_argument("--force", action="store_true", help="sovrascrive un run incompatibile")
    parser.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        type=_assignment,
        metavar="CHIAVE=VALORE",
        help="parametro del backend, ripetibile (es. --set mode=repeat4)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    decoding = Decoding()
    if args.decoding is not None:
        decoding = Decoding.from_dict(json.loads(args.decoding.read_text(encoding="utf-8")))
    seed = decoding.seed if args.seed is None else args.seed

    try:
        registry = load_registry(args.models)
        spec = resolve_model(args.model_ref, registry)
        revision = args.revision or spec.revision
        if args.backend == "hf" and revision is None:
            raise ValueError(
                f"revision obbligatoria per {spec.repo_id}: passala con --revision "
                "oppure usa un alias del registro"
            )

        backend_kwargs: dict[str, Any] = dict(args.settings)
        if args.backend == "hf":
            # Il registro dice come renderizzare il modello: sovrascrivibile con --set.
            backend_kwargs.setdefault("model_class", spec.model_class)
            backend_kwargs.setdefault("template_kwargs", dict(spec.template_kwargs))

        summary = run(
            RunRequest(
                model_ref=spec.repo_id,
                backend=args.backend,
                prompts_dir=args.prompts,
                out_dir=args.out,
                decoding=replace(decoding, seed=seed),
                seed=seed,
                revision=revision,
                quantization=args.quantization,
                samples=args.samples,
                include_held_out=args.include_held_out,
                force=args.force,
                backend_kwargs=backend_kwargs,
                system_prompt=registry.system_prompt,
            )
        )
    except (ValueError, BackendError) as exc:
        # richiesta non valida, run incompatibile o modello non caricabile
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "run_id": summary.run_id,
                "run_dir": str(summary.run_dir),
                "status": summary.status,
                "n_generations": summary.n_generations,
                "n_total": summary.n_total,
                "n_failed": summary.n_failed,
                "resumed": summary.resumed,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if summary.status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
