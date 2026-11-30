"""Fa giudicare gli esempi P1 dal judge LLM (§4.2) e separa accettati e scartati.

Uso (dalla radice del repo, con Ollama in ascolto):

    python evals/judge_dataset.py \
        --examples data/filtered.jsonl \
        --accepted data/accepted.jsonl \
        --rejected data/rejected.jsonl \
        --judge <nome-del-giudice>

Il judge deve appartenere a una famiglia diversa da quella del generatore: il
nome del modello è un argomento, mai una costante nel codice. Gli scartati
restano con gli assi falliti, perché sono il pool gratuito del futuro DPO.

Nessun giudizio viene inventato: se un esempio non produce un giudizio valido
dopo i tentativi previsti, lo script esce con errore e non scrive i file.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from larp_ai.dataset import DatasetError, Example, load_examples, write_examples
from larp_ai.dataset_judge import JUDGE_AXES, SYSTEM_PROMPT, judge_example
from larp_ai.judge import JudgeError

SEED = 20261021


def ask_ollama(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    seed: int,
    timeout: float,
    num_predict: int,
) -> str:
    """Una chiamata non streaming a Ollama: ogni guasto diventa JudgeError."""
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": 0, "seed": seed, "num_predict": num_predict},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise JudgeError(f"{model}: HTTP {exc.code}: {detail}") from exc
    except OSError as exc:
        raise JudgeError(f"{model}: endpoint non raggiungibile: {exc}") from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JudgeError(f"{model}: payload non JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JudgeError(f"{model}: payload non oggetto")
    message = payload.get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise JudgeError(f"{model}: risposta vuota")
    return content


def judge_one(
    example: Example,
    *,
    judge: str,
    endpoint: str,
    attempts: int,
    timeout: float,
    num_predict: int,
) -> dict[str, Any]:
    """Giudica un esempio, riprovando sulle risposte non valide."""

    def call(prompt: str) -> str:
        return ask_ollama(
            endpoint,
            judge,
            prompt,
            seed=SEED,
            timeout=timeout,
            num_predict=num_predict,
        )

    last: JudgeError | None = None
    for _ in range(attempts):
        try:
            return judge_example(example, call=call, judge_name=judge)
        except JudgeError as exc:
            last = exc
    raise JudgeError(f"{judge}/{example.conversation_id}#{example.turn_idx}: {last}")


def _write_rejected(rows: list[tuple[Example, dict[str, Any]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for example, result in rows:
        payload = {
            "conversation_id": example.conversation_id,
            "turn_idx": example.turn_idx,
            "category": example.category,
            "text": example.text,
            "why": list(result["failed_axes"]),
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_verdicts(rows: list[tuple[Example, dict[str, Any]]], path: Path) -> None:
    """Scrive i verdetti completi: servono alla calibrazione, non al dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for example, result in rows:
        payload = {
            "conversation_id": example.conversation_id,
            "turn_idx": example.turn_idx,
            "category": example.category,
            "source": example.source,
            "judge": result["judge"],
            "scores": result["scores"],
            "accepted": result["accepted"],
            "failed_axes": list(result["failed_axes"]),
            "reason": result["reason"],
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
    parser.add_argument(
        "--verdicts",
        type=Path,
        help="scrive i verdetti completi (assi e punteggi) per la calibrazione del judge",
    )
    parser.add_argument("--judge", required=True, help="modello judge, di famiglia diversa")
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument(
        "--num-predict",
        type=int,
        default=2500,
        help="token massimi: i modelli con reasoning ne bruciano molti prima del JSON",
    )
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    try:
        examples = load_examples(args.examples)
    except DatasetError as exc:
        print(f"input non valido: {exc}", file=sys.stderr)
        return 1
    if not examples:
        print("nessun esempio da giudicare", file=sys.stderr)
        return 1

    rows: list[tuple[Example, dict[str, Any]]] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                judge_one,
                example,
                judge=args.judge,
                endpoint=args.endpoint,
                attempts=args.attempts,
                timeout=args.timeout,
                num_predict=args.num_predict,
            ): example
            for example in examples
        }
        for future, example in futures.items():
            try:
                rows.append((example, future.result()))
                print(f"ok {example.conversation_id}#{example.turn_idx}")
            except JudgeError as exc:
                failures.append(str(exc))
                print(f"KO {example.conversation_id}#{example.turn_idx}: {exc}", file=sys.stderr)

    if failures:
        print(f"{len(failures)} esempi senza giudizio valido: nessun file scritto", file=sys.stderr)
        return 1

    rows.sort(key=lambda item: (item[0].conversation_id, item[0].turn_idx))
    accepted = [example for example, result in rows if result["accepted"]]
    rejected = [(example, result) for example, result in rows if not result["accepted"]]
    write_examples(accepted, args.accepted)
    _write_rejected(rejected, args.rejected)
    if args.verdicts:
        _write_verdicts(rows, args.verdicts)

    reasons = Counter(axis for _, result in rejected for axis in result["failed_axes"])
    total = len(rows)
    print(f"esempi: {total}")
    print(f"accettati: {len(accepted)} ({len(accepted) / total:.1%})")
    print(f"scartati: {len(rejected)}")
    for axis in JUDGE_AXES:
        if reasons[axis]:
            print(f"  {axis}: {reasons[axis]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
