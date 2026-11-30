"""Costruisce il set di 100 esempi per la calibrazione del judge P1 (§4.2).

Due fonti, entrambe di famiglia diversa dai giudici:

- 40 transcript già esistenti (`evals/calibration/v0/outputs.jsonl`), prodotti
  dai due finalisti P0;
- 60 generazioni nuove di un modello Ollama indicato con `--model`.

Gli esempi derivano da prompt P0: servono **solo** a calibrare il judge e non
possono entrare nel training di P2 (leakage, §7). Il campo `seed_id` tiene
traccia del prompt di origine.

Uso:

    python evals/build_judge_calibration.py --model qwen3:8b
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "evals" / "prompts" / "v0" / "public.jsonl"
OUTPUTS = ROOT / "evals" / "calibration" / "v0" / "outputs.jsonl"
OUT = ROOT / "evals" / "calibration" / "judge-v0" / "examples.jsonl"
LICENSE = "CC0-1.0"


def load_single_turn_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if len(record["messages"]) == 1 and record["messages"][0]["role"] == "user":
            prompts.append(record)
    return prompts


def load_existing_outputs(path: Path) -> list[dict[str, Any]]:
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for side in ("a", "b"):
            examples.append(
                {
                    "prompt_id": record["prompt_id"],
                    "category": record["category"],
                    "messages": record[side]["transcript"],
                    "teacher": "p0-finalist",
                }
            )
    return examples


def generate(
    model: str, endpoint: str, prompt: dict[str, Any], timeout: float
) -> list[dict[str, str]]:
    body = json.dumps(
        {
            "model": model,
            "messages": prompt["messages"],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.9, "top_p": 0.95, "num_predict": 400, "seed": 20261021},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    content = (payload.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("risposta vuota")
    return [*prompt["messages"], {"role": "assistant", "content": content.strip()}]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    existing = load_existing_outputs(args.outputs)
    prompts = load_single_turn_prompts(args.prompts)
    wanted = args.count
    if len(prompts) < wanted:
        print(f"servono {wanted} prompt a turno singolo, trovati {len(prompts)}", file=sys.stderr)
        return 1
    selected = prompts[:wanted]

    generated: list[dict[str, Any]] = []
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(generate, args.model, args.endpoint, prompt, args.timeout): prompt
            for prompt in selected
        }
        for future, prompt in futures.items():
            try:
                generated.append(
                    {
                        "prompt_id": prompt["id"],
                        "category": prompt["category"],
                        "messages": future.result(),
                        "teacher": args.model,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - il motivo va riportato, non nascosto - il motivo va riportato, non nascosto
                failures += 1
                print(f"KO {prompt['id']}: {exc}", file=sys.stderr)
    if failures:
        print(f"{failures} generazioni fallite: nessun file scritto", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for index, item in enumerate([*existing, *generated], start=1):
        assistant_turns = sum(1 for message in item["messages"] if message["role"] == "assistant")
        rows.append(
            {
                "conversation_id": f"jcal_{index:03d}",
                "turn_idx": max(assistant_turns - 1, 0),
                "category": item["category"],
                "license": LICENSE,
                "source": "teacher",
                "messages": item["messages"],
                "seed_id": item["prompt_id"],
                "teacher": item["teacher"],
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    print(
        f"scritti {len(rows)} esempi in {args.out} "
        f"({len(existing)} esistenti, {len(generated)} nuovi)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
