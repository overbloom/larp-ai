"""Fa giudicare le coppie di calibrazione a due giudici LLM e scrive i giudizi.

Uso (dalla radice del repo, con Ollama in ascolto):

    python evals/judge_calibration.py \
        --judges deepseek-v4.1-flash:cloud gpt-oss:120b-cloud \
        --out evals/calibration/v0/judgments.jsonl

Deviazione dichiarata: i rater sono modelli, non umani. L'α che ne esce misura
la riproducibilità della rubrica fra modelli; non sostituisce l'accordo umano
previsto dal protocollo e va scritto come tale nel report.

Nessun giudizio viene inventato: se un giudice non produce un giudizio valido
dopo i tentativi previsti, lo script esce con errore e non scrive il file.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from larp_ai.judge import SYSTEM_PROMPT, JudgeError, build_judge_prompt, build_judgment

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "evals" / "calibration" / "v0"
RUBRIC = ROOT / "evals" / "rubric" / "v0.md"


def load_outputs(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise JudgeError(f"{path}:{number}: JSON non valido: {exc}") from exc
    return records


def ask_ollama(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    seed: int,
    timeout: float,
    num_predict: int,
) -> str:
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
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise JudgeError(f"{model}: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise JudgeError(f"{model}: endpoint non raggiungibile: {exc}") from exc
    message = payload.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise JudgeError(f"{model}: risposta vuota")
    return content


def judge_one(
    record: dict[str, Any],
    *,
    judge: str,
    rubric: str,
    endpoint: str,
    seed: int,
    attempts: int,
    timeout: float,
    num_predict: int,
) -> dict[str, Any]:
    prompt = build_judge_prompt(rubric, record)
    last: JudgeError | None = None
    for _ in range(attempts):
        try:
            reply = ask_ollama(
                endpoint,
                judge,
                prompt,
                seed=seed,
                timeout=timeout,
                num_predict=num_predict,
            )
            return build_judgment(
                reply,
                rater=judge,
                prompt_id=record["prompt_id"],
                output_a=record["a"]["output_id"],
                output_b=record["b"]["output_id"],
            )
        except JudgeError as exc:
            last = exc
    raise JudgeError(f"{judge}/{record['prompt_id']}: {last}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs.jsonl")
    parser.add_argument("--rubric", type=Path, default=RUBRIC)
    parser.add_argument("--judges", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=BASE / "judgments.jsonl")
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--num-predict",
        type=int,
        default=3500,
        help="token massimi per giudizio: i modelli con reasoning ne bruciano molti prima del JSON",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    rubric = args.rubric.read_text(encoding="utf-8")
    records = load_outputs(args.outputs)
    if not records:
        print("nessun output da giudicare", file=sys.stderr)
        return 1

    jobs = [(judge, record) for judge in args.judges for record in records]
    judgments: list[dict[str, Any]] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                judge_one,
                record,
                judge=judge,
                rubric=rubric,
                endpoint=args.endpoint,
                seed=args.seed,
                attempts=args.attempts,
                timeout=args.timeout,
                num_predict=args.num_predict,
            ): (judge, record["prompt_id"])
            for judge, record in jobs
        }
        for future in futures:
            judge, prompt_id = futures[future]
            try:
                judgments.append(future.result())
                print(f"ok {judge} {prompt_id}")
            except JudgeError as exc:
                failures.append(str(exc))
                print(f"KO {judge} {prompt_id}: {exc}", file=sys.stderr)

    if failures:
        print(f"{len(failures)} giudizi falliti: nessun file scritto", file=sys.stderr)
        return 1

    judgments.sort(key=lambda item: (item["rater"], item["prompt_id"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in judgments) + "\n",
        encoding="utf-8",
    )
    print(f"scritti {len(judgments)} giudizi in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
