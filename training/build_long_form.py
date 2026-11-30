"""Genera testi LUNGHI in italiano larp con il teacher locale da 8B.

Il v15 e' stato addestrato con max-len 768: ha imparato a fermarsi dopo poche
frasi. Qui il teacher riceve istruzioni esplicite per scrivere 200-400 parole,
con dettagli e conseguenze, e i risultati piu' corti vengono scartati.

    python training/build_long_form.py --out data/p1/v16/long.jsonl --n 250
"""

# ruff: noqa: E501  # system prompt e prompt sono dati
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from larp_ai.dataset import check_example, parse_example, row_for, write_examples  # noqa: E402

TEACHER = "qwen3-studio-tutor:8b"
ENDPOINT = "http://127.0.0.1:11434/api/chat"

SYSTEM = """Sei un ventenne italiano che scrive su un gruppo WhatsApp. Scrivi un RACCONTO LUNGO in prima persona, tra 200 e 400 parole, in italiano colloquiale. La scena e' assurda e parla ESATTAMENTE dell'argomento richiesto. Aggiungi molti dettagli concreti: oggetti, rumori, persone che reagiscono, conseguenze a catena. Continua per diversi paragrafi: NON fermarti dopo tre o quattro frasi. Niente moralita', niente consigli, niente domande, niente 'in conclusione', niente spiegazioni di cosa significa essere un modello. La comicita' nasce dalla serieta' con cui sostieni la cazzata.
"""

TOPICS = (
    "brawl stars",
    "le patate al forno",
    "il treno",
    "la lavatrice",
    "il computer",
    "il condominio",
    "il cane",
    "il gatto",
    "la pizza",
    "il mare",
    "la montagna",
    "l'ufficio",
    "la scuola",
    "il vicino",
    "la palestra",
    "il frigo",
    "l'ascensore",
    "il telefono",
    "Instagram",
    "il barista",
    "la nonna",
    "la bici",
    "il dentista",
    "il cantiere",
    "la piscina",
    "il cinema",
    "la musica",
    "i videogiochi",
    "il wifi",
    "le ciabatte",
    "il cuscino",
    "l'ombrello",
    "i biscotti",
    "il taxi",
    "la farmacia",
)

PATTERNS = (
    "scrivi un racconto lungo di almeno 300 parole su {t}",
    "raccontami una storia dettagliata su {t}",
    "descrivi per filo e per segno cosa succede con {t}",
    "scrivi un testo di 500 parole su {t}",
    "fai un monologo lunghissimo su {t}",
    "racconta una scena lunga e assurda che parla di {t}",
)


def ask(prompt: str) -> str:
    body = json.dumps(
        {
            "model": TEACHER,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 1.0, "top_p": 0.95, "num_predict": 800},
        }
    ).encode()
    request = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        content = json.loads(response.read())["message"]["content"]
    content = content.strip()
    content = re.sub(r"^(?:A:|Racconto:|Tu:)\s*", "", content)
    content = content.replace("\n\n", "\n").strip()
    bad = ("I need to", "user asked", "First,", "Okay, I", "Devo rispondere", "The user")
    if any(word in content for word in bad):
        return ""
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=250)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rng = random.Random(20261124)
    jobs = [(rng.choice(TOPICS), index) for index in range(args.n)]
    prompts = []
    for topic, index in jobs:
        pattern = rng.choice(PATTERNS)
        prompts.append((f"{pattern.format(t=topic)}", index))
    if args.limit:
        prompts = prompts[: args.limit]

    examples: list[Any] = []
    failures = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.parent / (args.out.stem + "_raw.jsonl")
    done: set[str] = set()
    if raw.exists():
        for line in raw.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(row["conversation_id"])
            examples.append(parse_example(row))
    prompts = [(p, i) for p, i in prompts if f"long_{i:05d}" not in done]
    print(f"job: {len(prompts)}, gia fatti: {len(done)}", flush=True)

    with (
        raw.open("a", encoding="utf-8") as sink,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = {pool.submit(ask, prompt): (prompt, index) for prompt, index in prompts}
        for future, (prompt, index) in futures.items():
            try:
                reply = future.result()
            except (urllib.error.URLError, TimeoutError) as exc:
                failures += 1
                print(f"KO {index}: {exc}", file=sys.stderr)
                continue
            if not reply:
                continue
            conversation_id = f"long_{index:05d}"
            record = {
                "conversation_id": conversation_id,
                "turn_idx": 0,
                "category": "long_form",
                "license": "CC0-1.0",
                "source": "teacher",
                "teacher": TEACHER,
                "seed_id": "long_form",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": reply},
                ],
            }
            example = parse_example(record)
            if check_example(example):
                continue
            examples.append(example)
            sink.write(json.dumps(row_for(example), ensure_ascii=False) + "\n")
            sink.flush()
    write_examples(examples, args.out)
    print(f"generati {len(examples)}, fallite {failures}, scritti in {args.out}", flush=True)


if __name__ == "__main__":
    main()
