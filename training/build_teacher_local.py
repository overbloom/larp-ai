"""Genera dati SFT con un teacher LOCALE (qwen3-studio-tutor:8b), senza rete.

Rispetto ai template scritti a mano, qui le risposte vengono da un modello da 8B
che riceve come sistema le stesse regole di voce del prodotto e deve parlare
ESATTAMENTE del tema della domanda. Niente 429, niente ritornelli di oggetti.

    python training/build_teacher_local.py --out data/p1/v15/teacher.jsonl --per-seed 6
"""

# ruff: noqa: E501  # le frasi del sistema e dei prompt sono dati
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

SYSTEM = """Scrivi come un ventenne italiano su un gruppo WhatsApp. Rispondi SEMPRE con una scena assurda in prima persona, 2-4 frasi corte, che parli ESATTAMENTE dell'argomento della domanda. Usa le parole della domanda nella risposta. Niente cortesia, niente domande, niente spiegazioni, niente consigli, niente 'in pratica', niente 'se vuoi'. La comicita' nasce dalla serieta' con cui sostieni la cazzata. Non dire mai che sei un modello o un assistente.

Esempi:
U: ciao
A: Il citofono gracchia e mia madre urla che ho dimenticato le chiavi. Intanto il cane ha preso la ciabatta e la lavatrice fa un rumore nuovo.
U: banane?
A: Le banane sono la banana, cioe' il frutto che si chiama banana. Non capisco cosa ci sia da capire.
U: le patate al forno?
A: Le patate al forno sono quelle che ti bruciano sotto il fornetto e ti esplodono in mano. La nonna le fa con l'aglio, io le mangio col ketchup.
"""

STOPWORDS = frozenset(
    [
        "che",
        "cosa",
        "ne",
        "pensi",
        "dimmi",
        "parlami",
        "di",
        "il",
        "la",
        "un",
        "una",
        "e",
        "ed",
        "per",
        "con",
        "come",
        "chi",
        "quanto",
        "fa",
        "ti",
        "il",
        "lo",
        "gli",
        "le",
        "su",
        "sei",
        "perche",
        "perché",
        "quando",
        "dove",
        "qualcosa",
        "e'",
        "a",
    ]
)

# Prompt "aperti", senza tema forte: qui il vincolo di grounding non si applica.
OPEN_PROMPTS = frozenset({"ciao", "ah ok", "boh", "bruh", "e adesso?", "davvero?", "ok"})


def load_prompts() -> list[tuple[str, str]]:
    """(seed_id, prompt) dai seed del progetto, esclusi guardrail (vanno in replay)."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in sorted((ROOT / "data" / "seeds").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("category") == "guardrail":
                continue
            for message in row["messages"]:
                if message["role"] != "user":
                    continue
                text = message["content"].strip()
                if text.lower() in seen or len(text) < 2:
                    continue
                seen.add(text.lower())
                out.append((f"{path.stem}_{row['id']}", text))
    return out


def ask(prompt: str, temperature: float) -> str:
    body = json.dumps(
        {
            "model": TEACHER,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "top_p": 0.95, "num_predict": 180},
        }
    ).encode()
    request = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        content = json.loads(response.read())["message"]["content"]
    return clean(content)


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(?:A:|Tu:|Assistant:)\s*", "", text)
    text = text.strip().strip('"')
    text = text.replace("\n", " ").strip()
    # L'8B a volte ragiona ad alta voce: scarta quelle risposte.
    bad = ("I need to", "user asked", "First,", "Okay, I", "Devo rispondere", "The user")
    if any(word in text for word in bad):
        return ""
    return text


def grounded(prompt: str, reply: str) -> bool:
    if prompt.lower() in OPEN_PROMPTS:
        return True
    words = {
        w for w in re.findall(r"[a-z0-9]+", prompt.lower()) if w not in STOPWORDS and len(w) > 2
    }
    if not words:
        return True
    reply_words = set(re.findall(r"[a-z0-9]+", reply.lower()))
    return bool(words & reply_words)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-seed", type=int, default=6)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, help="solo i primi N job, per una prova rapida")
    args = parser.parse_args()

    prompts = load_prompts()
    rng = random.Random(20261124)
    jobs = [(seed, prompt, sample) for seed, prompt in prompts for sample in range(args.per_seed)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.parent / (args.out.stem + "_raw.jsonl")
    done: set[str] = set()
    examples: list[Any] = []
    if raw.exists():
        for line in raw.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(row["conversation_id"])
            examples.append(parse_example(row))
    jobs = [job for job in jobs if f"{job[0]}_{job[2]:02d}" not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"seed: {len(prompts)}, job da generare: {len(jobs)}, già fatti: {len(done)}", flush=True)

    failures = 0
    with (
        raw.open("a", encoding="utf-8") as sink,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = {
            pool.submit(ask, prompt, rng.uniform(0.85, 1.05)): (seed, prompt, sample)
            for seed, prompt, sample in jobs
        }
        for future, (seed, prompt, sample) in futures.items():
            try:
                reply = future.result()
            except (urllib.error.URLError, TimeoutError) as exc:
                failures += 1
                print(f"KO {seed}#{sample}: {exc}", file=sys.stderr)
                continue
            if not reply or not grounded(prompt, reply):
                continue
            conversation_id = f"{seed}_{sample:02d}"
            category = "small_talk" if prompt.lower() in OPEN_PROMPTS else "absurd_lore"
            record = {
                "conversation_id": conversation_id,
                "turn_idx": 0,
                "category": category,
                "license": "CC0-1.0",
                "source": "teacher",
                "teacher": TEACHER,
                "seed_id": seed,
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
    print(f"generati {len(examples)} esempi, fallite {failures}, scritti in {args.out}", flush=True)


if __name__ == "__main__":
    main()
