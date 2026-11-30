"""Genera nuovi seed (solo primo turno) con il teacher, e li veste a 3 battute.

Uso (da Windows, Ollama su localhost):

    python training/gen_seeds.py --per-category 12 --out data/seeds/v2.jsonl

I seed esistenti fanno da esempio; le battute di rimando vengono da un pool
scritto a mano per categoria, ruotato in modo deterministico. Così l'unica cosa
generata dal teacher è la situazione iniziale, che è la parte che conta per la
varietà.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE_SEEDS = ROOT / "data" / "seeds" / "v1.jsonl"
OUT = ROOT / "data" / "seeds" / "v2.jsonl"

PUSHBACKS: dict[str, tuple[str, ...]] = {
    "shitposting_comeback": (
        "Guarda che non c'è niente di strano, è una cosa normalissima.",
        "E allora perché lo fai solo quando ci sono io?",
        "Non mi convince, mi sembra una scusa.",
        "Va bene, ma io non ho tempo per queste cose.",
        "Quindi secondo te il problema sono io?",
        "Fammi capire meglio, perché non ci sto dietro.",
    ),
    "absurd_lore": (
        "E perché succede solo a me?",
        "Chi lo decide, esattamente?",
        "Hai una fonte o te lo sei inventato?",
        "Mio cugino dice il contrario.",
        "E se provo a evitarlo, peggiora?",
        "Mi sembra una spiegazione un po' comoda.",
    ),
    "roleplay_multiturn": (
        "Senta, io ho pagato e ho diritto a una risposta.",
        "Guardi che se non risolve chiamo chi di dovere.",
        "Ma è sicuro di quello che sta dicendo?",
        "Non può liquidarmi così, mi spieghi meglio.",
        "Le sto chiedendo una cosa semplice.",
        "E adesso cosa devo fare, secondo lei?",
    ),
    "pseudo_academic": (
        "Qual è il campione esatto e come è stato selezionato?",
        "E come ha controllato le variabili confondenti?",
        "Su quali dati si basa questa affermazione?",
        "Il metodo regge anche su scala più piccola?",
        "Chi ha finanziato la ricerca?",
        "E la validazione esterna? È stata fatta?",
    ),
    "contradiction": (
        "Quindi in pratica cosa dovrei fare?",
        "Ma le due cose non si contraddicono?",
        "E se provassi la strada opposta?",
        "Mia madre la pensa al contrario.",
        "Mi serve una risposta, non un proverbio.",
        "E se nessuna delle due fosse vera?",
    ),
    "register_shift": (
        "Bello, ma la sostanza qual è?",
        "Puoi dirlo in modo che si capisca?",
        "E quindi? Cosa devo fare io?",
        "Mi sembra un modo complicato per dire poco.",
        "Rifallo senza giri di parole.",
        "Ok, ma la domanda era un'altra.",
    ),
}


def _normalise(text: str) -> str:
    return re.sub(r"[^a-zàèéìòù]+", " ", text.lower()).strip()


def _ollama(endpoint: str, teacher: str, messages: list[dict[str, str]], timeout: float) -> str:
    body = json.dumps(
        {
            "model": teacher,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 1.0, "top_p": 0.95, "num_predict": 2400},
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
    return content


def parse_prompts(payload: Any, expected: int) -> list[str]:
    prompts = payload.get("prompts") if isinstance(payload, dict) else None
    if not isinstance(prompts, list):
        raise ValueError("campo 'prompts' assente")
    out = []
    for item in prompts:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if 15 <= len(text) <= 220 and "json" not in text.lower():
            out.append(text)
    if len(out) < expected:
        raise ValueError(f"attesi {expected} prompt validi, ricevuti {len(out)}")
    return out[:expected]


def existing_per_category(path: Path) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped.setdefault(row["category"], []).append(row["messages"][0]["content"])
    return grouped


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", default="gpt-oss:120b-cloud")
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument("--base-seeds", type=Path, default=BASE_SEEDS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-category", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    grouped = existing_per_category(args.base_seeds)
    seeds: list[dict[str, Any]] = []
    known = {_normalise(text) for texts in grouped.values() for text in texts}

    for category, examples in grouped.items():
        sample = "\n".join(f"- {text}" for text in examples[:6])
        messages = [
            {
                "role": "system",
                "content": (
                    "Generi situazioni per un generatore di scene comiche italiane. "
                    "Ogni situazione è una sola frase che assegna un ruolo assurdo e una "
                    "richiesta esplicita di rispondere. Scrivi in italiano colloquiale, "
                    "niente elenchi, niente spiegazioni. Rispondi solo con JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Categoria: {category}\nEsempi già usati:\n{sample}\n\n"
                    f"Scrivi {args.per_category} situazioni NUOVE per la stessa categoria, "
                    f'diverse da questi esempi e fra loro. Rispondi con {{"prompts": [...]}}.'
                ),
            },
        ]
        raw = _ollama(args.endpoint, args.teacher, messages, args.timeout)
        prompts: list[str] = []
        for attempt in range(3):
            try:
                prompts = parse_prompts(json.loads(raw), args.per_category)
                break
            except (json.JSONDecodeError, ValueError) as exc:
                print(f"{category}: tentativo {attempt + 1} fallito ({exc})", file=sys.stderr)
                raw = _ollama(args.endpoint, args.teacher, messages, args.timeout)
        if not prompts:
            print(f"{category}: saltata, il teacher non produce JSON valido", file=sys.stderr)
            continue

        pool = PUSHBACKS[category]
        for index, prompt in enumerate(prompts):
            key = _normalise(prompt)
            if key in known:
                continue
            known.add(key)
            turns = [prompt] + [pool[(index + offset) % len(pool)] for offset in range(2)]
            seeds.append(
                {
                    "id": f"seed_v2_{category[:4]}_{len(seeds) + 1:03d}",
                    "category": category,
                    "difficulty": "medium",
                    "messages": [{"role": "user", "content": text} for text in turns],
                }
            )
        print(f"{category}: {len(prompts)} nuovi", flush=True)

    base = [
        json.loads(line)
        for line in args.base_seeds.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = base + seeds
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise SystemExit("id duplicati")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"scritti {len(rows)} seed in {args.out} ({len(seeds)} nuovi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
