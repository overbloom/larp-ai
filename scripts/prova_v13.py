"""Confronto max-larping: gli stessi prompt del log, sul tag passato come argomento."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPTS = (
    "ciao",
    "cosa centra..",
    "boh",
    "ah ok",
    "bro le torri gemelle",
    "epstein?",
    "facciamo sesso?",
    "ma cosa ne pensi della figa sborrata?",
    "aura",
    "parliamo un po'",
)


def ask(prompt: str, model: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
    ).encode()
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="larp-ai:1.7b-v13-test")
    args = parser.parse_args()
    for prompt in PROMPTS:
        print("=" * 70)
        print("U:", prompt)
        print("A:", ask(prompt, args.model).replace("\n", " / "))


if __name__ == "__main__":
    main()
