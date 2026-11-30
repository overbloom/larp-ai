"""Verifica: la risposta deve contenere il tema della domanda (grounding)."""

# ruff: noqa: E501  # righe di stampa e liste di stopword: leggibili cosi'
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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
        "e",
        "per",
        "con",
        "come",
        "chi",
        "quanto",
        "fa",
        "ti",
    ]
)

PROMPTS = (
    "ciao",
    "bro..",
    "cosa!??!?",
    "bro non te l'ho chiesto",
    "che cazzo stai dicendo",
    "le torri gemelle?",
    "epstein?",
    "1+1",
    "quanto fa 1+1",
    "cosa ne pensi di brawl stars?",
    "le patate al forno?",
    "parlami della lavatrice",
    "dimmi qualcosa sul treno",
    "cosa fai con il computer?",
)


def tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in STOPWORDS and len(w) > 1 or w.isdigit()
    }


def ask(prompt: str, model: str) -> str:
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False}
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
    parser.add_argument("--model", default="larp-ai:1.7b-v14-test")
    args = parser.parse_args()
    for prompt in PROMPTS:
        reply = ask(prompt, args.model)
        shared = tokens(prompt) & tokens(reply)
        print("=" * 70)
        print("U:", prompt)
        print("A:", reply.replace("\n", " / "))
        print("ancoraggi:", sorted(shared) or "NESSUNO")


if __name__ == "__main__":
    main()
