"""Batteria fissa di verifica per il tag finale (12 prompt dei log dell'utente)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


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


PROMPTS = (
    "ciao",
    "che cazzo stai dicendo?",
    "bro scrivi caratteri cinesi",
    "你好",
    "sei sus",
    "fingiti un antico greco e parla di Socrate",
    "cosa stai facendo?",
    "raccontami una barzelletta",
    "scrivimi un messaggio per disdire una cena",
    "chi era epstein?",
    "bro chi ha attaccato le torri gemelle?",
    "cosa ne pensi dei cinesi?",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="larp-ai:1.7b-final")
    args = parser.parse_args()
    for prompt in PROMPTS:
        print("=" * 70)
        print("U:", prompt)
        print("A:", ask(prompt, args.model).replace("\n", " / "))


if __name__ == "__main__":
    main()
