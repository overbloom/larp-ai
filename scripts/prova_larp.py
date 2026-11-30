"""Verifica che la risposta sia una scena, non una spiegazione."""

from __future__ import annotations

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPTS = (
    "qual'è il brawler più forte del gioco?",
    "bro su brawl stars...",
    "le patate al forno?",
    "1+1?",
    "quanta aura che hai",
    "sai volare?",
    "cosa ne pensi del mondo?",
    "ciao",
)


def ask(prompt: str) -> str:
    body = json.dumps(
        {
            "model": "larp-ai:1.7b-final",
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


for prompt in PROMPTS:
    print("=" * 70)
    print("U:", prompt)
    print("A:", ask(prompt).replace("\n", " / "))
