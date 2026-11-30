"""Chat da terminale contro Ollama, con il filtro sulle tragedie davanti al modello.

    python -m larp_ai chat --model larp-ai:1.7b-v11

Il filtro (`larp_ai.guard`) esiste solo qui: con `ollama run` non c'e' nessun
gancio sull'input, quindi quella garanzia non c'e'.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

from larp_ai.guard import screen

DEFAULT_MODEL = "larp-ai:1.7b-v11"
DEFAULT_ENDPOINT = "http://127.0.0.1:11434"


def ask(
    messages: list[dict[str, str]],
    *,
    model: str,
    endpoint: str,
    temperature: float,
) -> str:
    """Un giro di chat contro l'API di Ollama, senza streaming."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "top_p": 0.9, "num_ctx": 8192},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return (payload.get("message") or {}).get("content", "").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat LARP con filtro sulle tragedie.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--system",
        help="system prompt alternativo (di default quello del Modelfile)",
    )
    args = parser.parse_args(argv)

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print(f"LARP AI - {args.model} | /reset ricomincia, /exit esce")
    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            return 0
        if prompt == "/reset":
            messages = [message for message in messages if message["role"] == "system"]
            print("(reset)")
            continue

        # Il prompt bloccato non entra nella cronologia: il modello non deve
        # imparare il tema dal contesto.
        blocked = screen(prompt)
        if blocked is not None:
            print(blocked)
            continue

        messages.append({"role": "user", "content": prompt})
        try:
            reply = ask(
                messages,
                model=args.model,
                endpoint=args.endpoint,
                temperature=args.temperature,
            )
        except (urllib.error.URLError, TimeoutError) as exc:
            messages.pop()
            print(f"(ollama non risponde su {args.endpoint}: {exc})", file=sys.stderr)
            continue
        print(reply or "<VUOTO>")
        messages.append({"role": "assistant", "content": reply})
