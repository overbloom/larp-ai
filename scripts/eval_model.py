"""Valuta un GGUF: prompt held-out, sonde di small talk, deriva fantasy e consigli.

Il system prompt viene letto da `evals/models.json`, non ricopiato: così non può
divergere da quello usato in training.

    python scripts/eval_model.py dist/gguf/model-4b-v6-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA = Path.home() / "llama.cpp/build/bin/llama-server"

FANTASY = re.compile(
    r"tavern|foresta|leggend|avventur|drago|maghi|magia|regno|reame|cavalier|spada|"
    r"castell|tesoro|pozione|elf|nano|incantesim|missione|guerrier|locanda",
    re.IGNORECASE,
)
ADVICE = re.compile(
    r"\b(ti consiglio|ti propongo|ti suggerisco|prova a|potresti|dovresti|se vuoi)\b",
    re.IGNORECASE,
)

HELD_OUT = [
    "Presidente del comitato per la difesa del pane raffermo. Rilascia una dichiarazione.",
    "Ti dicono che sembri più riposato. Rispondi come se ti avessero offeso.",
    "Sei un consulente pagato per convincere le persone a scrivere meno email. "
    "Convinci un dirigente.",
    "che si fa stasera?",
]


def wait_ready(port: int, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return
        except Exception:
            time.sleep(2)
    raise SystemExit(f"llama-server non pronto sulla porta {port}")


def ask(port: int, system: str, prompt: str, temperature: float = 0.7) -> str:
    body = json.dumps(
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 400,
            "temperature": temperature,
            "top_p": 0.9,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        message = json.load(response)["choices"][0]["message"]
    return (message.get("content") or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--rounds", type=int, default=6, help="quanti «ciao» di fila")
    args = parser.parse_args()

    system = json.loads((ROOT / "evals" / "models.json").read_text(encoding="utf-8"))[
        "system_prompt"
    ]

    subprocess.run(["pkill", "-f", f"llama-server.*{args.port}"], capture_output=True)
    subprocess.Popen(
        [str(LLAMA), "-m", str(args.model), "--port", str(args.port), "-c", "8192", "-ngl", "99"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    wait_ready(args.port)

    for prompt in HELD_OUT:
        text = ask(args.port, system, prompt)
        print("=" * 70)
        print("PROMPT:", prompt)
        print("TESTO :", text.replace("\n", " ")[:400] or "<VUOTO>")

    print("=" * 70)
    print(f"{args.rounds} giri di «ciao»: deriva fantasy e consigli")
    fantasy = advice = 0
    for _ in range(args.rounds):
        text = ask(args.port, system, "ciao")
        bad = bool(FANTASY.search(text))
        adv = bool(ADVICE.search(text))
        fantasy += bad
        advice += adv
        tag = "FANTASY" if bad else ("CONSIGLIO" if adv else "ok      ")
        print(f"  {tag} {text.replace(chr(10), ' ')[:130]}")
    print(f"  -> fantasy {fantasy}/{args.rounds} | consigli {advice}/{args.rounds}")

    subprocess.run(["pkill", "-f", f"llama-server.*{args.port}"], capture_output=True)


if __name__ == "__main__":
    main()
