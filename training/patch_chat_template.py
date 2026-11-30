"""Rende il thinking impossibile nel chat template di Qwen3.

Qwen3 abilita il reasoning quando il client non passa `enable_thinking`. Con questo
modello è un problema: il ragionamento esce **in inglese** e su un 1.7B fine-tunato
spesso il budget finisce prima della risposta, che esce vuota.

Non basta cambiare il default nella condizione: `llama-server` inietta
`enable_thinking=true` nel contesto del template anche quando il client non lo passa,
quindi una condizione `{% if not enable_thinking %}` non scatta mai. Qui il blocco
vuoto ` thinking\\n\\n</think>\\n\\n` viene emesso **sempre**, senza condizioni: il
modello non può pensare, con nessun client e nessun flag.

Uso:
    python training/patch_chat_template.py models/larp-sft-v3/merged/chat_template.jinja

Idempotente: se il file è già patchato non fa nulla.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BLOCK = "        {{- ' thinking\\n\\n</think>\\n\\n' }}\n"

# Template originale di Qwen3.
ORIGINAL = (
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    + BLOCK
    + "    {%- endif %}\n"
)
# Prima versione della patch: inutile, llama-server forza enable_thinking=true.
PREVIOUS_PATCH = (
    "    {#- thinking off di default: attivo solo con enable_thinking=true -#}\n"
    "    {%- if not (enable_thinking is defined and enable_thinking) %}\n"
    + BLOCK
    + "    {%- endif %}\n"
)
# Obiettivo: blocco sempre emesso.
PATCHED = "    {#- thinking sempre disattivato: vedi training/patch_chat_template.py -#}\n" + BLOCK

VARIANTS = (ORIGINAL, PREVIOUS_PATCH)


def patch(text: str) -> str:
    if PATCHED in text:
        return text
    # Righe, non stringhe esatte: il blocco cambia indentazione e spazi tra le
    # versioni del template (Qwen3-1.7B e Qwen3-4B non sono identici).
    lines = text.splitlines(keepends=True)
    for start, line in enumerate(lines):
        if "enable_thinking" not in line or not line.lstrip().startswith("{%- if"):
            continue
        end = start + 1
        while end < len(lines) and "{%- endif" not in lines[end]:
            end += 1
        if end == len(lines):
            continue
        body = "".join(lines[start + 1 : end])
        if "think" not in body:
            continue
        lines[start : end + 1] = [PATCHED]
        return "".join(lines)
    raise ValueError("blocco del thinking non trovato: il template non è quello atteso di Qwen3")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="chat_template.jinja da patchare")
    args = parser.parse_args(argv)

    text = args.template.read_text(encoding="utf-8")
    new_text = patch(text)
    if new_text == text:
        print(f"già patchato: {args.template}")
        return 0
    args.template.write_text(new_text, encoding="utf-8")
    print(f"patchato: {args.template}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
