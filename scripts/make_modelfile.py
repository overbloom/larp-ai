"""Genera il Modelfile Ollama da un GGUF, leggendo il system prompt da evals/models.json.

Il system prompt deve essere quello usato in training: `evals/models.json` è l'unica
fonte, così Modelfile e `training/sft_lora.py` non possono divergere.

    python scripts/make_modelfile.py dist/gguf/model-4b-v6-Q4_K_M.gguf
    ollama create larp-ai:4b-v6 -f Modelfile.larp-ai
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEMPLATE = """FROM {gguf}

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 8192
PARAMETER num_predict -1
PARAMETER repeat_penalty 1.1

SYSTEM \"\"\"{system}\"\"\"
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "Modelfile.larp-ai")
    parser.add_argument("--system-prompt", type=Path, default=ROOT / "evals" / "models.json")
    parser.add_argument(
        "--few-shot",
        type=Path,
        nargs="?",
        const=ROOT / "evals" / "few_shot.txt",
        help="aggiunge esempi al system prompt (default: evals/few_shot.txt)",
    )
    args = parser.parse_args()

    system = json.loads(args.system_prompt.read_text(encoding="utf-8"))["system_prompt"]
    if args.few_shot:
        examples = args.few_shot.read_text(encoding="utf-8").strip()
        system = f"{system}\n\n{examples}"
    gguf = args.gguf.resolve()
    args.out.write_text(TEMPLATE.format(gguf=gguf, system=system), encoding="utf-8")

    print(f"scritto {args.out} ({len(system)} caratteri di system prompt)")
    print(f"FROM {gguf}")


if __name__ == "__main__":
    main()
