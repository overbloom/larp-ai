"""Solo merge: base fp32 + adapter -> cartella merged PRONTA per la conversione GGUF.

Serve quando il training e' finito ma il merge e' morto (restart del server, WSL
che si spegne): evita di rifare 266 passi solo per riscrivere i pesi.

    python training/merge_adapter.py \
        --base ~/models/qwen3-1.7b \
        --adapter ~/models/larp-sft-1.7b-v13 \
        --out ~/models/larp-sft-1.7b-v13/merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # bf16: dimezza IO e RAM rispetto a fp32. Su questa VM i processi pesanti
    # vengono uccisi dopo pochi secondi, quindi il tempo conta piu' della precisione.
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()

    zeroed = [
        name
        for name, tensor in model.state_dict().items()
        if tensor.is_floating_point() and tensor.numel() and not bool(tensor.any())
    ]
    if zeroed:
        raise SystemExit(f"merge con tensori azzerati: {zeroed[:3]}")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    print(f"merged pronto in {args.out}", flush=True)


if __name__ == "__main__":
    main()
