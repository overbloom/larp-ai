#!/usr/bin/env bash
# Addestramento QLoRA di un adapter LARP AI e merge nel modello completo.
#
#   scripts/train_sft.sh data/p1/v9/train_full.jsonl larp-sft-1.7b-v9 qwen3-1.7b
#
# Base e iperparametri stanno qui sotto: cambiarli qui, non a mano sulla riga
# di comando, così il run resta riproducibile. Prima di partire: Ollama spento
# (non possono stare sulla GPU insieme) e `ollama ps` vuoto.
set -euo pipefail
# Output non bufferizzato: lanciato in background, il log serve in tempo reale.
export PYTHONUNBUFFERED=1
# Nota: gli OOM con GB liberi ("Process 424 has 17179869184 GiB in use") sono
# uno stato corrotto del driver CUDA sotto WSL, non VRAM finita. Si risolve con
# `wsl --shutdown` prima di rilanciare, non toccando l'allocatore.
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/larp-ai"
cd "$(dirname "$0")/.."
source "$HOME/.venvs/larp-ai/bin/activate"

DATA="${1:?uso: train_sft.sh <train_full.jsonl> <nome-run> [base] [epoche]}"
RUN="${2:?uso: train_sft.sh <train_full.jsonl> <nome-run> [base] [epoche]}"
BASE="${3:-qwen3-1.7b}"
EPOCHS="${4:-1}"

python training/sft_lora.py \
  --data "$DATA" \
  --base "$HOME/models/$BASE" \
  --out "$HOME/models/$RUN" \
  --epochs "$EPOCHS" \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 1e-4 \
  --max-len 1024 \
  --load-in-4bit \
  --merge
