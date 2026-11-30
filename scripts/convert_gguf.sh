#!/usr/bin/env bash
# Converte un checkpoint merged in GGUF Q4_K_M.
#
#   bash scripts/convert_gguf.sh ~/models/larp-sft-4b-v7 larp-4b-v7
#
# La conversione va su disco, non in /dev/shm: il f16 del 4B pesa ~8 GB e la VM
# ha 14 GB di RAM, quindi /dev/shm si ferma a 7 GB.
set -euo pipefail
cd "$(dirname "$0")/.."

MERGED=${1:?serve la cartella merged}
NAME=${2:?serve il nome del modello, es. larp-4b-v7}

export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/larp-ai"
if [ -f "$HOME/.venvs/larp-ai/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.venvs/larp-ai/bin/activate"
fi

LLAMA=${LLAMA_CPP:-$HOME/llama.cpp}
SCRATCH="$HOME/models/gguf/$NAME"
DIST=dist/gguf
mkdir -p "$SCRATCH" "$DIST"

chunked_copy() {
  local src=$1 dst=$2 size blocks i
  size=$(stat -c %s "$src")
  blocks=$(( (size + 67108863) / 67108864 ))
  : > "$dst"
  for ((i = 0; i < blocks; i++)); do
    dd if="$src" of="$dst" bs=64M skip=$i seek=$i count=1 conv=fsync status=none
  done
  echo "$(stat -c %s "$dst") byte copiati in $dst"
}

[ -f "$MERGED/config.json" ] || { echo "manca $MERGED/config.json"; exit 1; }

python training/patch_chat_template.py "$MERGED/chat_template.jinja"

python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" \
  --outfile "$SCRATCH/$NAME-f16.gguf" --outtype f16
[ -s "$SCRATCH/$NAME-f16.gguf" ] || { echo "conversione f16 fallita"; exit 1; }
echo "f16 pronto: $(stat -c %s "$SCRATCH/$NAME-f16.gguf")"

"$LLAMA/build/bin/llama-quantize" \
  "$SCRATCH/$NAME-f16.gguf" "$SCRATCH/$NAME-Q4_K_M.gguf" Q4_K_M
[ -s "$SCRATCH/$NAME-Q4_K_M.gguf" ] || { echo "quantizzazione fallita"; exit 1; }
echo "q4 pronto: $(stat -c %s "$SCRATCH/$NAME-Q4_K_M.gguf")"
rm -f "$SCRATCH/$NAME-f16.gguf"

chunked_copy "$SCRATCH/$NAME-Q4_K_M.gguf" "$DIST/$NAME-Q4_K_M.gguf"
echo CONVERSIONE-OK
