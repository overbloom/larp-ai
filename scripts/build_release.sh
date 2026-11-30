#!/usr/bin/env bash
# Assembla la cartella di release e crea il modello Ollama.
#
#   bash scripts/build_release.sh ~/models/larp-sft-1.7b-v9 dist/gguf/larp-1.7b-v9-Q4_K_M.gguf larp-ai:1.7b-v9
set -euo pipefail
cd "$(dirname "$0")/.."

# Usa il venv del progetto se c'è: serve solo per lo script Python, ma così
# il comando è lo stesso in locale e in CI.
if [ -f "$HOME/.venvs/larp-ai/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.venvs/larp-ai/bin/activate"
fi

ADAPTER=${1:?serve la cartella dell adapter}
GGUF=${2:?serve il file GGUF}
TAG=${3:-larp-ai:1.7b-v9}
OUT=dist/hf-upload

for f in adapter_model.safetensors adapter_config.json; do
  [ -f "$ADAPTER/$f" ] || { echo "manca $ADAPTER/$f"; exit 1; }
  cp "$ADAPTER/$f" "$OUT/$f"
done
[ -f "$GGUF" ] || { echo "manca $GGUF"; exit 1; }

python scripts/make_modelfile.py "$GGUF" --out dist/Modelfile.larp-ai --few-shot

# ollama è un binario Windows: da WSL non è nel PATH. Se c'è, crea il modello;
# altrimenti stampa il comando da lanciare da PowerShell.
if command -v ollama > /dev/null 2>&1; then
  ollama create "$TAG" -f dist/Modelfile.larp-ai
else
  echo "ollama non è nel PATH di WSL: lancia da PowerShell"
  echo "  ollama create $TAG -f dist\\Modelfile.larp-ai"
fi

echo
echo "release pronta in $OUT"
ls -la "$OUT" | sed -n '2,20p'
echo
echo "prova: ollama run $TAG"
