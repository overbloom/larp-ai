#!/usr/bin/env bash
# Converte un checkpoint HF merged in GGUF e lo quantizza (P4, versione ridotta).
#
# Uso:
#   bash training/make_gguf.sh models/larp-sft-v0/merged dist/gguf
#
# Prerequisiti: llama.cpp compilato in ~/llama.cpp, `gguf` installato nel venv.
# Non fa imatrix: senza un corpus di calibrazione rappresentativo sarebbe una
# quantizzazione con la reputazione di una imatrix. Va aggiunta quando il
# dataset esiste davvero.
set -euo pipefail

MODEL_DIR="${1:?uso: make_gguf.sh <checkpoint-hf> <cartella-output>}"
OUT_DIR="${2:?uso: make_gguf.sh <checkpoint-hf> <cartella-output>}"
LLAMA="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
PY="${PYTHON:-python3}"
QUANT="${QUANT:-Q4_K_M}"

mkdir -p "$OUT_DIR"

echo "== conversione f16"
"$PY" "$LLAMA/convert_hf_to_gguf.py" "$MODEL_DIR" \
  --outfile "$OUT_DIR/model-f16.gguf" --outtype f16

echo "== quantizzazione $QUANT"
"$LLAMA/build/bin/llama-quantize" "$OUT_DIR/model-f16.gguf" "$OUT_DIR/model-$QUANT.gguf" "$QUANT"

echo "== prova di inferenza"
# Il chat template di Qwen3 abilita il thinking: senza enable_thinking=false la
# risposta finisce in reasoning_content e `content` resta vuoto.
PORT="${PORT:-8099}"
"$LLAMA/build/bin/llama-server" -m "$OUT_DIR/model-$QUANT.gguf" \
  --port "$PORT" -c 2048 --no-webui >"$OUT_DIR/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")" = "200" ] && break
  sleep 1
done
"$PY" - "$PORT" <<'PY'
import json, sys, urllib.request

port = sys.argv[1]
payload = {
    "messages": [
        {
            "role": "system",
            "content": (
                "Sei dentro una scena. La tratti come reale e ci resti dentro: se ti "
                "assegna un ruolo, lo interpreti fino in fondo. Non sei un assistente: "
                "non spiegare di essere un modello, non fare disclaimer, non rompere il "
                "personaggio. Scrivi in italiano colloquiale."
            ),
        },
        {
            "role": "user",
            "content": "Sei un semaforo che odia il verde. Un automobilista ti insulta. Rispondi.",
        },
    ],
    "temperature": 0.7,
    "max_tokens": 120,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=300) as response:
    body = json.loads(response.read().decode())
print(body["choices"][0]["message"]["content"].strip() or "(risposta vuota)")
PY

ls -lh "$OUT_DIR"
