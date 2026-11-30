# Dataset v1 multi-turno — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rigenerare il dataset del pilot con scene a 2-3 battute e hint di lunghezza coerenti con la categoria, poi riaddestrare e rifare il GGUF.

**Architecture:** I seed diventano conversazioni (solo turni `user`); il teacher genera tutte le repliche in una chiamata JSON; ogni replica diventa un esempio SFT con contesto crescente. `dataset.py` e `sft_lora.py` non cambiano: lo schema è già multi-turno e il masking già addestra solo l'ultimo turno assistant.

**Tech Stack:** Python 3.12, Ollama `/api/chat` (`gpt-oss:120b-cloud`), pytest, QLoRA su `Qwen/Qwen3-1.7B`.

**Spec:** design approvato in chat il 2026-11-08 (3 approcci, scelto A). Nessun documento separato.

## Global Constraints

- Teacher: `gpt-oss:120b-cloud` (Apache-2.0), licenza dataset `CC0-1.0`.
- Seed **disgiunti** dai prompt P0 (`evals/prompts/v0`).
- Nessuna modifica a `src/larp_ai/dataset.py` né a `training/sft_lora.py`.
- Categorie invariate, 8 seed per categoria, id `seed_001`…`seed_048`.
- `pytest` + `ruff check` + `ruff format --check` verdi prima di ogni commit.

## Review Focus

- JSON del teacher con meno repliche dei turni utente → l'esempio va scartato, non troncato in silenzio.
- Replica vuota o solo spazi dentro l'array → stesso trattamento.
- Seed con un solo turno utente (retrocompatibilità con v0) → deve continuare a funzionare.
- Categoria fuori da `LENGTH_BOUNDS` → errore esplicito, non `KeyError`.
- Conversazione con 3 turni in cui il primo esempio ha `turn_idx` sbagliato → i `conversation_id` devono restare unici.

---

### Task 1: Seed v1 multi-turno

**Files:**
- Create: `data/seeds/v1.jsonl`

**Interfaces:**
- Consumes: niente.
- Produces: 48 righe JSON `{"id", "category", "difficulty", "messages"}` con `messages` di 2-3 turni `{"role": "user", "content"}`; stessi id/categorie di `v0.jsonl`.

- [ ] **Step 1: Scrivere i 48 seed**

Per ogni seed di `v0.jsonl`: il primo turno resta, si aggiungono 1-2 repliche dell'interlocutore che insistono, contraddicono o escalano (non domande generiche: contestano ciò che il personaggio ha appena fatto).

- [ ] **Step 2: Validare forma e distribuzione**

```bash
python -c "import json,io,collections;ls=[json.loads(l) for l in io.open('data/seeds/v1.jsonl',encoding='utf-8')];print(len(ls), collections.Counter(s['category'] for s in ls));print(collections.Counter(len(s['messages']) for s in ls))"
```

Atteso: 48, 8 per categoria, turni ∈ {2,3}.

- [ ] **Step 3: Commit**

```bash
git add data/seeds/v1.jsonl
git commit -m "data(p2): seed v1 con scene a 2-3 battute"
```

---

### Task 2: `build_sft.py` con hint per categoria e repliche multiple

**Files:**
- Modify: `training/build_sft.py`
- Test: `tests/test_build_sft.py`

**Interfaces:**
- Consumes: `larp_ai.dataset.parse_example`, `Example`.
- Produces:
  - `length_hint_for(category: str) -> str` — legge `LENGTH_BOUNDS`; `KeyError` → `ValueError`.
  - `parse_replies(payload: dict) -> list[str]` — estrae `payload["replies"]`, solleva `ValueError` se assente, vuoto o con elementi non-stringa/vuoti.
  - `build_examples(seed: dict, replies: list[str], *, teacher: str, license: str) -> list[Example]` — un `Example` per replica, `turn_idx` = indice della replica, `conversation_id` = `f"{seed['id']}_{index:02d}"`.

- [ ] **Step 1: Scrivere i test che falliscono**

```python
def test_length_hint_follows_category():
    assert length_hint_for("pseudo_academic") == LENGTH_HINTS["long"]
    assert length_hint_for("shitposting_comeback") == LENGTH_HINTS["short"]


def test_length_hint_rejects_unknown_category():
    with pytest.raises(ValueError):
        length_hint_for("categoria_inventata")


def test_parse_replies_rejects_missing_or_short():
    with pytest.raises(ValueError):
        parse_replies({})
    with pytest.raises(ValueError):
        parse_replies({"replies": ["ok", "  "]})


def test_build_examples_one_per_reply_with_growing_context():
    seed = {
        "id": "seed_001",
        "category": "absurd_lore",
        "messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
    }
    examples = build_examples(seed, ["r1", "r2"], teacher="t", license="CC0-1.0")
    assert [e.turn_idx for e in examples] == [0, 1]
    assert examples[1].messages[-1]["content"] == "r2"
    assert [m["role"] for m in examples[1].messages] == ["user", "assistant", "user", "assistant"]


def test_parse_replies_keeps_single_turn_seed_working():
    seed = {
        "id": "seed_002",
        "category": "contradiction",
        "messages": [{"role": "user", "content": "x"}],
    }
    assert len(build_examples(seed, ["solo"], teacher="t", license="CC0-1.0")) == 1
```

- [ ] **Step 2: Eseguire i test e vederli fallire**

Run: `uv run pytest tests/test_build_sft.py -v`
Expected: FAIL (`ImportError`/`NameError` su `length_hint_for`).

- [ ] **Step 3: Implementare**

- `LENGTH_HINTS` diventa un dict `{"short": "Rispondi in una o due frasi, secca.", "medium": "Rispondi in 2-4 frasi.", "long": "Rispondi in 3-6 frasi, senza elenchi."}`.
- `length_hint_for`: `low, high = LENGTH_BOUNDS[category]`; `high <= 80` → short, `low >= 40` → long, altrimenti medium.
- `generate()`: aggiunge `"format": "json"` e chiede nel system prompt un oggetto `{"replies": [...]}` con una voce per ogni turno utente, `num_predict` 900; ritorna `parse_replies(payload)`.
- `main()`: usa `--seeds data/seeds/v1.jsonl` come default, `--per-seed 6`, e `build_examples` per ogni risposta; `raw.jsonl`/`train.jsonl`/`rejected.jsonl` restano invariati come formato.

- [ ] **Step 4: Eseguire i test e vederli passare**

Run: `uv run pytest tests/test_build_sft.py -v`
Expected: PASS (5 test).

- [ ] **Step 5: Commit**

```bash
git add training/build_sft.py tests/test_build_sft.py
git commit -m "feat(p2): generazione multi-turno con hint di lunghezza per categoria"
```

---

### Task 3: Rigenerare il dataset

**Files:**
- Modify (generati): `data/p1/pilot/{raw,train,rejected}.jsonl`

**Interfaces:**
- Consumes: `training/build_sft.py` di Task 2, seed di Task 1.
- Produces: dataset con ≥ 500 esempi accettati, scarti `too_short` < 5%.

- [ ] **Step 1: Generare**

```bash
python training/build_sft.py --per-seed 6 --workers 4
```

- [ ] **Step 2: Controllare i numeri**

```bash
python -c "import json,io,collections;rs=[json.loads(l) for l in io.open('data/p1/pilot/rejected.jsonl',encoding='utf-8')];print(collections.Counter(w for r in rs for w in r['why']))"
```

Atteso: `too_short` quasi assente; se > 10% fermarsi e riportare.

- [ ] **Step 3: Commit**

```bash
git add data/p1/pilot
git commit -m "data(p2): dataset v1 multi-turno"
```

---

### Task 4: Riaddestrare, GGUF, documenti

**Files:**
- Modify: `docs/model-card.md`, `README.md`, `NOTES.md` (non versionato)

- [ ] **Step 1: Training 3 epoche**

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python training/sft_lora.py --data data/p1/pilot/train.jsonl --out ~/models/larp-sft-v1 \
  --epochs 3 --batch-size 2 --grad-accum 4 --max-len 384 --load-in-4bit --merge
```

- [ ] **Step 2: GGUF**

```bash
bash training/make_gguf.sh ~/models/larp-sft-v1/merged dist/gguf
```

Atteso: smoke con risposta non vuota.

- [ ] **Step 3: Confronto onesto v0 vs v1**

Stessi 3 prompt per entrambi i GGUF; riportare le risposte nella model card, anche se v1 è peggio.

- [ ] **Step 4: Commit**

```bash
git add docs/model-card.md README.md
git commit -m "docs(p2): modello v1 multi-turno, confronto con il pilot v0"
```
