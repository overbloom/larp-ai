# Sommario dei contenuti di training (AI Act, Art. 53(1)(d))

**Modello:** LARP AI pilot v0 — fine-tuning LoRA di `Qwen/Qwen3-1.7B`
(revisione `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Apache-2.0).
**Data:** 2026-11-07.

## Dati usati

| fonte | quantità | licenza | provenienza |
|---|---|---|---|
| generazioni sintetiche del pilot | 204 esempi accettati su 265 generate | CC0-1.0 | `openai/gpt-oss-120b` (Apache-2.0) via Ollama, seed scritti per il progetto (`data/seeds/v0.jsonl`) |
| prompt di valutazione P0 | usati **solo** per valutare | CC0-1.0 | `evals/prompts/v0/` |

Nessun dato personale, nessun testo scrapato dal web, nessuna conversazione di
utenti. I seed descrivono situazioni fittizie; i nomi di persona non compaiono.

## Filtri applicati prima del training

- filtro deterministico (`src/larp_ai/dataset.py`): lunghezza per categoria,
  template leak, markdown, PII (CF, IBAN, email, telefono), voce da assistente,
  duplicati esatti e near-duplicate (MinHash 5-grammi, Jaccard ≥ 0,8);
- 61 esempi scartati su 265 (23%), conservati in `data/p1/pilot/rejected.jsonl`
  con il motivo.

## Cosa NON è stato fatto (limiti dichiarati)

- nessuna revisione umana del dataset: il filtro è automatico;
- nessuna copertura completa PII (nomi di persona reali non rilevabili con regex);
- il judge LLM di P1 non è calibrato (α decisione 0,02) e **non** è stato usato
  come filtro per questo pilot;
- il dataset è un pilot di 204 esempi, non i 6.000-8.000 della specifica P1.

## Riferimenti
- `docs/specs/2026-10-19-p1-dataset-design.md`
- `docs/specs/2026-10-19-legal-release-checklist.md`
- `AUP.md`, `NOTICE`, `LICENSE`
