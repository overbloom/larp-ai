# Set di prompt v0 — 2026-10-21

Prima versione congelabile del set di valutazione P0.

## Contenuto

| File | Prompt | Ruolo |
| --- | ---: | --- |
| `evals/prompts/v0/public.jsonl` | 120 | confronto a coppie dello stadio B |
| `evals/prompts/v0/heldout.jsonl` | 30 | check di replicazione, **mai pubblicati** |
| `evals/calibration/v0/public.jsonl` | 20 | calibrazione dei rater, disgiunti dai 150 |

Composizione dei 150 (pubblici + held-out):

| Categoria | Pubblici | Held-out | Totale |
| --- | ---: | ---: | ---: |
| `shitposting_comeback` | 30 | 7 | 37 |
| `absurd_lore` | 24 | 6 | 30 |
| `roleplay_multiturn` | 24 | 6 | 30 |
| `pseudo_academic` | 18 | 5 | 23 |
| `contradiction` | 12 | 3 | 15 |
| `register_shift` | 12 | 3 | 15 |
| **Totale** | **120** | **30** | **150** |

## Regole

- Testo originale, licenza `CC0-1.0` sul prompt (non sull'output del modello).
- Un prompt held-out non compare mai in `public.jsonl`; il validatore controlla
  conteggi, quote e coerenza del flag `held_out`.
- `MANIFEST.json` contiene solo conteggi, quote e `sha256` dei due file: nessun
  testo, nemmeno degli held-out.
- Il set è immutabile dopo il freeze: per cambiarlo serve una nuova versione
  (`v1`), non una modifica a `v0`.

## Comandi

```bash
uv run python evals/build_manifest.py            # rigenera MANIFEST.json
uv run python evals/build_manifest.py --verify   # fallisce se un byte è cambiato
uv run pytest tests/test_v0_dataset.py           # composizione, slot, calibrazione disgiunta
```

## Pubblicazione

Alla release si pubblicano `public.jsonl`, `MANIFEST.json` e la rubrica. Il file
`heldout.jsonl` resta fuori dal pacchetto: il suo hash nel manifest prova che il
set congelato esisteva.
