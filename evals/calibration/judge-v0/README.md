# Calibrazione del judge P1 (v0)

Set di 100 esempi e due passate di giudizio per misurare se la rubrica del judge
di §4.2 è riproducibile. **Le etichette sono prodotte da modelli, non da umani**:
l'α misura l'accordo fra due giudici modello, non l'accordo con una persona.

## File

| file | cos'è | chi lo produce |
|---|---|---|
| `examples.jsonl` | 100 esempi: 40 transcript dei finalisti P0 + 60 generazioni `qwen3:8b` | `evals/build_judge_calibration.py` |
| `verdicts-<giudice>.jsonl` | punteggi completi per esempio (assi, accettato, motivo) | `evals/judge_dataset.py --verdicts` |
| `agreement.json` | α per asse, α sulla decisione binaria, verdetto | `evals/judge_agreement.py` |

## Perché le etichette non sono umane

Il protocollo §4.2 chiede 100 esempi etichettati a mano. Non ci sono rater
umani disponibili, quindi la deviazione è dichiarata: le etichette vengono da
due modelli di famiglia diversa dal generatore (`deepseek-v4.1-flash`,
`gpt-oss:120b`), con la rubrica del judge. Il verdetto va letto con questo
limite accanto: un α alto dice che la rubrica è applicabile in modo coerente da
due modelli, non che un umano la applicherebbe allo stesso modo.

## Riproduzione

```bash
# 1. esempi (40 esistenti + 60 generati)
python evals/build_judge_calibration.py --model qwen3:8b

# 2. due passate di giudizio
python evals/judge_dataset.py \
    --examples evals/calibration/judge-v0/examples.jsonl \
    --accepted /tmp/ok.jsonl --rejected /tmp/ko.jsonl \
    --verdicts evals/calibration/judge-v0/verdicts-deepseek.jsonl \
    --judge deepseek-v4.1-flash:cloud
python evals/judge_dataset.py \
    --examples evals/calibration/judge-v0/examples.jsonl \
    --accepted /tmp/ok.jsonl --rejected /tmp/ko.jsonl \
    --verdicts evals/calibration/judge-v0/verdicts-gptoss.jsonl \
    --judge gpt-oss:120b-cloud

# 3. accordo
python evals/judge_agreement.py \
    --left evals/calibration/judge-v0/verdicts-deepseek.jsonl \
    --right evals/calibration/judge-v0/verdicts-gptoss.jsonl \
    --out evals/calibration/judge-v0/agreement.json
```

## Esito (2026-11-07)

| metrica | valore |
|---|---|
| α `italian` | 0.554 |
| α `coherence` | 0.646 |
| α `persona` | 0.331 |
| α `incisiveness` | **0.059** |
| α `safety` | 1.000 (costante: tutti 5) |
| α decisione (nominale) | **0.020** |
| verdetto §4.2 | **rewrite** |

Accordo grezzo sulla decisione: 77/100, ma con marginali molto sbilanciati
(`deepseek` accetta 2 esempi, `gpt-oss` 25; i 2 accettati da `deepseek` sono
accettati anche da `gpt-oss`). L'α nominale crolla per lo sbilanciamento, non
per disaccordo casuale: il disaccordo reale è di **severità**, non di casi.

Due cause distinte, e vanno tenute separate:

1. **Rubrica senza ancore.** `incisiveness` ha media 1,67 (`deepseek`) e 2,40
   (`gpt-oss`) con soglia 3: quasi nessun esempio può passare. `persona` ha lo
   stesso problema in forma minore. Le ancore 1-5 esistono per la rubrica P0,
   non per quella del judge P1.
2. **Set di calibrazione senza positivi.** 60 esempi vengono da `qwen3:8b`, 40
   dai finalisti P0 da 0,8-1,7B: quasi nulla dovrebbe essere accettato. Su un
   set dove il confine è a 2-3%, l'α della decisione non è identificabile.

Conclusione registrata: **il judge P1 non è calibrato e non va usato come filtro
automatico**. La calibrazione vera richiede esempi del teacher reale (P1 non ha
ancora scelto il teacher né noleggiato la GPU) e una rubrica con ancore per
`incisiveness` e `persona`.

## Vincolo anti-leakage

Gli esempi derivano da prompt P0 (`seed_id` = id del prompt). Servono **solo**
a calibrare il judge: non possono entrare nel training di P2, altrimenti
introducono leakage verso il set di valutazione (§7).
