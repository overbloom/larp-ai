# Calibrazione rubrica v0

Questa cartella contiene il set di calibrazione e gli output anonimi su cui i due
rater misurano l'accordo (α) **prima** che il gate M2 possa chiudersi.

## File

| file | cos'è | chi lo produce |
|---|---|---|
| `public.jsonl` | i 20 prompt di calibrazione, disgiunti dai 150 | congelato in M2 |
| `outputs.jsonl` | i due output anonimi per prompt (`#A`/`#B`), transcript completo | `evals/build_calibration_outputs.py` |
| `rater-sheet.md` | gli stessi output in forma leggibile | `evals/build_calibration_outputs.py` |
| `judgments-r1.csv`, `judgments-r2.csv` | un foglio vuoto per rater, con prompt e colonne già pronte | `evals/judgments_from_csv.py --write-templates` |
| `judgments.jsonl` | i giudizi validati, generati dai CSV o dai giudici modello | `evals/judgments_from_csv.py`, `evals/judge_calibration.py` |
| `agreement.json` | α, copertura e verdetto | `evals/calibration.py` |

La chiave che dice quale modello è `#A` e quale `#B` **non è in questo
repository**: sta in `~/.cache/larp-ai/calibration-v0-key.json` e va pubblicata
solo dopo che i giudizi sono chiusi.

## Deviazione dichiarata: giudici modello (2026-11-07)

Il protocollo pre-registrato chiede due rater **umani**. Nessun rater umano è
disponibile, quindi la calibrazione è stata eseguita da due **giudici modello**
via Ollama (`deepseek-v4.1-flash:cloud`, `gpt-oss:120b-cloud`), con la stessa
rubrica v0 e gli stessi output anonimi.

Cosa cambia e cosa no:

- L'α misura la **riproducibilità della rubrica fra modelli**, non l'accordo
  umano. Un α alto non prova che la rubrica sia chiara per una persona.
- Il verdetto (`proceed` / `proceed declaring` / `rewrite rubric`) resta
  calcolato dalle soglie pre-registrate, ma va letto con la deviazione accanto.
- I fogli CSV restano il percorso umano: se in futuro arrivano due rater, la
  loro α si calcola in un file separato e non si mescola a questa.

Riproduzione:

```bash
python evals/judge_calibration.py \
    --judges deepseek-v4.1-flash:cloud gpt-oss:120b-cloud \
    --out evals/calibration/v0/judgments.jsonl
```

Il comando non inventa giudizi: se un giudice non produce un giudizio valido
dopo i tentativi previsti, esce con errore e non scrive il file.

### Esito (2026-11-07)

α sulla preferenza **0.206**, preferenze identiche su **10/20** coppie, α sugli
assi fra −0.365 e 0.168 → verdetto `rewrite`. La rubrica v0 **non è validata**:
l'α ordinale fra modelli somma un offset sistematico di ~1 punto nell'uso della
scala a un disaccordo reale sulla preferenza. Dettagli e conseguenze sul gate in
`docs/specs/2026-10-19-p0-eval-harness-design.md` §17.

## Cosa deve fare un rater

1. Leggere la rubrica: `evals/rubric/v0.md` (assi, ancore, difetti).
2. Aprire `rater-sheet.md` e giudicare **tutti e 20** i prompt, da solo, senza
   discutere con l'altro rater.
3. Compilare il proprio foglio — `judgments-r1.csv` per il primo rater,
   `judgments-r2.csv` per il secondo — con Excel, LibreOffice o un editor CSV.
   Le colonne `rater` e `prompt_id` sono già compilate; per ogni riga servono:
   - `preference`: `a`, `b` o `tie`;
   - `defect`: uno dei codici della rubrica;
   - `why`: una frase che spiega il difetto dominante;
   - i 16 punteggi (`<asse>_a` e `<asse>_b`), interi da 1 a 5.

   Non rinominare le colonne e non cambiare l'ordine delle righe. Se salvi da
   Excel, scegli **CSV UTF-8**.
4. Convalidare e unire i due fogli:

   ```bash
   cd /mnt/d/Projects/Larp-AI
   export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/larp-ai"
   uv run python evals/judgments_from_csv.py \
       evals/calibration/v0/judgments-r1.csv \
       evals/calibration/v0/judgments-r2.csv
   ```

   Il comando rifiuta un foglio incompleto, un punteggio fuori scala o un prompt
   sconosciuto; se passa, scrive `judgments.jsonl` con 40 righe.

5. Calcolare l'accordo:

   ```bash
   uv run python evals/calibration.py \
       --judgments evals/calibration/v0/judgments.jsonl \
       --out evals/calibration/v0/agreement.json
   ```

I template si rigenerano con:

```bash
uv run python evals/judgments_from_csv.py --write-templates --force
```

Se un prompt manca o un rater non ha giudicato tutti e 20, il verdetto è
`incomplete` e il gate non parte. La seconda passata, dopo la discussione sui
disaccordi, si tiene in un file separato (ad esempio `judgments-r1-pass2.csv`) e
si converte in un `judgments-pass2.jsonl` separato: le due α non si mescolano.
