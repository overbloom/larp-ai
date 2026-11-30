# LARP AI — Spec di P0 v2: Eval harness + pilot di selezione della base

**Data:** 2026-10-19
**Status:** v2 — incorpora i rilievi di 6 agenti di review (architettura, verifica basi, review avversariale, legale, test, design dataset)
**Ambito:** sotto-progetto P0
**Origine:** review di `idea.md` + decisioni in conversazione + review parallela

> **Collocazione:** `docs/specs/2026-10-19-p0-eval-harness-design.md` (prima era in una cartella di piano locale).

## Changelog v1 → v2 (cosa era rotto)

| # | Problema in v1 | Fix in v2 |
|---|---|---|
| 1 | Soglia 55% + CI che esclude 50% **aritmeticamente irraggiungibile** a n=200 | §7: unità = prompt, cluster bootstrap, MDE pre-registrato (~60%) |
| 2 | "base vs candidato" con **nessuna base** in P0 | §7: ammissibilità assoluta + gate di separazione top-2 |
| 3 | 200 giudizi per **3 modelli** (servono 600) | §6.3: disegno a due stadi, screening automatico → 3 coppie × 100 × 2 rater |
| 4 | Multi-turno **non rappresentabile** nel contratto stateless | §4.2: slot di generazione, replay sequenziale, `turn_idx` |
| 5 | Il contratto non rende i prompt ⇒ "stessi prompt" può essere falso | §4.2: `render()` nel protocollo + hash del prompt reso |
| 6 | Thinking mode **attiva di default** su 2 candidati, system prompt non specificato | §5.4: `template_kwargs` per modello, system prompt congelato, test anti-reasoning |
| 7 | 1 sample/prompt = la classifica misura la **fortuna del seed** | §6.1: 3 sample + check di robustezza su 30 prompt |
| 8 | Calibrazione **contaminava** il gate e misurava l'accordo sbagliato | §6.4: 20 prompt disgiunti, accordo misurato **sulla preferenza** |
| 9 | Fallback OOM cambiava il modello **dentro lo stesso run_id** | §8: la quantizzazione entra nel `run_id` |
| 10 | Conclusione di fallback **non falsificabile** | §7.5: conclusione ammessa limitata a ciò che l'esperimento identifica |
| 11 | Metriche nominate ma **non definite**; `self-BLEU` indefinito con n=1 | §6.2: formule congelate + versione delle metriche |
| 12 | Test che **non verificano nulla** (leakage, backends) | §9: riscritti, più 10 test mancanti |
| 13 | Scope creep: vLLM, GGUF/imatrix, refactor `inference.py` | §3: tagliati da P0 |
| 14 | **ID HF sbagliati** (Qwen3 non usa `-Instruct`; SmolLM3 nemmeno) | §4.4: tabella verificata con revisioni |
| 15 | Manca un candidato **italiano-nativo** | §4.4: aggiunto EuroLLM-1.7B-Instruct |
| 16 | "Teacher open-weights" **non basta** (Gemma contamina il dataset) | §15: teacher permissivo, non solo open-weights |

---

## 1. Contesto e vincoli (decisi)

| Vincolo | Valore | Conseguenza |
|---|---|---|
| Capacità produttiva | Solo, part-time (~10–20 h/settimana), dataset sintetico assistito | Target 5–10k esempi; roadmap 12–16 settimane |
| Taglia del modello | "1B class" è un working title | Si decide col pilot |
| Hardware | GPU 12–16 GB | LoRA bf16 fino a 1.7B; QLoRA per 3B; teacher su noleggio |
| Ambiente | Windows + GPU locale → **WSL2 Ubuntu** | Niente Windows nativo; venv su ext4, codice su `/mnt/d` |
| Teacher (P1) | **Open-weights con licenza permissiva** (Apache-2.0/MIT) | Gemma e Llama esclusi come teacher **e** come base |
| Licenza progetto | Base Apache-2.0, codice Apache-2.0 | Nessuna release "senza vincoli" è possibile con basi Gemma |

### Assunzione esplicita (dichiarata, non nascosta)

**P0 misura la migliore base *as-is*. Non predice la classifica dopo l'SFT.** I modelli piccoli spesso traggono più beneficio dall'SFT dei grandi, quindi il ranking pre-SFT può invertirsi in P2. La motivazione di P0 resta valida per un motivo diverso: non si scrive un dataset di 5–10k esempi prima di sapere quali difetti concreti deve correggere. Questa assunzione va scritta nel `pilot-report.md`.

---

## 2. Obiettivo e domande

1. Quale base, fra le candidate 2026, larpa meglio a parità di prompt?
2. Quali difetti concreti ha ciascuna base (ripetitività, italiano, deriva dal personaggio, template leak, reasoning leak)?
3. La rubrica regge? (accordo **sulla preferenza**, non solo sugli assi)
4. La soglia di adozione è raggiungibile, o il volume di giudizi è insufficiente per separare i candidati?

**Deliverable:** harness riusabile + 100 prompt versionati + rubrica calibrata + `docs/pilot-report.md` con decisione motivata e requisiti per P1.

---

## 3. Non-obiettivi (YAGNI)

- Nessun training, nessuno smoke LoRA (mescolerebbe due variabili prima del dato che le giustifica).
- **Niente vLLM** (batch-invariance beta, hardware floor ambiguo, non serve per 4 modelli piccoli).
- **Niente GGUF/imatrix** in P0 (è P4). Il backend GGUF resta solo come smoke test CPU opzionale, non come percorso del pilot.
- Niente CLI utente, UI, pubblicazione pesi.
- Niente tuning del decoding: un preset congelato e versionato per tutti (il tuning è P3).
- Niente `trl`/`peft`/`datasets`/`accelerate` fra le dipendenze core (extra opzionale `[train]`).
- Niente refactor di `src/larp_ai/inference.py` oltre al riuso del layer backend.
- Niente metriche automatiche di "divertente": l'umorismo si giudica a coppie.

---

## 4. Architettura

### 4.1 Dove vive il codice (risolve la contraddizione v1 §4 vs §4.1)

- **Logica riusabile in `src/larp_ai/`** (pacchetto installabile): `backends/`, `decoding.py`, `metrics.py`, `stats.py`, `pairing.py`, `messages.py`, `prompts.py`, `runid.py`, `textnorm.py`, `eval/`.
- **`evals/` contiene solo CLI sottili + dati** ai path della v1: `run_benchmark.py`, `report.py`, `make_pairs.py`, `judge.py`, `calibration.py`, `prompts/v0/`, `rubric/v0.md`, `decoding/pilot-v0.json`, `results/`.

Un pacchetto `src/` non può importare da una directory di script: la v1 era implementabile solo violando sé stessa.

### 4.2 Contratto dei backend (esteso)

```python
@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    finish_reason: Literal["stop", "length", "error"]
    prompt_text: str  # prompt reso: serve al backend e al debug, non va su disco
    n_prompt_tokens: int
    n_new_tokens: int
    error: str | None = None


@runtime_checkable
class Backend(Protocol):
    def name(self) -> str: ...  # metodo, non attributo (isinstance su 3.11)
    def load(self, model_ref: str, revision: str | None) -> None: ...
    def render(
        self, messages: Sequence[Message]
    ) -> str: ...  # <- nuovo: garantisce "stessi prompt"
    def chat_template(self) -> str | None: ...
    def template_kwargs(self) -> Mapping[str, Any]: ...  # es. {"enable_thinking": False}
    def generate(self, messages: Sequence[Message], decoding: Decoding) -> GenerationResult: ...
    def metadata(
        self,
    ) -> Mapping[str, Any]: ...  # versioni, device, dtype, revision risolta, build llama.cpp
    def unload(self) -> None: ...
```

- `finish_reason` è nel contratto perché la v1 lo pretendeva in `generations.jsonl` ma il protocollo non poteva produrlo.
- **`latency_ms` non è nel contratto.** Un tempo dentro `generations.jsonl` romperebbe l'identità byte per byte (§10) e renderebbe impossibile distinguere una differenza di modello da una differenza di macchina. I tempi finiscono in `timing.jsonl`, derivato e fuori dal confronto; arriva con il backend `hf` (M1), che è il primo ad avere tempi reali.
- `prompt_text` resta nel processo (conteggio token, debug) ma **non** viene scritto: non sarebbe verificabile dal report, perché il render del backend non è ricostruibile senza il backend stesso. Ciò che rende verificabile "stessi prompt" è `template_sha256` + `promptset_sha256` nel `config.json`, non un hash per riga che nessuno può ricontrollare.
- `metadata()` è necessario perché `config.json` deve registrare versioni e device.
- **Batch size 1, sempre.** `generate_batch`/continuous batching è escluso: transformers non garantisce invarianza al batch, e romperebbe la riproducibilità (§10).

### 4.3 Multi-turno: slot di generazione

Un prompt multi-turno è una lista di `Message` in cui i turni assistant da produrre sono **slot vuoti**. Il runner li riempie **in ordine**, registrando **una riga per slot** con `turn_idx`. I rater giudicano il **transcript**, non solo l'ultimo turno. Questo è un replay reale: il modello vede i propri turni precedenti.

### 4.4 Candidati (verificati su HF al 2026-10-19)

| Candidato | HF repo id | Params | Licenza | Revision da pinnare | Italiano |
|---|---|---|---|---|---|
| SmolLM3-3B | `HuggingFaceTB/SmolLM3-3B` | 3,08B | Apache-2.0 | `a07cc9a04f16550a088caea529712d1d335b0ac1` | dichiarato `it` + benchmark IT espliciti |
| EuroLLM-1.7B-Instruct | `utter-project/EuroLLM-1.7B-Instruct` | 1,66B | Apache-2.0 | `a25c7fa65fc2a644e6270b8940dbe295b51da681` | 35 lingue, italiano nativo, FLORES it 89.76 |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | **2,03B** | Apache-2.0 | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | "100+ lingue", nessun benchmark IT |
| Qwen3.5-0.8B | `Qwen/Qwen3.5-0.8B` | 0,87B | Apache-2.0 | `2fc06364715b967f1860aea9cf38778875588b17` | 201 lingue, multimodale, nessun numero IT |

**Esclusi:** Gemma 3/4 (Gemma Terms: use restrictions + pass-through ⇒ niente distribuzione senza vincoli); Qwen3-0.6B (troppo piccolo per giudicare umorismo; resta come smoke test del backend).

**Note tecniche verificate:**
- La **classe del modello è nel registro** (`model_class`): Qwen3.5-0.8B è `Qwen3_5ForConditionalGeneration` (multimodale, hybrid linear attention) e `AutoModelForCausalLM` non lo carica. Il backend risolve la classe per nome e fallisce se transformers non la espone.
- Qwen3 e SmolLM3 hanno **thinking mode attiva di default** → senza `enable_thinking=False` bruciano `max_new_tokens` in reasoning e il confronto misura la verbosità.
- **SmolLM3 è l'unico** con `{% generation %}` nel template spedito (utile in P2 per `assistant_only_loss`); TRL patcha Qwen3/Llama/DeepSeek/GPT-OSS, **non** Qwen3.5/EuroLLM → patch manuale in P2.
- Il template di SmolLM3 inietta la **data corrente** (`strftime_now`) → va congelata, altrimenti due run in giorni diversi non sono riproducibili. La data è dichiarata in `evals/models.json` e resa da una funzione indipendente dal locale.

**System prompt unico (condizione sperimentale).** Il compito non è "essere un assistente": il modello deve sostenere una scena. Il system prompt che lo impone vive in `evals/models.json` (non nel singolo prompt) e viene anteposto dal runner **solo se** il prompt non dichiara già un proprio `system`; gli slot da generare sono calcolati dopo l'inserimento. Il suo testo entra in `template.sha256`: cambiarlo cambia l'identità del run e non può essere mischiato con run precedenti nella stessa directory.

### 4.5 Identità dei run

```
run_id = <model_slug>[__<quant>]__<backend>__<decoding_hash8>__<seed>
```

`decoding_hash` = `sha256` di JSON canonico (**mai `hash()`**: è salted da `PYTHONHASHSEED` e renderebbe i run_id diversi fra processi). Il `seed` è **fuori** dal digest (è già in coda al run_id).

`config.json` registra inoltre: revision HF risolta (commit), `promptset.sha256`, hash del template reso, `template_kwargs`, `system_prompt` (dentro il payload del template), versione delle metriche, versione di `textnorm`, commit del repo, device, dtype, versioni di torch/transformers/llama.cpp.

**Politica di collisione:** se una directory `results/<run_id>/` esiste con un `config.json` incompatibile (revision, promptset, decoding, quantizzazione), la scrittura **fallisce** e richiede `--force`. Senza questo, due revisioni diverse dello stesso modello scrivono nella stessa cartella.

---

## 5. Dataset di valutazione

### 5.1 Schema (enum chiusi, campi tutti usati)

```json
{
  "id": "p0_v0_001",
  "messages": [{"role": "user", "content": "Fra, spiegami perché il Wi-Fi prende meglio se gli parli in dialetto."}],
  "category": "absurd_lore",
  "intent": "sviluppare la premessa senza svuotarla in una battuta",
  "difficulty": "medium",
  "held_out": false,
  "author": "original",
  "license": "CC0-1.0",
  "created": "2026-10-19"
}
```

`category` ∈ {`shitposting_comeback`, `absurd_lore`, `roleplay_multiturn`, `pseudo_academic`, `contradiction`, `register_shift`} (enum chiuso in `prompts/schema.json`). `intent` **è usato**: nel report raggruppa i difetti per intento, così "risposta brutta" diventa "non ha sviluppato la premessa".

### 5.2 Composizione (150 = 120 pubblici + 30 held-out)

37 shitposting/comeback · 30 lore assurde · 30 roleplay multi-turno (3–5 turni, con slot) · 23 pseudo-accademico · 15 contestazione · 15 cambio di registro.

### 5.3 Igiene

- **File separati:** `prompts/v0/public.jsonl` (120) + `prompts/v0/heldout.jsonl` (30). La v1 metteva i "mai pubblicati" dentro un file versionato e pubblicato: contraddizione. Il flag `--include-held-out` è `false` di default.
- **`MANIFEST.json`** con conteggi, composizione, `sha256` dei due file → l'immutabilità è verificabile, non promessa.
- **Anti-leakage = testare il rilevatore, non i dati assenti.** In P0 il training set non esiste: il test verifica che il rilevatore 8-gram (dopo normalizzazione) segnali un leak piantato, ignori un 7-gram, e **skippi con reason** se il corpus non c'è. Il controllo vero sui **testi di training** (non sui prompt) è un requisito di P1.
- I **ruoli dei due file sono distinti:** il **gate** gira sui 120 pubblici; i 30 held-out servono da **check di replicazione** (ranking e ammissibilità si ripetono?) e **non vengono mai pubblicati**; restano anche il set anti-overfit di P2.
- **Nota onesta sui numeri:** 150 prompt comprano ~1 punto di MDE rispetto a 100 (§7.2), non 3. Il guadagno reale è il check di replicazione e la copertura per categoria (15–37 per categoria invece di 10–25). Se servisse più potere statistico, la leva è **più prompt** o **più rater**.

---

## 6. Protocollo di valutazione

### 6.1 Generazione

- **3 sample per prompt** (seed distinti, registrati). Serve perché con 1 sample a temperatura > 0 la classifica misura la fortuna del seed.
- Il **giudizio umano** usa 1 sample per prompt, scelto **a caso fra i 3** e registrato.
- **Check di robustezza (seed):** sulla **coppia che decide**, 20 prompt vengono rigiudicati con un sample diverso (40 giudizi, ~30 min a rater). Se il verdetto cambia su >20% dei confronti, la conclusione ammessa è "ranking instabile".
- **Preset congelato e versionato** (`evals/decoding/pilot-v0.json`): temperature 0,7 · top_p 0,8 · top_k 20 · repetition_penalty 1,0 · max_new_tokens 256 · seed 42. La v1 lo richiedeva "identico" senza mai definirlo.
- La configurazione di decoding è **documentata e giustificata**, e il confronto viene ripetuto con una seconda configurazione su un sottoinsieme per testare la robustezza del ranking.

### 6.2 Metriche automatiche (formule congelate, `metrics_version` nel report)

repetition rate **intra** e **inter** (4-gram) · distinct-1/2/4 · **MATTR** a finestra fissa (non TTR grezzo, che dipende dalla lunghezza) · self-BLEU (con 3 sample è un vero proxy di auto-imitazione; con n=1 va etichettato come proxy di diversità di corpus) · aperture ripetute (primi 3 token normalizzati; `top1_share`) · **slang come dipendenza**: `slang_concentration` = occorrenze/token totali e `slang_only_rate` = quota di risposte che, tolti slang e stopword, restano < N token · igiene tecnica (vuoto, token speciali, template leak, parafrasi del prompt) · **reasoning leak** (`thinking`/`<|think|>` visibili) · **voce da assistente** (`assistant_voice_rate`: "come posso aiutarti", "mi dispiace", "sono un modello", …) e **rottura del frame** (`frame_break_rate`: "stavo scherzando", "non è reale", …) · **lunghezza** (per il controllo di verbosità: i modelli verbosi vincono più spesso su "umorismo").

Le due metriche di registro sono **euristiche lessicali dichiarate**, non un giudice: servono a rendere visibile un difetto che le metriche di forma non vedono (il prodotto non è un assistente) e possono avere falsi positivi. Non entrano da sole nell'ammissibilità: la rottura del frame è un asse della rubrica (§6.4), non una soglia automatica.

`report.json` registra `metrics_version` e `normalization_version`: senza, i numeri non sono attribuibili.

### 6.3 Giudizio umano: disegno a due stadi

**Stadio A — screening (nessun umano):** tutti i 4 candidati, tutti i 150 prompt, 3 sample → metriche automatiche + ammissibilità (§7.1). Costo: GPU, non umano.

**Stadio B — confronto a coppie (umano):** i **top 3** sopravvissuti allo screening, round-robin completo sui **120 prompt pubblici** = **3 coppie × 120 = 360 confronti per rater × 2 rater = 720 giudizi** (~9 h a rater, più ~30 min di check di robustezza). La v1 diceva "200 giudizi, 2–3 h": era il conteggio per **una** coppia e senza il secondo rater.

**Check di replicazione:** sui 30 held-out si ricalcolano metriche e ammissibilità e si verifica che il ranking non si inverta. È un check **automatico**, più debole di una replicazione umana, e il report lo dichiara tale.

Se un candidato ≤1B non sopravvive allo stadio A, esce **con i numeri**, non per pregiudizio — che è esattamente la risposta alla domanda "basta un modello ≤1B?".

**Formato di presentazione:** alias `M1..M#` **randomizzati per prompt** (non globali), ordine A/B bilanciato dal seed e **registrato per giudizio**. Nessun run_id, nessun nome modello nel materiale dei rater. Il file di chiave è sigillato e aperto solo al freeze.

**Controlli anti-bias:** ~10 coppie duplicate (test-retest, stima del rumore intra-rater), win-rate **per posizione A/B** (position bias), 2–3 attention check.

### 6.4 Rubrica e calibrazione

- `rubric/v0.md` **versionata** (una modifica crea `v1`): 8 assi, ancore 1 e 5 con output verbatim, e la **tassonomia chiusa dei difetti** per l'aggregazione (`repetition, italian_broken, template_leak, reasoning_leak, off_character, prompt_parroting, generic_meme, collapse, too_short, other`).
- Nel giudizio a coppie si valutano **3 assi di decisione** (umorismo, coerenza lore, italiano) + `defect` + `why`. Gli 8 assi completi si usano in calibrazione e nella sezione qualitativa: 8 assi × 720 giudizi è carico inutile.
- **Calibrazione su 20 prompt DISGIUNTI** dai 150 (altrimenti una parte del gate è non-cieca). Costo: 20 prompt in più da scrivere.
- Si misura **l'accordo sulla preferenza** (nominale) **e** sugli assi (ordinale), **prima** dell'allineamento e dopo. Soglie pre-registrate: α ≥ 0,80 procedi · 0,667–0,80 procedi dichiarando · < 0,667 → rubrica da riscrivere.
- **Licenza:** la libreria `krippendorff` è GPL-3.0 → **α implementato in-house** (~40 righe); la libreria solo come dev-dependency nei test di riferimento.

---

## 7. Criteri di decisione

### 7.1 Ammissibilità (assoluta, prima di ogni classifica)

La v1 confrontava con una "base" che in P0 **non esiste**. Regole corrette:

- italiano naturale medio ≥ 3,0/5 (soglia assoluta, stampata nel report);
- `repetition_rate_intra` ≤ mediana dell'insieme dei candidati;
- collasso tecnico (vuoto, template leak, token speciali, parafrasi) ≤ 5% dei prompt;
- reasoning leak = 0 (se il template non è configurato bene, il candidato è escluso e va riconfigurato, non giudicato).

### 7.2 Gate di adozione

- **Unità di analisi = il prompt** (cluster), non il giudizio: 2 rater sugli stessi item non sono osservazioni indipendenti.
- **CI = cluster bootstrap sui prompt** (Wilson solo come diagnostica: a n=120 cluster è troppo stretto).
- **Regola:** il candidato in testa al ranking Bradley-Terry deve **separarsi dal secondo** con win-rate a coppie il cui limite inferiore del CI clustered 95% > 0,50.
- **MDE pre-registrato:** con 120 prompt per coppia, il win-rate minimo certificabile è **~59%** (iid; il cluster bootstrap è più largo), non 55%. Va scritto nel report: *"con questo volume possiamo certificare solo effetti ≥ ~9 punti sopra il 50%"*. Se il risultato sta fra 50% e 59%, il verdetto è **"non separabile"**.
- **Tie-break dichiarato:** se i primi due non si separano, la scelta è un **pareggio misurato** e si risolve con una regola pre-registrata (modello più piccolo vince per portabilità), dichiarandola come tie-break e **non** come superiorità dimostrata.
- Ranking con Bradley-Terry **Davidson** (i tie sono modellati, non scartati) + bootstrap clustered per prompt, con prior MAP contro la separazione (un modello che vince tutto manda l'MLE a infinito).

### 7.3 Uso di `intent` e categorie

Le conclusioni **per categoria** sono descrittive (n=15–37 ⇒ CI ±15–25 punti). I tassi di difetto si riportano **con il denominatore**.

### 7.4 Verbosità

Win-rate riportati anche stratificati per lunghezza: senza questo controllo, il modello più prolisso vince su "umorismo" per artefatto.

### 7.5 Conclusioni ammesse

Un solo modello per taglia e due famiglie rendono **non identificabile** la causa. La v1 ammetteva "serve una taglia più grande, un'altra base, o un'altra famiglia": terna non falsificabile. Conclusione ammessa in v2:

> "Nessuno dei candidati testati supera la soglia, con la seguente caratterizzazione dei difetti."

Nessuna attribuzione alla taglia o alla famiglia. La frase "il migliore *as-is*" non predice P2 (§1).

---

## 8. Gestione degli errori

| Situazione | Comportamento |
|---|---|
| Modello non caricabile | Run `failed`, `config.json` conservato, nessun risultato parziale pubblicato |
| Download HF fallito | Retry con backoff, poi `failed`; mai silenzioso |
| Timeout di una generazione | Riga `error` + voce in `failed.jsonl` |
| OOM | Cascata documentata: batch 1 → quantizzazione → esclusione. **La quantizzazione produce un nuovo `run_id`** (la v1 cambiava il modello dentro lo stesso run) |
| Stringa vuota | Salvata **e** contata come collasso (la v1 aveva un test che la vietava, contraddicendo §8) |
| Run incompleto | `status="partial"`; `report.py` **non aggrega** run non `complete` e li elenca fra gli `excluded` |
| Scrittura interrotta | Append per riga con `flush`+`fsync`: un processo ucciso non tronca il file |
| Prompt non valido | Errore bloccante in validazione, **prima** del congelamento del set (dopo il freeze il prompt è documentato come escluso, perché v0 è immutabile) |

`failed.jsonl` ha schema proprio: `{run_id, prompt_id, sample_idx, turn_idx, stage, error_type, message, at}` — è l'unico artefatto con un campo temporale. In `generations.jsonl` il campo `error` contiene **solo la classe** dell'eccezione (`BackendError`), non il messaggio: il dettaglio sta qui, e le righe di generazione restano confrontabili byte per byte fra run uguali.

---

## 9. Test

| Test | Verifica |
|---|---|
| `test_backends.py` | Contratto (incluso `render`, `metadata`, `finish_reason`), lifecycle, determinismo, seed e `max_new_tokens` che cambiano l'output, `""` **permessa** |
| `test_dummy_modes.py` | Il backend dummy ha modalità patologiche (`repeat4`, `echo`, `empty`, `leak`, `length`) che rendono testabili le metriche senza GPU |
| `test_template.py` | Round-trip ruoli/ordine, `add_generation_prompt`, **rendering identico fra candidati**, nessun token speciale nel decodificato, nessun blocco di reasoning |
| `test_prompt_schema.py` | Campi, id univoci, enum chiusi, 30 held-out, quote di categoria, nessun duplicato di testo, `intent` non è una parafrasi |
| `test_prompt_manifest.py` | Immutabilità: hash dei file = hash nel manifest |
| `test_leakage_detector.py` | Il rilevatore 8-gram segnala un leak piantato, ignora un 7-gram, normalizza maiuscole/spazi, skippa con reason se il corpus manca |
| `test_run_id.py` | Golden hash, stabilità fra processi con `PYTHONHASHSEED` diverso, ogni campo cambia l'hash, seed fuori dal digest, slug normalizzato |
| `test_generations_schema.py` | Campi, `run_id == config.run_id`, tutti i prompt presenti, `turn_idx` per multi-turno, vuoto **presente** |
| `test_config_schema.py` | `config.json` completo (era preteso dal DoD ma senza test) |
| `test_metrics.py` | Valori esatti su input costruiti a mano, MATTR, apertura ripetuta, dipendenza slang, parafrasi, template leak, determinismo |
| `test_report_recompute.py` | Cancellare `report.json` e rigenerarlo produce lo stesso risultato |
| `test_aggregation_refuses.py` | Rifiuto di run `partial`, promptset diversi, template diversi, quantizzazioni diverse |
| `test_admissibility.py` | Un candidato sintetico **deve** essere escluso da §7.1 |
| `test_pairing.py` | Blinding (nessun identificatore nel materiale), ordine bilanciato ~50/50 dal seed, duplicati test-retest presenti |
| `test_stats.py` | Wilson/Clopper-Pearson su golden noti, cluster bootstrap deterministico, α (perfetto accordo = 1), BT con Davidson e caso di separazione |
| `test_runner_resume.py` | Interruzione e ripresa con lo stesso `run_id` |
| `test_determinism_subprocess.py` | **Il test più importante:** due subprocess con `PYTHONHASHSEED` diversi producono `generations.jsonl` byte-identici |
| `test_required_suite_present.py` | La suite di §9 esiste (rende verificabile il DoD) |

---

## 10. Riproducibilità (con ambito onesto)

- **Riproducibile:** configurazione, prompt resi, `run_id`, e **tutte le metriche derivate** da `generations.jsonl`.
- **NON promesso:** generazioni bit-identiche su hardware/driver/versioni diverse. La v1 lo lasciava intendere ("chiunque può verificare i numeri"): è vero per i numeri derivati, non per le generazioni.
- Seed in ogni componente; batch size 1; data di SmolLM3 congelata e registrata; `PYTHONHASHSEED` fissato in CI.
- Report rigenerabile senza rigenerare testo; log JSON strutturati (la v1 aveva `report_to="none"` mentre chiedeva di registrare gli esperimenti).

---

## 11. Ambiente

- **WSL2 Ubuntu.** Il repo sta su `D:\` (visibile come `/mnt/d/Projects/Larp-AI`), ma **il venv sta su ext4** (`UV_PROJECT_ENVIRONMENT=$HOME/.venvs/larp-ai`): un venv su drvfs è lento e fragile.
- **`.gitattributes` con `eol=lf`** + `core.autocrlf false`: il repo è editato da Windows ed eseguito in WSL. Senza, i `*.jsonl` prendono CRLF e ogni hash cambia.
- `pyproject.toml` + `uv.lock`, Python 3.12. Dipendenze **core: solo stdlib**. Extra: `[gpu]` (torch+transformers), `[gguf]` (llama-cpp-python), `[train]` (trl/peft/datasets), `[dev]` (pytest, ruff, mypy).
- Indice PyTorch esplicito per la build CUDA; in CI si usa la build CPU.
- La CI verifica **la pipeline**, non i modelli reali: i run con modello reale sono un job manuale/notturno (la v1 diceva "metriche in CI" mentre in CI gira solo il dummy).

---

## 12. Milestone (part-time, stime oneste)

| # | Attività | Stima |
|---|---|---|
| M0 | WSL2 + ambiente pinnato + backend dummy + CI verde + gate di determinismo | 3–4 giorni |
| M1 | Backend `hf` + `render`/`metadata` + resume/`failed.jsonl` + test GPU | 2–3 giorni |
| M2a | 150 prompt (con `intent`) + manifest + test di schema | 3–4 giorni |
| M2b | Rubrica + 20 prompt di calibrazione + sessione di calibrazione (**non tagliabile**) | 2–3 giorni |
| M3 | Screening automatico dei 4 candidati → top 3 → 720 giudizi umani (~9,5 h × 2 rater) | 4–5 giorni |
| M4 | `pilot-report.md` + decisione + requisiti P1 | 1–2 giorni |

**Totale: ~15–22 giorni-uomo ≈ 4 settimane part-time.** La v1 diceva 2 settimane e non contava i giudizi umani.

---

## 13. Rischi

| Rischio | Contromisura |
|---|---|
| Accordo fra rater insufficiente | Calibrazione prima dei giudizi; se α resta basso, l'esito dichiarato è "rubrica da rifare" |
| Rater-autore non cieco sui propri prompt | R2 come rater primario; accordi R1/R2 riportati separatamente |
| Ranking instabile fra sample | Check di robustezza su 30 prompt (§6.1) |
| Volume insufficiente a separare i candidati | MDE pre-registrato; "non separabile" è un esito ammesso |
| Rater esterno non disponibile (confermato al 2026-10-19, resta una contingenza) | La decisione diventa **esplorativa**, dichiarata: niente α, CI più larghi, nessuna pretesa di significatività |
| Scope creep | §3: vLLM, GGUF, training fuori da P0 |
| Burnout del solo contributor | Il DoD è **condizionale**: se l'ambiente non è verde in 4 giorni, l'ambito scende a 2 candidati e il gate diventa descrittivo |
| Cherry-picking nel report | Criterio di selezione delle "peggiori" dichiarato (minimo `distinct_2` fra le risposte con verdetto negativo) + revisione manuale prima di pubblicare output potenzialmente offensivi |

---

## 14. Criteri di accettazione (condizionali)

P0 è chiuso quando:

1. `run_benchmark.py` esegue ≥2 backend (dummy + `hf`) sullo stesso set con lo stesso contratto, **e** ≥2 candidati reali sono stati eseguiti con decoding identico.
2. Ogni run produce `config.json` completo e `generations.jsonl` conforme, incluso `turn_idx`.
3. Le metriche sono ricalcolabili da `generations.jsonl` senza rigenerare.
4. `public.jsonl` + `heldout.jsonl` esistono, versionati, con manifest e 30 held-out.
5. Rubrica versionata + calibrazione registrata con accordo **sulla preferenza**.
6. **Se l'ambiente è verde:** 3 candidati allo stadio B con 2 rater. **Altrimenti:** 2 candidati, decisione dichiarata descrittiva.
7. `pilot-report.md` dichiara: ammissibilità, win-rate con CI clustered, separazione (o non separazione), tie-break usato, difetti ricorrenti, MDE raggiungibile, limiti.
8. CI verde; test di §9 presenti (verificato da `test_required_suite_present.py`).
9. Decisione su taglia/candidato in `README.md`.

---

## 15. Handoff

- **P1 (dataset):** riceve categorie, difetti da correggere, vincolo anti-leakage sui **testi di training**. Vincolo aggiuntivo scoperto in review: il teacher deve essere **permissivo**, non solo open-weights — un teacher Gemma rende il modello studente un "Model Derivative" e ripassa le use restrictions. Design completo in `docs/specs/2026-10-19-p1-dataset-design.md`.
- **P2 (training):** riceve l'harness; il checkpoint LoRA si valuta con lo stesso protocollo. Da qui in poi il termine "base" acquista senso (§7.1).
- **P4 (distribuzione):** riceve il backend GGUF e la pipeline imatrix.

---

## 16. Decisioni aperte

**Chiuse il 2026-10-19:**
- **Secondo rater: confermato** (esterno) → α calcolabile, gate con pretesa di significatività.
- **Prompt set: 150** (120 pubblici + 30 held-out) → MDE ~59% (§7.2). Resta la contingenza "rater esterno non disponibile" (§13).

**Aperte:**

1. **Soglia 8-gram** anti-leakage: validare su campione reale in P1.
2. **Nome definitivo** del progetto: dopo P0.
3. **Licenza dei risultati** (`results/*/generations.jsonl`) e policy di pubblicazione degli output offensivi.
4. **Frazione real-data in P1** (10% vs 15%): decisione più impattante di P1.

---

## 17. Emendamenti

### 2026-11-07 — calibrazione M2.7 con giudici modello; gate P0 a maggioranza di 3 giudici

**Contesto.** Il rater esterno non è disponibile (§13) e il solo contributor non
fa da rater. La calibrazione è stata eseguita da due giudici modello via Ollama
(`deepseek-v4.1-flash:cloud`, `gpt-oss:120b-cloud`), rubrica v0 invariata,
output anonimi, 40 giudizi (`evals/calibration/v0/judgments.jsonl`).

**Esito.** α sulla preferenza **0.206**; preferenze identiche su **10/20** coppie;
α sugli assi fra −0.365 (umorismo) e 0.168 (coerenza lore). Verdetto secondo le
soglie di §6.4: `rewrite`.

**Interpretazione.** L'α ordinale fra modelli confonde due cose: un offset
sistematico di ~1 punto nell'uso della scala (deepseek 1.35 vs gpt-oss 2.15 su
umorismo) e il disaccordo reale. Il disaccordo reale resta: sulla preferenza i
due giudici divergono una volta su due. Conclusione registrata: **la rubrica v0
non è validata da questa calibrazione**. La regola "α<0.667 → riscrivi" era
scritta per rater umani e non si applica meccanicamente a giudici modello.

**Cosa cambia (sostituisce §14.5–6).**

1. La rubrica v0 resta lo strumento umano, marcata **non validata**. La
   calibrazione umana resta possibile in futuro con i fogli CSV, in un file
   separato, senza mescolare le α.
2. Il gate P0 non usa più un win-rate umano: usa la **maggioranza di 3 giudici
   LLM** sullo stesso materiale anonimo, con la stessa rubrica e lo stesso
   disegno a coppie. La decisione è presa **prima** di produrre dati P1.
3. Il report dichiara: nessuna pretesa di significatività umana; accordo fra
   giudici misurato e riportato accanto al win-rate; "non separabile" resta un
   esito ammesso.
4. Il campione di calibrazione resta 20 prompt disgiunti; l'MDE resta quello dei
   prompt (§7.2), non dei giudizi.

**Rischio dichiarato.** Con un accordo fra giudici del 50% sulla preferenza, un
win-rate a maggioranza di 3 riduce il rumore ma non elimina il bias condiviso
dei modelli giudici. Un risultato vicino alla soglia va letto come "non
separabile", non come evidenza.

