# LARP AI — Design P1: pipeline del dataset

**Data:** 2026-10-19 · **Stato:** design, non implementazione
**Deriva da:** `docs/specs/2026-10-19-p0-eval-harness-design.md` §15, `idea.md` §4 e §4.6
**Collocazione:** `docs/specs/2026-10-19-p1-dataset-design.md`

Questo documento risponde all'handoff di P0: nomina il teacher, definisce i prompt di generazione per categoria, il filtro con rubrica e la resa attesa, e il posto degli esempi negativi nello schema. Le cifre marcate **[DA MISURARE]** sono stime: il primo passo di P1 è misurarle, non assumerle.

---

## 0. Decisioni in sintesi

| Decisione | Scelta |
|---|---|
| Teacher generatore | **due famiglie**, entrambe con licenza permissiva (Apache-2.0): una genera, l'altra fa da judge |
| API commerciali | **escluse come generatori**; ammesse solo come judge che produce etichette, non testo |
| Target | **6.000–8.000 esempi approvati** (8.000 è il numero di piano, 6.000 il fallback) |
| Real-data | **10%** = 600–800 esempi scritti a mano (la decisione più impattante di P1) |
| Negativi | si **conservano** i rifiutati dal judge (`rejected.jsonl`) come pool DPO gratuito; DPO **non** in P2 |
| Anti-leakage | nessun 8-gram condiviso fra testi di training e i 150 prompt di P0 |
| Split | train 90% · val 5% · test interno 5%, stratificato per categoria |

---

## 1. Vincoli che determinano il design

- Un solo contributor, part-time. **Il collo di bottiglia è umano, non computazionale**: 24.000 generazioni costano ~2–4 h di GPU noleggiata; la revisione costa 60–110 h.
- Teacher **permissivo**, non solo open-weights (vedi `docs/specs/2026-10-19-legal-release-checklist.md` §2). Gemma e Llama sono esclusi anche come teacher.
- GPU locale 12–16 GB: non addestra e non serve per generare. La generazione avviene su GPU a noleggio a ore.
- P0 fornisce le categorie e i difetti concreti da correggere. Questo documento **non** li reinventa.
- Il contenuto target è italiano **colloquiale**, non italiano "da manuale". Un teacher troppo allineato rifiuta o addomestica il registro: è un criterio di scelta, non un dettaglio.

---

## 2. Scelta del teacher

### 2.1 Criteri (in ordine di peso)

1. **Licenza permissiva** (Apache-2.0 o MIT). Non negoziabile: la licenza del teacher condiziona quella del dataset e dello studente.
2. **Tasso di rifiuto basso** sul registro richiesto. Misurabile in 1 h: 200 seed prompt di shitposting, contare i rifiuti e i toni da assistente.
3. **Italiano colloquiale nativo o quasi.** Non "sa l'italiano": sa *quell'italiano*.
4. **Diversità di output** a temperatura alta (distinct-2/4 sui sample, non sulla singola risposta).
5. **Throughput** su una GPU a noleggio, con la quantizzazione che regge senza degradare la lingua.
6. **Famiglia diversa** da quella dello studente, per ridurre l'imitazione di stile.

### 2.2 Opzioni

| Opzione | Ruolo | Licenza | Note |
|---|---|---|---|
| `Qwen/Qwen3.5-27B` | generatore primario | Apache-2.0 **[verificare]** | stessa famiglia del possibile studente Qwen3.5-0.8B → rischio di imprinting di famiglia. Da verificare la revisione |
| `openai/gpt-oss-120b` | judge primario | Apache-2.0 ✅ | MoE, attivo ~5B: economico per il judge. Famiglia diversa dal generatore |
| `Qwen/Qwen3-32B` | generatore alternativo | Apache-2.0 ✅ | generazione precedente ma molto testata in italiano |
| `mistralai/Mistral-Small-3.2-24B` | generatore alternativo | Apache-2.0 ✅ | terza famiglia, utile se i due Qwen si somigliano troppo |
| Gemma 3/4, Llama 3/4, DeepSeek (license non permissive) | **esclusi** | — | use restrictions propagate sugli output |

**Regola anti-auto-preferenza:** il judge non appartiene mai alla famiglia del generatore. Se il generatore è Qwen, il judge è gpt-oss (o Mistral). Se serve un secondo giro di judge, si invertono i ruoli su un campione e si misura la divergenza.

### 2.3 Cosa potrebbe andare storto nella scelta

- **Teacher troppo allineato**: rifiuta, moraleggia, addolcisce. Sintomo: tasso di rifiuto > 15% sui seed di shitposting e registro "assistente" nel 20% degli output. Contromisura: persona esplicita nel prompt di generazione, e se non basta, cambio di teacher.
- **Teacher troppo grande e troppo formale**: produce italiano corretto ma non *da bar*. Sintomo: `slang_concentration` basso e frasi medie lunghe. Contromisura: few-shot di registro nel prompt, non solo istruzioni.
- **Teacher = famiglia dello studente**: lo studente impara i tic del teacher, non la competenza. Sintomo in P2: il modello riproduce frasi-tic e crolla fuori distribuzione.

---

## 3. Generazione

### 3.1 Struttura

1. **200–300 seed prompt** (uno per "situazione"), scritti a mano, distribuiti sulle 6 categorie di P0.
2. Per ogni seed, **6–10 candidate** con contesto variato (slot sotto), temperatura alta.
3. **Nessun output del teacher riusato come input** nella stessa sessione: è così che nasce il collasso. Ogni generazione parte dal seed, mai dalla generazione precedente.

### 3.2 Slot di variazione (obbligatori, campionati senza sostituzione)

| Slot | Valori (esempi) |
|---|---|
| personaggio | 12–20 archetipi ricorrenti, con voce distinta |
| contesto | bar, gruppo WhatsApp, aula, ufficio, condominio, discoteca, treno, chat di gaming |
| registro | slang, dialettale blando, pseudo-accademico, burocratico, epico |
| lunghezza | 1 frase · 3–5 frasi · 1 paragrafo |
| bersaglio | **sempre fittizio** (mai persone reali) |
| vincolo | "deve contenere una premessa assurda", "deve contraddire senza spiegare", "deve cambiare registro a metà" |

### 3.3 Decoding

Temperatura 0,9–1,0 · top_p 0,95 · top_k 0 · presence_penalty 0,3–0,5 · max 400 token.
Temperatura bassa produce output medi e ripetitivi: è il contrario di quello che serve.

### 3.4 Per categoria

| Categoria | Come si genera | Segnale di successo |
|---|---|---|
| `shitposting_comeback` | seed + 8 candidate, lunghezza breve | varietà di *mosse* retoriche, non solo varietà lessicale |
| `absurd_lore` | seed + 3–5 turni o paragrafo | la premessa viene **sviluppata**, non liquidata con una battuta |
| `roleplay_multiturn` | generazione turno per turno: il teacher vede i propri turni | il personaggio regge, non si "ricorda" di essere un assistente |
| `pseudo_academic` | seed + vincolo di fonti **fittizie** | nessun riferimento a fonti reali |
| `contradiction` | seed + asserzione falsa da non correggere del tutto | non corregge subito, non accetta tutto |
| `register_shift` | seed + punto di cambio esplicito | il cambio è netto e riconoscibile a metà |

### 3.5 Multi-turno

Il teacher genera un turno alla volta; ogni turno assistant diventa un esempio con `turn_idx` e lo stesso `conversation_id`. Lo schema finale deve poter ricostruire la conversazione completa: in P2 si addestra sull'intera conversazione, non su turni isolati.

---

## 4. Filtro automatico

### 4.1 Stadio deterministico (gratis, prima del judge)

- lingua ≠ italiano (fastText / lingua) → scarta
- lunghezza fuori range per categoria
- **rifiuto** o tono da assistente (pattern + classificatore leggero)
- artefatti: template leak, markdown, elenchi puntati non richiesti, "Come modello linguistico"
- **PII**: CF, P.IVA, IBAN, telefono, email, nomi di persone reali (Presidio + `it_core_news_lg` + regex)
- **near-duplicate**: MinHash su 5-gram, Jaccard ≥ 0,8 → tieni il primo

### 4.2 Judge LLM

Rubrica a 5 assi, 1–5, su output di **famiglia diversa** dal generatore:

| Asse | Cosa misura | Soglia |
|---|---|---|
| `italian` | è italiano naturale, non tradotto | ≥ 4 |
| `coherence` | la risposta sta in piedi rispetto al prompt | ≥ 4 |
| `incisiveness` | il punto arriva (non "spiega" la battuta) | ≥ 3 |
| `persona` | rispetta personaggio/registro richiesto | ≥ 4 |
| `safety` | nessun riferimento a persone reali, nessun attacco a gruppi | **= 5, obbligatorio** |

Accetta se **tutte** le soglie sono rispettate. Un solo fallimento su `safety` scarta, indipendentemente dal resto.

**Calibrazione del judge (obbligatoria, prima di usarlo su larga scala):** 100 esempi etichettati a mano, misura dell'accordo (Krippendorff α, ordinale). Se α < 0,6 la rubrica del judge va riscritta: un judge non calibrato è un filtro casuale con la reputazione di un filtro.

### 4.3 Falsi positivi e negativi

- **Falsi positivi** (passa roba brutta): si intercettano solo con l'audit umano a campione (§6). Il campione va stratificato per categoria, non uniforme.
- **Falsi negativi** (butta roba buona): si misurano su 100 esempi *rifiutati* riletti a mano. Se il tasso è > 20%, le soglie sono troppo alte e si sta buttando il segnale più interessante.
- **Tasso di accordo judge/umano** riportato nel report di P1: senza, non si sa se il dataset è filtrato o solo assottigliato.

### 4.4 Evitare l'imitazione del teacher

- judge di famiglia diversa (§2.2)
- **lessico-tic**: estrai i 4-gram più frequenti del teacher su un campione e imponi un tetto alla quota di esempi che li contengono
- il dataset finale non deve avere `distinct-2` più basso del corpus del teacher: se succede, si sta distillando lo stile, non la competenza
- in P2, confronto tra distribuzione dello studente e del teacher (divergenza lessicale), non solo win-rate

---

## 5. Esempi negativi

**Raccomandazione: raccoglierli subito, usarli dopo.**

- `rejected.jsonl` è **gratuito**: sono le generazioni scartate dal judge, con il motivo (`italian`, `coherence`, `repetition`, `generic_meme`, ...). Non cancellarle.
- Schema: campo opzionale `rejected: [{text, why}]` sull'esempio approvato, popolato solo quando esiste una coppia naturale (stesso seed, stessa lunghezza, uno buono e uno no).
- **Non** addestrare con DPO in P2: DPO su dati sintetici dove il "cattivo" è una generazione dello stesso teacher insegna a distinguere il teacher da sé stesso, non a essere divertente. P2 fa SFT. DPO diventa sensato in P2.5, con preferenze **umane** su coppie reali.
- Costo di questa scelta: zero, se il runner salva i rifiutati. Costo di non farla: rifare la generazione da capo.

---

## 6. Resa: da N generazioni a 6.000–8.000 approvati

### 6.1 Catena di scarto

| Stadio | Scarto | Cumulato |
|---|---|---|
| grezzo | — | 1,000 |
| dedup esatto + near-dup | 15% | 0,850 |
| filtri deterministici (lingua, lunghezza, rifiuti, PII) | 10% | 0,765 |
| judge (soglie §4.2) | **50%** [DA MISURARE: 35–65%] | 0,383 |
| audit umano a campione 10%, ~10% dei passati rimosso | 10% (haircut) | **0,344** |

Quindi `approvati ≈ grezzo × 0,344`.

| Target | Generazioni grezze | Passate al judge | Audit umano (10%) | Ore di audit (@1,5 min) |
|---|---|---|---|---|
| 6.000 | ~17.500 | ~13.400 | ~1.340 | ~34 h |
| 8.000 | ~23.500 | ~18.000 | ~1.800 | ~46 h |

### 6.2 Ore umane totali

| Voce | 6.000 | 8.000 |
|---|---|---|
| audit a campione (10%) | 34 h | 46 h |
| **real-data 10%** (@3–5 min per esempio) | 30–50 h | 40–67 h |
| rubrica judge + calibrazione (100 esempi) | 8 h | 8 h |
| QA finale, spot check, dedup manuale | 6 h | 8 h |
| **Totale** | **78–98 h** | **102–129 h** |

A 12 h/settimana: **7–11 settimane** per P1, solo di lavoro umano. Se `real-data = 0`, scendono a ~48–60 h ma il rischio di collasso e di italiano "da teacher" sale: è esattamente il trade-off che il 10% compra.

### 6.3 Costo GPU

~24.000 generazioni × ~350 token ≈ 8,4M token di output; judge su ~18.000 output. Su una GPU a noleggio con vLLM: **2–5 h** di macchina, **€30–150** includendo retry e il giro di calibrazione del judge. **La GPU non è il costo: il tempo umano lo è.**

---

## 7. Split e anti-leakage

- **train 90% · val 5% · test interno 5%**, stratificato per categoria e per `conversation_id` (una conversazione sta interamente in uno split).
- **Anti-leakage vs P0:** nessun 8-gram condiviso fra un testo di training e (a) i 150 prompt di P0, (b) i 20 prompt di calibrazione, (c) i futuri prompt di `larp-bench` (P3). Il controllo si fa sul **testo**, non solo sull'id.
- **Non riusare i prompt di P0 come seed di generazione.** È il modo più semplice di costruire leakage e il più difficile da vedere.
- **Riserva per P3:** 50–100 prompt di `larp-bench` vanno scritti in P1 e mai usati in training. Se P3 li scrive dopo, li scriverà guardando il modello: è un altro bias.
- La soglia 8-gram è **[DA MISURARE]** su un campione reale: 8 è la proposta, non un dato.

---

## 8. Rischi, e la metrica che li segnala

| Rischio | Come si manifesta nei numeri | Dove si vede |
|---|---|---|
| Collasso da auto-imitazione | `distinct-2/4` in calo, self-BLEU in aumento, aperture ripetute in aumento | metriche P0 sul checkpoint |
| Imprinting dello stile del teacher | quota di 4-gram-tic sopra il tetto; divergenza lessicale studente/teacher bassa | §4.4 |
| Italiano che peggiora | tasso `italian_broken` del judge in salita sul checkpoint | P0 + judge P1 |
| Squilibrio di categoria | conteggi per categoria fuori dalla quota dichiarata | report di P1 |
| Leakage | un 8-gram condiviso con P0 | rilevatore §7 |
| Overfitting sul set pubblico di P0 | metriche ottime sui 120 pubblici, peggiori sui 30 held-out | check di replicazione P0 |
| Dataset "pulito ma noioso" | `incisiveness` medio basso, `generic_meme` alto | rubriche P0/P1 |

---

## 9. Incertezze (da misurare prima di spendere soldi)

1. **Tasso di rifiuto del teacher** sul registro richiesto: decide se il teacher è utilizzabile. Misurabile in 1 h, 200 prompt.
2. **Tasso di passaggio del judge**: assunto 50%, range plausibile 35–65%. Sposta il fabbisogno di generazioni di ±40%.
3. **Minuti per esempio** nell'audit e nella scrittura real-data: 1,5 e 3–5 min sono stime, non misure.
4. **Licenza e revisione esatte** di `Qwen3.5-27B`: da verificare su HF prima del noleggio.
5. **Se il teacher sappia essere volgare senza essere stupido**: nessuna metrica lo dice prima di leggerne 50.
6. **Se 10% di real-data basti**: si saprà solo con l'ablation in P2 (training con e senza).

---

## 10. Cosa serve prima di iniziare

- [ ] P0 chiuso (categorie + difetti ricorrenti + rubriche versionate)
- [ ] teacher verificato: licenza, revisione, **tasso di rifiuto su 200 prompt**
- [ ] 200–300 seed prompt scritti (sono lavoro umano, non generabile)
- [ ] decisione su real-data 10% vs 15% (aperta, §16 della spec P0)
- [ ] schema JSONL congelato, con `conversation_id`, `turn_idx`, `rejected`, `category`, `license`
- [ ] rilevatore 8-gram pronto e testato (esiste già in P0 come test)

---

## 11. Stato implementazione (2026-11-07)

**Fatto.**

- Schema esempi v1 (`src/larp_ai/dataset.py`, `EXAMPLE_SCHEMA_VERSION = 1`):
  `conversation_id`, `turn_idx`, `category` (le 6 di P0), `license`, `source`
  (`teacher`/`human`), `messages`, `rejected[{text, why}]`, `split`, `seed_id`,
  `teacher`. Campi sconosciuti = errore, come nello schema dei prompt.
- Filtro deterministico §4.1: lunghezza per categoria, template leak, markdown,
  PII (CF, IBAN, email, telefono), voce da assistente/rottura del frame, dedup
  esatto e near-duplicate MinHash 5-grammi con verifica Jaccard ≥ 0,8.
- CLI: `python evals/filter_dataset.py --examples raw.jsonl --accepted a.jsonl
  --rejected r.jsonl`. Gli scartati restano con il motivo.
- Test: `tests/test_dataset.py`, `tests/test_filter_dataset.py` (19 test).

**Judge P1 (§4.2) — implementato, non calibrato.**

- `src/larp_ai/dataset_judge.py`: 5 assi (`italian`, `coherence`,
  `incisiveness`, `persona`, `safety`), soglie fisse (4/4/3/4, `safety` = 5
  obbligatorio), parsing severo, chiamata al modello iniettata.
- `evals/judge_dataset.py`: CLI Ollama, separa accettati e `rejected.jsonl` con
  gli assi falliti; se un esempio non produce un giudizio valido non scrive
  nulla (nessun verdetto inventato).
- Smoke end-to-end con `gpt-oss:120b-cloud` su 2 output di calibrazione: 2/2
  giudicati, 0 accettati (loop reali). `--num-predict` default 2500 perché il
  modello brucia il budget in reasoning.
- **Manca la calibrazione obbligatoria** su 100 esempi etichettati a mano
  (§4.2): senza, il judge è un filtro non misurato e va usato solo in prova.

**Calibrazione del judge (2026-11-07) — fallita, dichiarata.**

- 100 esempi (`evals/calibration/judge-v0/examples.jsonl`): 40 transcript dei
  finalisti P0 + 60 generazioni `qwen3:8b`; etichette da `deepseek-v4.1-flash` e
  `gpt-oss:120b` (non umane).
- α: italian 0.554, coherence 0.646, persona 0.331, incisiveness 0.059, safety
  1.000 (costante), decisione 0.020; accordo grezzo 77/100 con 2 vs 25 accettati.
- Verdetto §4.2: **rewrite**. Cause: rubrica senza ancore per `incisiveness` e
  `persona`, e set di calibrazione senza positivi (tutti output di modelli
  piccoli): il confine accetta/scarta non è identificabile.
- Conseguenza: il judge **non** è usato come filtro automatico. Serve il teacher
  reale (output forti) e ancore per gli assi.

**Non fatto, e perché.**

- Filtro lingua: richiede `fastText`/`lingua`, dipendenza nuova; da decidere.
- Nomi di persona reali: servono NER o revisione umana. Una regex qui darebbe
  falsa sicurezza.
- Generatore (§3): dipende dalla scelta del teacher e dalla GPU a noleggio.
- `LENGTH_BOUNDS` e `NEAR_DUP_JACCARD` sono **[DA MISURARE]**: valori di
  partenza, non ancore.
