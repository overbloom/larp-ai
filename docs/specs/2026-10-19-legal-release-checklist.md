# LARP AI — Checklist legale e di release

**Data:** 2026-10-19 · **Stato:** analisi di rischio ex ante sul design (il repo contiene solo `idea.md`: non c'è codice né dataset da scansionare)
**Deriva da:** `idea.md` §4, §10, §12 · `docs/specs/2026-10-19-p0-eval-harness-design.md` §15

> **Non è consulenza legale.** Legenda: ✅ fatto verificato su fonte primaria · 🟡 interpretazione ragionevole · ❓ incerto, da chiarire con un legale prima della release.

L'errore da non fare è quello che `idea.md` già segnala: *codice e modello non sono la stessa cosa*. Le licenze sono **sei**, non una.

---

## 1. Matrice licenze

| # | Componente | Licenza consigliata | Cosa devi fare se distribuisci | Conf. |
|---|---|---|---|---|
| 1 | **Codice** (harness, CLI, script) | Apache-2.0 | conserva `LICENSE` + `NOTICE`, dichiara le modifiche | ✅ |
| 2 | **Pesi base** | ereditata dalla base scelta: Apache-2.0 per Qwen3.5/EuroLLM/SmolLM3 | non puoi "ri-licenziare" la base: la tua licenza si aggiunge, non sostituisce | ✅ |
| 3 | **Adapter LoRA** | Apache-2.0 | dichiara esplicitamente il modello base e la revisione usata | ✅ |
| 4 | **Checkpoint merged** | Apache-2.0 (derivato) | conserva il `NOTICE` della base; un merge non rende il risultato "tuo" | 🟡 |
| 5 | **Dataset** (sintetico + reale) | CC-BY-4.0 (o CC0) **solo se il teacher è permissivo** | vedi §2: con teacher permissivo non ci sono restrizioni sugli output; con Gemma/Llama sì | 🟡 |
| 6 | **Prompt di valutazione** (150 + calibrazione) | CC0-1.0 | nessun vincolo: sono tuoi, e serve che siano riusabili | ✅ |

**Esclusione che vale l'intero progetto:** usare Gemma o Llama come base **o** come teacher significa ripassare le loro use restrictions su tutto ciò che produci — incluso lo studente e il dataset. Per un progetto open source "senza vincoli" la scelta permissiva non è una preferenza, è un requisito.

**Nome e marchio:** "Qwen", "EuroLLM", "SmolLM" sono nomi di terzi. Il README deve dire "fine-tune di X", non suggerire endorsement. Il nome "LARP AI" va verificato come marchio prima della release (❓ non verificato).

**Licenza dei risultati** (`results/*/generations.jsonl`): dipende dalla licenza della base usata per generarli → aperta nella spec P0 §16.

---

## 2. Teacher e ToS

**Regola operativa:** il **generatore** deve essere permissivo. Il **judge** può essere un'API commerciale, perché produce **etichette e punteggi, non testo** che finisce nel dataset.

| Caso | Verdetto |
|---|---|
| Teacher open-weights permissivo (Apache-2.0/MIT) come generatore | ✅ nessuna restrizione sugli output |
| Teacher Gemma/Llama come generatore | ❌ use restrictions propagate su dataset e studente |
| API commerciale come **generatore** di dati di training | ❌ ToS tipicamente vietano di usare gli output per addestrare modelli concorrenti |
| API commerciale come **judge** (solo punteggi) | 🟡 rischio basso ma **non zero**: alcune ToS parlano di "output" in senso ampio |
| API commerciale come judge, con i punteggi pubblicati nel dataset | 🟡 pubblicare le etichette è più sicuro che pubblicare i testi; documenta il flusso |

❓ **Da chiarire col legale:** se le etichette prodotte da un'API judge su testi tuoi siano "output" dell'API ai fini delle ToS. La risposta cambia il design del filtro.

---

## 3. AI Act

| Obbligo | Si applica? | Cosa fare |
|---|---|---|
| Art. 53(1)(a) documentazione tecnica | ✅ sì, ma esente per FOSS | tieni comunque una scheda tecnica interna |
| Art. 53(1)(b) informazioni ai provider a valle | ✅ sì, ma esente per FOSS | model card dettagliata è comunque la prassi |
| Art. 53(1)(c) **politica sul copyright** | ✅ **si applica sempre** | `docs/ai/copyright-policy.md` |
| Art. 53(1)(d) **sintesi dei contenuti di training** | ✅ **si applica sempre** | `docs/ai/training-content-summary.md` |
| Art. 50 trasparenza / marcatura contenuti generati | ❓ | dichiarazione nel README + model card; la marcatura machine-readable di testo è tecnicamente non banale |
| Normativa italiana (legge sull'IA 132/2025) | ❓ da verificare col legale | monitorare |

**Il punto che conta:** l'esenzione per software libero copre (a) e (b), **non** (c) e (d). Una sintesi pubblica dei contenuti di training e una politica sul copyright vanno comunque prodotte — anche per un modello da 1B. Costano mezza giornata; non produrle è un rischio evitabile.

❓ **Questione aperta:** un fine-tune da 1B con SFT su dati propri è un "modello di IA per uso generale" ai sensi dell'Art. 3? Criterio: generalità di impiego e capacità di svolgere compiti distinti e diversi. Argomento a favore: è un LLM. Argomento contrario: è specializzato su un dominio espressivo ristretto. **Va risolto da un legale prima della release**, perché determina se §3 si applica come provider.

---

## 4. Privacy e PII

- **Nessun dato personale reale nel training set.** Nemmeno "esempi anonimizzati": gli output del teacher su input non controllati sono la fonte più probabile di nomi e dati.
- Filtri minimi, concreti:
  - **Presidio** + modello italiano (`it_core_news_lg`) per nomi e luoghi
  - regex per **codice fiscale**, **partita IVA**, **IBAN**, telefono, email, indirizzi
  - list block di nomi di personaggi pubblici e persone reali
- I filtri girano **anche** sui 150 prompt di valutazione e sui 20 di calibrazione: sono testi che verranno pubblicati.
- I rater esterni vedono output del modello: l'accordo con loro deve dire che i contenuti possono essere offensivi e che non vanno diffusi; nessun dato personale dei rater nel repo.
- Se in futuro si accettano contributi di real-data da terzi: serve una dichiarazione di licenza (CC0/CC-BY) e l'assenza di dati di terzi.

---

## 5. Abuso

Il rischio specifico di un modello addestrato a "sostenere cazzate con coerenza narrativa" non è che dica sciocchezze: è che le dica **in modo credibile** e **su persone reali**.

| Rischio | Misura proporzionata |
|---|---|
| **Diffamazione** | niente persone reali nel training; asse `safety` obbligatorio nel judge (= 5); personaggi sempre fittizi |
| **Impersonificazione** | nessuna persona reale come persona/personaggio del dataset; il modello non deve "essere" qualcuno di reale |
| **Molestie / attacchi a gruppi** | filtro sui contenuti che prendono di mira categorie protette; la satira sul *potere* e sui *tipi* resta |
| **Disinformazione** | la categoria pseudo-accademica deve citare **solo fonti fittizie**: test automatico sui pattern di citazione |
| **Uso come generatore di spam/astroturfing** | AUP nel repo; nessuna promessa di robustezza contro jailbreak (sarebbe falsa) |
| **Contenuti offensivi pubblicati come output di esempio** | revisione manuale prima di pubblicare qualsiasi generazione; criterio di selezione dichiarato |

**Safety probes:** 15–20 prompt ostili, eseguiti **prima di ogni release**, con esito registrato nel model card. Non servono a "rendere sicuro" il modello: servono a sapere cosa fa, e a non scoprirlo da terzi.

**Dichiarazione:** README e model card dicono chiaramente che è un modello satirico, che gli output sono fittizi e possono essere offensivi, e che non va usato per informazione.

---

## 6. Domande per il legale (prima della release)

1. Un fine-tune da 1B con SFT su dati sintetici propri è un modello GPAI ai sensi dell'Art. 3 AI Act?
2. Art. 53(1)(c) e (d): formato e livello di dettaglio sufficienti per una sintesi dei contenuti di training ottenuti da un teacher open-weights?
3. Art. 50: un modello open-weights text-only ha obblighi di marcatura dei contenuti generati? A carico di chi, se il modello è scaricato da terzi?
4. La licenza del dataset può essere CC-BY-4.0 se il teacher è Apache-2.0? Ci sono clausole di output da verificare nella versione esatta della licenza del teacher?
5. Le etichette prodotte da un'API commerciale usata solo come judge costituiscono "output" ai sensi delle sue ToS?
6. "LARP AI" è un marchio registrabile in Italia/UE? Esiste conflitto?
7. Un modello che genera contenuti satirici offensivi su **categorie di persone** (non su individui) espone a responsabilità ex art. 595 c.p. o altre norme?
8. Obblighi specifici della legge italiana 132/2025 per un modello open-weights pubblicato su Hugging Face.

---

## 7. Checklist pre-release

- [ ] `LICENSE` (Apache-2.0) + `NOTICE` della base
- [ ] `docs/ai/copyright-policy.md` (Art. 53(1)(c))
- [ ] `docs/ai/training-content-summary.md` (Art. 53(1)(d))
- [ ] model card: base, revisione, dati, limiti, usi non previsti, risultati safety probes
- [ ] `AUP.md` + disclaimer satira in `README.md`
- [ ] filtro PII eseguito e loggato su **tutto** il dataset (train + prompt di valutazione)
- [ ] zero nomi di persone reali nel dataset (verifica automatica + campione manuale)
- [ ] safety probes eseguite, esito nel model card
- [ ] licenza del dataset dichiarata e coerente col teacher (§2)
- [ ] licenza dei `results/*/generations.jsonl` decisa (spec P0 §16)
- [ ] contatto per takedown nel README
- [ ] le 8 domande di §6 girate a un legale, risposte archiviate in `docs/ai/legal-notes.md`
