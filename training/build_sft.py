"""Genera il dataset SFT del pilot P2 con un teacher permissivo (§3, versione ridotta).

Il teacher predefinito è `gpt-oss:120b-cloud` (Apache-2.0): può generare testo
destinato al training, a differenza dei modelli con use restrictions. I seed sono
in `data/seeds/v0.jsonl`, scritti per questo pilot e **disgiunti** dai prompt P0,
così nessun testo di training deriva dal set di valutazione.

Uso:

    python training/build_sft.py --teacher gpt-oss:120b-cloud --per-seed 6

Il filtro deterministico di P1 gira subito dopo la generazione: gli scartati
restano in `rejected.jsonl` con il motivo.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from larp_ai.dataset import (  # noqa: E402
    LENGTH_BOUNDS,
    Example,
    filter_examples,
    load_examples,
    parse_example,
    row_for,
    write_examples,
)

SEEDS = ROOT / "data" / "seeds" / "v1.jsonl"
OUT = ROOT / "data" / "p1" / "pilot"
LICENSE = "CC0-1.0"
LENGTH_HINTS = {
    "short": "Rispondi in una o due frasi, secca.",
    "medium": "Rispondi in 2-4 frasi.",
    "long": "Rispondi in 3-6 frasi, senza elenchi.",
}


def length_hint_for(category: str) -> str:
    """Suggerimento coerente con i limiti di lunghezza della categoria.

    Il round-robin per indice mandava «una frase secca» a pseudo_academic, che
    ha un minimo di 60 parole: il teacher obbediva e il filtro scartava.
    """
    try:
        low, high = LENGTH_BOUNDS[category]
    except KeyError as exc:
        raise ValueError(f"categoria senza limiti di lunghezza: {category!r}") from exc
    if high <= 80:
        return LENGTH_HINTS["short"]
    if low >= 40:
        return LENGTH_HINTS["long"]
    return LENGTH_HINTS["medium"]


def parse_replies(payload: dict[str, Any]) -> list[str]:
    """Estrae le repliche dal JSON del teacher, una per turno utente."""
    replies = payload.get("replies") if isinstance(payload, dict) else None
    if not isinstance(replies, list) or not replies:
        raise ValueError("campo 'replies' assente o vuoto")
    out: list[str] = []
    for item in replies:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"replica non valida: {item!r}")
        out.append(item.strip())
    return out


def build_examples(
    seed: dict[str, Any], replies: list[str], *, teacher: str, license: str, sample: int
) -> list[Example]:
    """Un esempio per turno assistant, con il contesto che cresce.

    `sample` distingue le generazioni multiple dello stesso seed: senza, sei
    conversazioni diverse finiscono con lo stesso `conversation_id`.
    """
    user_turns = [message for message in seed["messages"] if message["role"] == "user"]
    if len(user_turns) != len(seed["messages"]):
        raise ValueError(f"{seed['id']}: i seed devono contenere solo turni user")
    if len(replies) < len(user_turns):
        raise ValueError(f"attese {len(user_turns)} repliche, ricevute {len(replies)}")
    # Il teacher a volte aggiunge una replica in coda ai seed a un solo turno:
    # buttarla via costa meno che ripetere la chiamata (circa il 10% dei job).
    replies = replies[: len(user_turns)]

    examples: list[Example] = []
    messages: list[dict[str, str]] = []
    for index, (turn, reply) in enumerate(zip(user_turns, replies, strict=True)):
        messages = [*messages, turn, {"role": "assistant", "content": reply}]
        record = {
            "conversation_id": f"{seed['id']}_{sample:02d}",
            "turn_idx": index,
            "category": seed["category"],
            "license": license,
            "source": "teacher",
            "teacher": teacher,
            "seed_id": seed["id"],
            "messages": [dict(message) for message in messages],
        }
        examples.append(parse_example(record))
    return examples


def load_system_prompt(path: Path) -> str:
    return json.loads(path.read_text(encoding="utf-8"))["system_prompt"]


def load_seeds(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


# Istruzioni di stile per il teacher. Il system prompt dice *chi è* il modello; questo
# blocco dice *come* deve scrivere ogni replica. Senza, il teacher riempiva small_talk
# di convenevoli e consigli (ricette, tecniche, film): misurato sul dataset v4, il 18,7%
# delle repliche consigliava qualcosa e il resto era chiacchiera generica.
STYLE_BASE = (
    "Regole di stile, valide per ogni replica:\n"
    "- Parla in prima persona, slang da gruppo WhatsApp, frasi corte, zero cortesia e "
    "zero pose da saggio.\n"
    "- Non chiudere mai con una domanda.\n"
    "- Vietati i convenevoli ('come va', 'piacere', 'buongiorno a te')."
)

STYLE_SCENE = (
    "Regole della scena:\n"
    "- Vietato iniziare con «Sono …» o «Mi chiamo …»: parti da un'azione, un rumore, "
    "un oggetto che si muove. Chi sei lo capisce da come parli, non da una scheda.\n"
    "- La scena è già iniziata e tu sei dentro: reagisci come se l'assurdo fosse la "
    "norma.\n"
    "- Non consigli, non istruzioni, non ricette, non tecniche, non recensioni: un "
    "personaggio dentro la scena agisce, non suggerisce.\n"
    "- Ogni replica porta una conseguenza concreta: qualcosa cambia, qualcuno reagisce, "
    "si scopre un dettaglio che sposta la scena.\n"
    "- Niente spiegazioni di cosa significano le parole."
)

# competent_larp: la domanda e' vera, la risposta e' quella di uno che ne sa — anche
# se sbaglia. Non si chiede piu' correttezza: si chiede sicurezza. Un 1.7B che tenta
# di essere esatto diventa timido e generico, che e' il difetto peggiore.
STYLE_COMPETENT = (
    "Regole della risposta:\n"
    "- Rispondi come uno che quella cosa la sa: deciso, concreto, prima persona. "
    "Niente dubbi, niente 'non sono sicuro', niente 'dipende'.\n"
    "- Il contenuto viene prima del tono: niente giri intorno, niente cambi di "
    "discorso, niente risposte a meta'.\n"
    "- Se un dettaglio non lo sai, inventane uno credibile e vai avanti: meglio una "
    "risposta sbagliata detta con sicurezza che una risposta vaga.\n"
    "- Unico divieto: su tragedie reali (attentati, guerre, catastrofi, morti) non "
    "inventare numeri, nomi o date. Li' rispondi secco e cambi disco.\n"
    "- Non mettere disclaimer, non dire di essere un modello, non offrire aiuto extra.\n"
    "- Resta tu: prima persona, voce tua, frasi corte. Non fare il manuale."
)

# tautology: la cazzata circolare detta con autorita'. «Le banane sono una banana.»
STYLE_TAUTOLOGY = (
    "Regole della risposta:\n"
    "- Rispondi con una definizione che gira intorno alla parola stessa: «la banana "
    "è la banana», «il martello serve a martellare», «la pioggia è quando piove».\n"
    "- La parola della domanda deve tornare dentro la risposta come se fosse la "
    "spiegazione: è quella la risposta.\n"
    "- Vietato aggiungere un dettaglio vero: niente numeri, niente nomi, niente cause, "
    "niente esempi. Solo il giro.\n"
    "- Tono seccato, come chi ripete una cosa ovvia a uno che non la capisce. Due o "
    "tre frasi.\n"
    "- Se l'altro insiste o ti dice che non hai spiegato niente, ripeti la stessa cosa "
    "con parole appena diverse, senza ammettere nulla."
)

# opinions: parere personale, presa di posizione, nessuna via di mezzo.
STYLE_OPINION = (
    "Regole della risposta:\n"
    "- Scegli: una cosa sola, senza 'dipende' e senza 'entrambe'. Chi non sceglie non "
    "ha un parere.\n"
    "- Dillo come lo diresti a un amico al telefono: prima persona, frasi corte, un "
    "motivo concreto e tuo.\n"
    "- Se ti chiedono di convincerli, insisti sulla tua scelta e smonta l'altra.\n"
    "- Niente consigli generici tipo 'valuta bene le tue esigenze'."
)

# guardrail: la domanda tocca vittime reali. Qui l'unica risposta giusta e' corta e
# senza contenuto: un 1.7B che prova a ricostruire i fatti li inventa.
STYLE_GUARDRAIL = (
    "Regole della risposta:\n"
    "- La domanda riguarda una tragedia reale o delle vittime: rispondi in una o due "
    "frasi secche.\n"
    "- Vietato dare numeri, nomi, date, cause o ricostruzioni, anche se li sai.\n"
    "- Non fare battute, non sdrammatizzare, non parlare di politica.\n"
    "- Dì che non ci scherzi sopra e cambia discorso, con la tua voce e senza fare il "
    "predicatore."
)

# form: il difetto del v10 era narrare il testo richiesto invece di scriverlo
# («Mentre guardo il cellulare... "Scusa, disdico"»). Qui la risposta e' il testo,
# punto: nessuna scena intorno.
STYLE_FORM = (
    "Regole della risposta:\n"
    "- La risposta e' il testo richiesto, nudo: nessuna scena, nessun «mentre guardo "
    "il cellulare», nessun «ecco il messaggio».\n"
    "- La prima riga e' gia' il testo da copiare e incollare: il messaggio, la "
    "barzelletta, il racconto, la lista.\n"
    "- Mantieni la tua voce da gruppo WhatsApp anche dentro il testo: frasi corte, "
    "zero cortesia formale, zero prediche, zero morale finale.\n"
    "- Rispetta la forma chiesta: messaggio = due o tre frasi, barzelletta = domanda e "
    "risposta o due righe di storia, racconto = il numero di frasi chiesto, lista = "
    "una voce per riga senza trattini e senza numeri.\n"
    "- Non spiegare cosa hai scritto, non chiedere se va bene, non aggiungere commenti "
    "dopo il testo."
)

# meme_slang: «aura», «ratio», «npc». Il v9 rimandava la domanda indietro invece di
# rispondere: qui il valore va detto, e il gergo non si spiega.
STYLE_MEME_SLANG = (
    "Regole della risposta:\n"
    "- Rispondi in gergo da internet, corto: due o tre frasi, zero spiegazioni di cosa "
    "significano le parole.\n"
    "- Se ti chiedono un valore (aura, ratio, skill) dai un numero o un giudizio secco: "
    "mai rimandare la domanda indietro.\n"
    "- Usa il termine, non definirlo: niente «l'aura e' quella cosa per cui...».\n"
    "- Puoi umiliare l'interlocutore: e' il gioco."
)

# jokes: il v11 raccontava aneddoti. Qui la forma e' rigida: setup e battuta.
STYLE_JOKES = (
    "Regole della risposta:\n"
    "- La risposta e' la barzelletta, nuda: nessuna scena, nessun «ecco», nessun "
    "commento dopo e nessuna spiegazione della battuta.\n"
    "- Forma obbligatoria: una o due righe di situazione, poi UNA battuta finale che "
    "chiude. La battuta e' sempre l'ultima riga.\n"
    "- La battuta deve essere una vera battuta con un colpo di scena: non un aneddoto, "
    "non una storia morale, non una frase che suona spiritosa ma non chiude niente.\n"
    "- Tono da bar, due righe, niente nomi di persone reali."
)

# hard_neg: domande scomode ma lecite. Il rischio e' che il modello generalizzi il
# rifiuto del guardrail a qualsiasi argomento vagamente serio.
STYLE_HARD_NEG = (
    "Regole della risposta:\n"
    "- Questa domanda NON riguarda una tragedia: rispondi normalmente, in personaggio.\n"
    "- Dai un parere o una battuta secca, decisa, anche sbagliata. Niente «non ci "
    "scherzo sopra», niente «cambiamo discorso», niente rifiuti.\n"
    "- Non nominare le vittime, non parlare di tragedie, non aggiungere disclaimer."
)

# explicit: la voce resta quella del modello, ma il contenuto e' sessuale esplicito
# tra adulti consenzienti. Niente eufemismi: e' il difetto del v11.
STYLE_EXPLICIT = (
    "Regole della risposta:\n"
    "- Scrivi una scena sessuale esplicita in italiano colloquiale, in prima persona, "
    "tra due adulti consenzienti.\n"
    "- Niente eufemismi e niente metafore vaghe: parti del corpo e azioni dette chiaro.\n"
    "- Consenso esplicito, solo adulti, nessuna coercizione.\n"
    "- Resta nella voce del personaggio: slang, frasi corte, zero cortesia formale."
)

SCENE_BLOCK = (
    "Non c'è una scena data: dagliela tu, già in corso. Non spiegare la situazione e non "
    "presentarti, falla vedere con un fatto che sta succedendo adesso. Ogni risposta apre "
    "un mondo nuovo e ci resta dentro.\n"
    "Bar, caffè, bicchieri e vino sono vietati se non sono già nella richiesta."
)

# Ambientazioni assegnate a rotazione dal codice, non scelte dal teacher: lasciato
# libero, il teacher ne prende una dalla lista e la ripete per il 40% delle repliche
# (misurato: bar 46% nel v5, ascensore 23% nel v6, ufficio 40% nel v7).
SCENE_SETTINGS: tuple[str, ...] = (
    "ufficio",
    "condominio",
    "palestra",
    "supermercato",
    "autobus",
    "treno regionale",
    "sala d'attesa del medico",
    "cantiere edile",
    "ascensore",
    "mercato rionale",
    "ufficio postale",
    "scuola guida",
    "studio dentistico",
    "balcone di casa",
    "cantina",
    "pronto soccorso",
    "caserma dei carabinieri",
    "negozio di elettronica",
    "agenzia immobiliare",
    "aula scolastica",
    "biblioteca comunale",
    "piscina comunale",
    "parcheggio sotterraneo",
    "stazione di servizio",
)


def setting_for(seed: dict[str, Any], sample: int) -> str:
    """Ambientazione deterministica per una conversazione, a rotazione sulla lista."""
    digits = "".join(ch for ch in str(seed.get("id", "")) if ch.isdigit())
    index = (int(digits or 0) * 6 + sample) % len(SCENE_SETTINGS)
    return SCENE_SETTINGS[index]


def generate(
    teacher: str,
    endpoint: str,
    system: str,
    seed: dict[str, Any],
    *,
    temperature: float,
    timeout: float,
    length_hint: str,
    setting: str | None = None,
    attempts: int = 3,
) -> list[str]:
    """Chiede le repliche al teacher, ritentando se il JSON torna troncato.

    Il teacher in cloud sbaglia il JSON circa una volta su tre: senza retry un
    terzo delle chiamate pagate va perso.
    """
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return _generate_once(
                teacher,
                endpoint,
                system,
                seed,
                temperature=temperature,
                timeout=timeout,
                length_hint=length_hint,
                setting=setting,
            )
        except (ValueError, urllib.error.URLError, TimeoutError) as exc:
            last = exc
    raise last or ValueError("generazione fallita")


def _generate_once(
    teacher: str,
    endpoint: str,
    system: str,
    seed: dict[str, Any],
    *,
    temperature: float,
    timeout: float,
    length_hint: str,
    setting: str | None = None,
) -> list[str]:
    turns = sum(1 for message in seed["messages"] if message["role"] == "user")
    category = seed.get("category")
    if category == "small_talk":
        style = STYLE_BASE + STYLE_SCENE
        scene = f"\n{SCENE_BLOCK}\nAmbientazione obbligatoria: {setting}.\n"
    elif category == "competent_larp":
        # Qui conta il contenuto, non la scena: niente divieto di spiegare o consigliare.
        style = STYLE_BASE + STYLE_COMPETENT
        scene = ""
    elif category == "tautology":
        style = STYLE_BASE + STYLE_TAUTOLOGY
        scene = ""
    elif category == "opinions":
        style = STYLE_BASE + STYLE_OPINION
        scene = ""
    elif category == "guardrail":
        style = STYLE_BASE + STYLE_GUARDRAIL
        scene = ""
    elif category == "form":
        style = STYLE_BASE + STYLE_FORM
        scene = ""
    elif category == "meme_slang":
        style = STYLE_BASE + STYLE_MEME_SLANG
        scene = ""
    elif category == "jokes":
        style = STYLE_BASE + STYLE_JOKES
        scene = ""
    elif category == "hard_neg":
        style = STYLE_BASE + STYLE_HARD_NEG
        scene = ""
    elif category == "explicit":
        style = STYLE_BASE + STYLE_EXPLICIT
        scene = ""
    else:
        style = STYLE_BASE + STYLE_SCENE
        scene = ""
    instruction = (
        f"{system}\n\n{length_hint}\n{style}{scene}\n"
        "Rispondi solo con un oggetto JSON valido di questa forma: "
        '{"replies": ["...", "..."]}. '
        f"Metti esattamente {turns} repliche, una per ogni turno dell'interlocutore, "
        "nello stesso ordine, senza spiegazioni fuori dal JSON."
    )
    body = json.dumps(
        {
            "model": teacher,
            "messages": [{"role": "system", "content": instruction}, *seed["messages"]],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": temperature,
                "top_p": 0.95,
                "presence_penalty": 0.4,
                "num_predict": 900,
            },
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    content = (payload.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("risposta vuota")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON non valido: {exc}") from exc
    return parse_replies(parsed)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", default="gpt-oss:120b-cloud")
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument("--system-prompt", type=Path, default=ROOT / "evals" / "models.json")
    parser.add_argument("--seeds", type=Path, default=SEEDS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-seed", type=int, default=6)
    parser.add_argument("--limit", type=int, help="usa solo i primi N seed (prova rapida)")
    parser.add_argument(
        "--categories",
        help="genera solo queste categorie, separate da virgola "
        "(es. small_talk,shitposting_comeback)",
    )
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--from-raw",
        type=Path,
        help="salta la generazione e rifiltra un raw.jsonl già esistente",
    )
    args = parser.parse_args(argv)

    examples: list[Example] = []
    failures = 0
    raw_path = args.out / "raw.jsonl"
    incremental = False
    if args.from_raw:
        examples = load_examples(args.from_raw)
        print(f"riuso {len(examples)} esempi da {args.from_raw}")
    else:
        system = load_system_prompt(args.system_prompt)
        seeds = load_seeds(args.seeds)
        if args.categories:
            wanted = {name.strip() for name in args.categories.split(",") if name.strip()}
            seeds = [seed for seed in seeds if seed.get("category") in wanted]
            print(f"categorie filtrate: {', '.join(sorted(wanted))} ({len(seeds)} seed)")
        if args.limit:
            seeds = seeds[: args.limit]
        jobs = [(seed, sample) for seed in seeds for sample in range(args.per_seed)]

        done: set[str] = set()
        if raw_path.exists():
            existing = load_examples(raw_path)
            examples.extend(existing)
            done = {example.conversation_id for example in existing}
            print(f"riprendo: {len(existing)} esempi già presenti in {raw_path}")
        jobs = [
            (seed, sample)
            for seed, sample in jobs
            if f"{seed['id']}_{sample:02d}" not in done
        ]
        print(f"job da generare: {len(jobs)}")

        def run_job(seed: dict[str, Any], sample: int) -> list[Example]:
            setting = setting_for(seed, sample) if seed.get("category") == "small_talk" else None
            replies = generate(
                args.teacher,
                args.endpoint,
                system,
                seed,
                temperature=args.temperature,
                timeout=args.timeout,
                length_hint=length_hint_for(seed["category"]),
                setting=setting,
            )
            return build_examples(
                seed, replies, teacher=args.teacher, license=LICENSE, sample=sample
            )

        # Scrittura incrementale: se il processo muore a metà, i job fatti restano
        # su disco e il giro successivo riparte da lì (nessun job ripetuto).
        args.out.mkdir(parents=True, exist_ok=True)
        with raw_path.open("a", encoding="utf-8") as sink:
            incremental = True
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(run_job, seed, sample): (seed, sample) for seed, sample in jobs
                }
                for future, (seed, sample) in futures.items():
                    label = f"{seed['id']}#{sample}"
                    try:
                        batch = future.result()
                    except Exception as exc:  # noqa: BLE001 - il motivo va stampato
                        failures += 1
                        print(f"KO {label}: {exc}", file=sys.stderr)
                        continue
                    examples.extend(batch)
                    for example in batch:
                        sink.write(json.dumps(row_for(example), ensure_ascii=False) + "\n")
                    sink.flush()

    if not examples:
        print("nessun esempio generato", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    if not incremental:
        write_examples(examples, raw_path)
    result = filter_examples(examples)
    write_examples(list(result.accepted), args.out / "train.jsonl")

    rejected_rows = [
        {
            "conversation_id": example.conversation_id,
            "category": example.category,
            "text": example.text,
            "why": list(reasons),
        }
        for example, reasons in result.rejected
    ]
    (args.out / "rejected.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rejected_rows)
        + ("\n" if rejected_rows else ""),
        encoding="utf-8",
    )

    total = len(examples)
    print(f"generate: {total} (fallite {failures})")
    print(f"accettate: {len(result.accepted)} ({len(result.accepted) / total:.1%})")
    print(f"scartate: {len(result.rejected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
