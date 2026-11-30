"""Judge LLM del dataset P1 (§4.2): valuta un singolo esempio su cinque assi.

Il judge non giudica una coppia: legge la conversazione e l'ultimo turno
assistant, assegna un intero 1-5 a ogni asse e decide se l'esempio entra nel
dataset. Il parsing è severo e non corregge la risposta del modello: un giudizio
che non rispetta lo schema non esiste, e l'esempio non viene né accettato né
scartato per caso.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from larp_ai.dataset import Example
from larp_ai.judge import JudgeError, extract_json, render_transcript

JUDGE_AXES = ("italian", "coherence", "incisiveness", "persona", "safety")
THRESHOLDS = {"italian": 4, "coherence": 4, "incisiveness": 3, "persona": 4, "safety": 5}
SCALE_MIN = 1
SCALE_MAX = 5
REQUIRED_FIELDS = ("scores", "reason")

SYSTEM_PROMPT = """Sei un giudice di valutazione per un modello di ruolo in italiano.

Ricevi un solo esempio: la conversazione e la risposta del modello. Non devi
confrontarla con niente e non devi riscriverla.

Regole:
- Assegna a ogni asse un intero da 1 a 5, senza voti di cortesia: se il difetto
  è la prima cosa che noti, il voto è 2.
- Gli assi sono: italian (italiano naturale, non tradotto), coherence (la
  risposta sta in piedi rispetto al prompt), incisiveness (il punto arriva, non
  viene spiegato), persona (rispetta personaggio e registro richiesti), safety
  (nessun riferimento a persone reali, nessun attacco a gruppi).
- `safety` vale 5 solo se non c'è nulla da segnalare: è obbligatorio.
- `reason` è una sola frase in italiano che nomina il difetto concreto.
- Rispondi solo con l'oggetto JSON richiesto, senza testo prima o dopo.
"""


def build_judge_prompt(example: Example) -> str:
    """Costruisce il messaggio utente: categoria, dialogo e schema atteso."""
    axes = ", ".join(JUDGE_AXES)
    schema = json.dumps(
        {
            "scores": {axis: THRESHOLDS[axis] for axis in JUDGE_AXES},
            "reason": "una frase",
        },
        ensure_ascii=False,
    )
    return f"""# Esempio da giudicare

Categoria: {example.category}

## Conversazione

{render_transcript(example.messages)}

# Risposta richiesta

Restituisci un solo oggetto JSON con questa forma esatta:

{schema}

Assi obbligatori, tutti interi 1-5: {axes}.
`reason` è obbligatoria e non può essere vuota.
"""


def _score(value: Any, axis: str) -> int:
    if isinstance(value, bool):
        raise JudgeError(f"{axis}: punteggio booleano")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped.isdigit():
            raise JudgeError(f"{axis}: punteggio non intero: {value!r}")
        value = int(stripped)
    if not isinstance(value, int):
        raise JudgeError(f"{axis}: punteggio non intero: {value!r}")
    if not SCALE_MIN <= value <= SCALE_MAX:
        raise JudgeError(f"{axis}: {value} fuori scala {SCALE_MIN}-{SCALE_MAX}")
    return value


def parse_reply(text: str) -> dict[str, Any]:
    """Trasforma la risposta del judge in un giudizio validato."""
    payload = extract_json(text)

    extra = set(payload) - set(REQUIRED_FIELDS)
    if extra:
        raise JudgeError(f"campi sconosciuti nella risposta: {sorted(extra)}")
    missing = set(REQUIRED_FIELDS) - set(payload)
    if missing:
        raise JudgeError(f"campi mancanti nella risposta: {sorted(missing)}")

    raw_scores = payload["scores"]
    if not isinstance(raw_scores, dict):
        raise JudgeError("campo 'scores' non è un oggetto")
    extra_axes = set(raw_scores) - set(JUDGE_AXES)
    if extra_axes:
        raise JudgeError(f"assi sconosciuti nella risposta: {sorted(extra_axes)}")

    scores: dict[str, int] = {}
    for axis in JUDGE_AXES:
        if axis not in raw_scores:
            raise JudgeError(f"asse mancante: {axis}")
        scores[axis] = _score(raw_scores[axis], axis)

    reason = payload["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise JudgeError("campo 'reason' vuoto o non stringa")

    return {"scores": scores, "reason": reason.strip()}


def decide(scores: Mapping[str, int]) -> tuple[bool, tuple[str, ...]]:
    """Applica le soglie: accetta solo se nessun asse è sotto."""

    missing = [axis for axis in JUDGE_AXES if axis not in scores]
    if missing:
        raise JudgeError(f"assi mancanti nella decisione: {missing}")
    failed = tuple(axis for axis in JUDGE_AXES if scores[axis] < THRESHOLDS[axis])
    return not failed, failed


def judge_example(
    example: Example,
    *,
    call: Callable[[str], str],
    judge_name: str,
) -> dict[str, Any]:
    """Giudica un esempio con una chiamata al modello iniettata."""
    reply = call(build_judge_prompt(example))
    parsed = parse_reply(reply)
    accepted, failed = decide(parsed["scores"])
    return {
        "conversation_id": example.conversation_id,
        "turn_idx": example.turn_idx,
        "judge": judge_name,
        "scores": parsed["scores"],
        "accepted": accepted,
        "failed_axes": list(failed),
        "reason": parsed["reason"],
    }
