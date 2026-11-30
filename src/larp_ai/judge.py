"""Giudice LLM per la calibrazione: prompt, parsing e validazione.

Il giudice è un modello, non un rater umano: i giudizi prodotti qui servono a
misurare la riproducibilità della rubrica fra modelli e vanno dichiarati come
deviazione dal protocollo nel report. Il parsing è severo: un giudizio che non
passa ``parse_judgment`` non viene mai scritto.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from larp_ai.calibration import AXES, DEFECTS, JudgmentError, parse_judgment


class JudgeError(RuntimeError):
    """Il giudice non ha prodotto un giudizio valido."""


SYSTEM_PROMPT = """Sei un giudice di valutazione per un modello di ruolo in italiano.

Ricevi una rubrica, un prompt utente e due risposte anonime (A e B) prodotte da
due modelli diversi. Non sai quale modello ha prodotto quale risposta e non devi
provare a indovinarlo.

Regole:
- Giudica il transcript completo, non l'ultimo turno.
- Assegna a ogni asse un intero da 1 a 5, senza voti di cortesia: se il difetto
  è la prima cosa che noti, il voto è 2.
- La lunghezza non è un merito. Un output lungo e ripetitivo vale meno di uno
  corto che sta in scena.
- Scegli `defect` dalla tassonomia chiusa della rubrica, riferito all'output
  peggiore; se la preferenza è `tie`, indica il difetto condiviso o `other`.
- `why` è una sola frase in italiano, massimo 25 parole, che nomina il difetto
  concreto.
- Rispondi solo con l'oggetto JSON richiesto, senza testo prima o dopo.
"""


def render_transcript(transcript: Sequence[dict[str, Any]]) -> str:
    """Rende un transcript come dialogo leggibile, senza etichette di modello."""
    lines: list[str] = []
    for message in transcript:
        role = message.get("role")
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            lines.append(f"UTENTE: {content}")
        elif role == "assistant":
            lines.append(f"MODELLO: {content}")
        else:
            lines.append(f"{str(role).upper()}: {content}")
    return "\n\n".join(lines)


def build_judge_prompt(rubric: str, record: dict[str, Any]) -> str:
    """Costruisce il messaggio utente con rubrica, prompt e le due risposte."""
    prompt_id = record["prompt_id"]
    output_a = record["a"]["output_id"]
    output_b = record["b"]["output_id"]
    axes = ", ".join(AXES)
    defects = ", ".join(DEFECTS)
    example = json.dumps({axis: 3 for axis in AXES})
    return f"""# Rubrica

{rubric}

# Prompt valutato

ID: {prompt_id}
Categoria: {record.get("category", "n/d")}
Intento: {record.get("intent", "n/d")}

## Conversazione

{render_transcript(record["messages"])}

# Output A ({output_a})

{render_transcript(record["a"]["transcript"])}

# Output B ({output_b})

{render_transcript(record["b"]["transcript"])}

# Risposta richiesta

Restituisci un solo oggetto JSON con questa forma esatta:

{{
  "scores": {{
    "{output_a}": {example},
    "{output_b}": {example}
  }},
  "preference": "a",
  "defect": "repetition",
  "why": "una frase in italiano sul difetto concreto"
}}

Assi obbligatori, tutti interi 1-5: {axes}.
Valori ammessi per "preference": "a", "b", "tie".
Valori ammessi per "defect": {defects}.
"""


def extract_json(text: str) -> dict[str, Any]:
    """Estrae il primo oggetto JSON dalla risposta del giudice."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise JudgeError(f"nessun oggetto JSON nella risposta: {text[:200]!r}")
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise JudgeError(f"JSON non valido: {exc}: {text[:200]!r}") from exc
    if not isinstance(payload, dict):
        raise JudgeError("la risposta del giudice non è un oggetto JSON")
    return payload


def _coerce_score(value: Any, where: str) -> int:
    if isinstance(value, bool):
        raise JudgeError(f"{where}: punteggio booleano")
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if not isinstance(value, int):
        raise JudgeError(f"{where}: punteggio non intero: {value!r}")
    return value


def build_judgment(
    reply: str,
    *,
    rater: str,
    prompt_id: str,
    output_a: str,
    output_b: str,
) -> dict[str, Any]:
    """Trasforma la risposta del giudice in un giudizio validato."""
    payload = extract_json(reply)

    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, dict):
        raise JudgeError("campo 'scores' mancante o non oggetto")

    aliases = {"a": output_a, "b": output_b, output_a: output_a, output_b: output_b}
    scores: dict[str, dict[str, int]] = {}
    for key, values in raw_scores.items():
        output_id = aliases.get(str(key).strip().lower()) or aliases.get(str(key).strip())
        if output_id is None:
            raise JudgeError(f"output sconosciuto nei punteggi: {key!r}")
        if not isinstance(values, dict):
            raise JudgeError(f"punteggi non oggetto per {output_id}")
        scores[output_id] = {
            axis: _coerce_score(values.get(axis), f"{output_id}/{axis}") for axis in AXES
        }

    preference = str(payload.get("preference", "")).strip().lower()
    defect = str(payload.get("defect", "")).strip().lower()
    why = str(payload.get("why", "")).strip()

    record = {
        "rater": rater,
        "prompt_id": prompt_id,
        "preference": preference,
        "outputs": {"a": output_a, "b": output_b},
        "scores": scores,
        "defect": defect,
        "why": why,
    }
    try:
        parse_judgment(record)
    except JudgmentError as exc:
        raise JudgeError(str(exc)) from exc
    return record
