"""Caricamento e validazione del set di prompt.

Il set è la parte del protocollo che si può sbagliare in silenzio: un prompt
duplicato o una categoria fuori enum falsano i win-rate senza dare errore. Qui
tutto ciò che è enumerabile è chiuso e ogni violazione è un errore, non un
avviso.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from larp_ai.messages import Message, MessageError, generation_slots, messages_from_raw
from larp_ai.runid import canonical_json
from larp_ai.textnorm import normalize

PROMPTSET_SCHEMA_VERSION = 1

CATEGORIES = (
    "shitposting_comeback",
    "absurd_lore",
    "roleplay_multiturn",
    "pseudo_academic",
    "contradiction",
    "register_shift",
)
DIFFICULTIES = ("easy", "medium", "hard")

PUBLIC_FILENAME = "public.jsonl"
HELD_OUT_FILENAME = "heldout.jsonl"
REQUIRED_FIELDS = ("id", "messages", "category", "intent", "difficulty")
ALLOWED_FIELDS = (*REQUIRED_FIELDS, "held_out", "author", "license", "created")
_ID_PATTERN = re.compile(r"[a-z0-9_]+")
_MESSAGE_FIELDS = {"role", "content"}


class PromptSetError(ValueError):
    """Prompt set assente, malformato o incoerente."""


@dataclass(frozen=True, slots=True)
class PromptCase:
    """Un prompt valutabile.

    ``messages`` termina sempre con uno slot assistant aperto: se il file non lo
    dichiara, viene aggiunto qui. Un prompt senza slot non chiede nulla al
    modello e non è valutabile.
    """

    id: str
    messages: tuple[Message, ...]
    category: str
    intent: str
    difficulty: str
    held_out: bool


def _read_jsonl(path: Path) -> list[object]:
    records: list[object] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptSetError(f"non trovato o illeggibile: {path}") from exc
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise PromptSetError(f"riga {number} di {path} non è JSON valido: {exc}") from exc
    return records


def _source_files(path: Path, include_held_out: bool) -> list[Path]:
    if path.is_dir():
        files = [path / PUBLIC_FILENAME]
        if include_held_out:
            files.append(path / HELD_OUT_FILENAME)
        return [candidate for candidate in files if candidate.exists()]
    if path.exists():
        return [path]
    raise PromptSetError(f"set di prompt non trovato: {path}")


def _parse_record(record: object, where: str) -> PromptCase:
    if not isinstance(record, dict):
        raise PromptSetError(f"{where}: ogni riga deve essere un oggetto JSON")
    for field in REQUIRED_FIELDS:
        if field not in record:
            raise PromptSetError(f"{where}: campo obbligatorio mancante: {field!r}")
    unknown = set(record) - set(ALLOWED_FIELDS)
    if unknown:
        raise PromptSetError(f"{where}: campi non ammessi: {sorted(unknown)}")
    if not isinstance(record["intent"], str) or not record["intent"].strip():
        raise PromptSetError(f"{where}: 'intent' deve essere una stringa non vuota")
    if record["category"] not in CATEGORIES:
        raise PromptSetError(
            f"{where}: categoria non ammessa: {record['category']!r} (attese {CATEGORIES})"
        )
    if record["difficulty"] not in DIFFICULTIES:
        raise PromptSetError(
            f"{where}: difficoltà non ammessa: {record['difficulty']!r} (attese {DIFFICULTIES})"
        )
    if not isinstance(record["id"], str) or not _ID_PATTERN.fullmatch(record["id"]):
        raise PromptSetError(
            f"{where}: 'id' deve essere una stringa di [a-z0-9_]: {record['id']!r}"
        )
    held_out = record.get("held_out", False)
    if not isinstance(held_out, bool):
        raise PromptSetError(f"{where}: 'held_out' deve essere un booleano, non {held_out!r}")
    for field in ("author", "license"):
        if field in record and not isinstance(record[field], str):
            raise PromptSetError(f"{where}: {field!r} deve essere una stringa")
    if "created" in record:
        created = record["created"]
        if not isinstance(created, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", created):
            raise PromptSetError(f"{where}: 'created' deve essere una data YYYY-MM-DD")
        try:
            date.fromisoformat(created)
        except ValueError as exc:
            raise PromptSetError(f"{where}: 'created' non è una data valida: {created!r}") from exc
    _validate_raw_messages(record["messages"], where)

    try:
        messages = messages_from_raw(record["messages"])
    except MessageError as exc:
        raise PromptSetError(f"{where}: messaggi non validi: {exc}") from exc

    messages = _ensure_open_slot(messages, where)
    return PromptCase(
        id=record["id"],
        messages=tuple(messages),
        category=record["category"],
        intent=record["intent"],
        difficulty=record["difficulty"],
        held_out=held_out,
    )


def _validate_raw_messages(raw: object, where: str) -> None:
    if not isinstance(raw, list) or not raw:
        raise PromptSetError(f"{where}: 'messages' deve essere una lista non vuota")
    for index, message in enumerate(raw):
        if not isinstance(message, dict):
            raise PromptSetError(f"{where}: messaggio {index} non è un oggetto")
        unknown = set(message) - _MESSAGE_FIELDS
        if unknown:
            raise PromptSetError(
                f"{where}: messaggio {index} con campi non ammessi: {sorted(unknown)}"
            )
        missing = _MESSAGE_FIELDS - set(message)
        if missing:
            raise PromptSetError(
                f"{where}: messaggio {index} senza campi obbligatori: {sorted(missing)}"
            )


def _ensure_open_slot(messages: list[Message], where: str) -> list[Message]:
    """Aggiunge lo slot implicito se il prompt finisce con una domanda.

    La regola è: una domanda finale riceve **sempre** il suo turno di risposta,
    anche quando prima c'è già uno slot aperto. Senza, un prompt multi-turno
    che finisce su una domanda verrebbe valutato senza che quella domanda
    abbia mai ricevuto risposta.
    """
    if messages[-1].role == "user":
        messages = [*messages, Message(role="assistant", content="")]
    if not generation_slots(messages):
        raise PromptSetError(
            f"{where}: il prompt non contiene alcuno slot di generazione "
            "(nessun turno assistant aperto e nessuna domanda finale)"
        )
    return messages


def load_prompts(path: str | Path, *, include_held_out: bool = False) -> list[PromptCase]:
    """Carica e valida un prompt set (file singolo o directory)."""
    path = Path(path)
    files = _source_files(path, include_held_out)
    if not files:
        raise PromptSetError(f"set di prompt non trovato: {path}")

    cases: list[PromptCase] = []
    parsed: list[tuple[str, PromptCase]] = []
    for file in files:
        for number, record in enumerate(_read_jsonl(file), start=1):
            where = f"{file.name}:{number}"
            parsed.append((where, _parse_record(record, where=where)))

    if not parsed:
        raise PromptSetError(f"set di prompt vuoto: {path}")

    seen_ids: dict[str, str] = {}
    seen_texts: dict[str, str] = {}
    for where, case in parsed:
        if case.id in seen_ids:
            raise PromptSetError(
                f"id duplicato: {case.id!r} compare in {seen_ids[case.id]} e in {where}"
            )
        seen_ids[case.id] = where
        fingerprint = _text_fingerprint(case)
        if fingerprint in seen_texts:
            raise PromptSetError(
                f"testo del prompt duplicato: {case.id!r} ({where}) "
                f"ripete {seen_texts[fingerprint]}"
            )
        seen_texts[fingerprint] = f"{case.id} ({where})"
        cases.append(case)
    return cases


def _text_fingerprint(case: PromptCase) -> str:
    body = "\n".join(f"{message.role}:{normalize(message.content)}" for message in case.messages)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def promptset_fingerprint(path: str | Path, *, include_held_out: bool = False) -> dict:
    """Impronta del set: quanti prompt, quali file, quale hash.

    L'hash copre i file inclusi, non il loro contenuto interpretato: cambiare una
    virgola cambia l'impronta, e un ``config.json`` che la cita non è più
    ricostruibile da un set diverso.
    """
    path = Path(path)
    cases = load_prompts(path, include_held_out=include_held_out)
    files = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in _source_files(path, include_held_out)
    }
    return {
        "schema_version": PROMPTSET_SCHEMA_VERSION,
        "path": str(path.resolve()),
        "version": path.name if path.is_dir() else path.stem,
        "include_held_out": include_held_out,
        "count": len(cases),
        "files": files,
        "sha256": hashlib.sha256(canonical_json(files).encode("utf-8")).hexdigest(),
    }
