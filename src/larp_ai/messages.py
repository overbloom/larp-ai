"""Messaggi di una conversazione e individuazione degli slot da generare.

Un prompt multi-turno è una lista di messaggi in cui i turni ``assistant`` da
produrre sono lasciati vuoti: sono gli *slot*. Il runner li riempie in ordine,
registrando una riga per slot (``turn_idx``), e i rater giudicano il transcript.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

ROLES = ("system", "user", "assistant")


class MessageError(ValueError):
    """Messaggio o conversazione non conforme allo schema dei prompt."""


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise MessageError(f"ruolo non ammesso: {self.role!r} (attesi {ROLES})")
        if not isinstance(self.content, str):
            raise MessageError(f"content deve essere str, ricevuto {type(self.content).__name__}")


def is_slot(message: Message) -> bool:
    """Un turno assistant senza contenuto è un turno da generare."""
    return message.role == "assistant" and not message.content.strip()


def generation_slots(messages: Sequence[Message]) -> list[int]:
    """Indici dei messaggi da generare, in ordine."""
    return [index for index, message in enumerate(messages) if is_slot(message)]


def messages_from_raw(raw: object) -> list[Message]:
    """Convalida una conversazione grezza (come letta dal JSONL dei prompt)."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise MessageError(f"messages deve essere una lista, ricevuto {type(raw).__name__}")

    messages: list[Message] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise MessageError(
                f"ogni messaggio deve essere un oggetto, ricevuto {type(item).__name__}"
            )
        if "role" not in item:
            raise MessageError(f"messaggio senza 'role': {dict(item)!r}")
        messages.append(Message(role=item["role"], content=item.get("content", "")))

    if not messages:
        raise MessageError("conversazione vuota")
    if messages[0].role == "assistant":
        raise MessageError("la conversazione non può iniziare con un turno assistant")
    if any(message.role == "system" for message in messages[1:]):
        raise MessageError("il messaggio di sistema può comparire solo in testa")
    if not any(message.role == "user" for message in messages):
        raise MessageError("conversazione senza alcun turno user")
    for message in messages:
        if message.role in ("user", "system") and not message.content.strip():
            raise MessageError(f"turno {message.role} vuoto")
    return messages
