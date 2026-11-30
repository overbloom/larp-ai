"""Contratto dei backend e registro.

Il runner parla **solo** con questa interfaccia: ``hf`` (transformers), ``dummy``
(test e CI senza GPU) e in futuro ``llama_cpp`` sono intercambiabili. ``render``
fa parte del contratto perché senza di esso "stessi prompt" non è verificabile.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from larp_ai.decoding import Decoding
from larp_ai.messages import Message

FinishReason = Literal["stop", "length", "error"]


class BackendError(RuntimeError):
    """Errore di backend: caricamento, generazione o configurazione non valida."""


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Esito di una singola generazione.

    Non contiene tempi né timestamp: ``generations.jsonl`` deve essere
    riproducibile byte per byte fra run con lo stesso seme.
    """

    text: str
    finish_reason: FinishReason
    prompt_text: str
    n_prompt_tokens: int
    n_new_tokens: int
    error: str | None = None


@runtime_checkable
class Backend(Protocol):
    def name(self) -> str: ...

    def load(self, model_ref: str, revision: str | None = None) -> None: ...

    def unload(self) -> None: ...

    def render(self, messages: Sequence[Message]) -> str: ...

    def chat_template(self) -> str | None: ...

    def template_kwargs(self) -> Mapping[str, Any]: ...

    def generate(self, messages: Sequence[Message], decoding: Decoding) -> GenerationResult: ...

    def metadata(self) -> Mapping[str, Any]: ...


_REGISTRY: dict[str, Callable[..., Backend]] = {}


def register_backend(name: str, factory: Callable[..., Backend]) -> None:
    """Registra una factory di backend. Il nome è quello usato in ``--backend``."""
    if not name.strip():
        raise ValueError("il nome del backend non può essere vuoto")
    _REGISTRY[name] = factory


def available_backends() -> tuple[str, ...]:
    """Nomi registrati, in ordine alfabetico."""
    return tuple(sorted(_REGISTRY))


def get_backend(name: str, **kwargs: Any) -> Backend:
    """Istanzia un backend **non caricato**: serve una ``load()`` prima di generare.

    Gli argomenti extra configurano il backend (per il dummy, ``mode="repeat4"``).
    """
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"backend sconosciuto: {name!r} (disponibili: {', '.join(available_backends())})"
        ) from None
    return factory(**kwargs)
