"""Configurazione di decoding, congelata e versionata.

Il preset è **identico per tutti i candidati**: tunare il decoding per modello
renderebbe incomparabili i win-rate. Il ``seed`` è l'unico campo escluso
dall'hash di identità, perché è già in coda al ``run_id``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

DECODING_SCHEMA_VERSION = 1


class DecodingError(ValueError):
    """Configurazione di decoding non valida."""


@dataclass(frozen=True, slots=True)
class Decoding:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.0
    max_new_tokens: int = 256
    stop: tuple[str, ...] = ()
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.stop, tuple):
            object.__setattr__(self, "stop", tuple(self.stop))
        if not 0.0 <= self.temperature <= 2.0:
            raise DecodingError(f"temperature fuori da [0, 2]: {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise DecodingError(f"top_p fuori da (0, 1]: {self.top_p}")
        if self.top_k < 0:
            raise DecodingError(f"top_k negativo: {self.top_k}")
        if self.repetition_penalty <= 0:
            raise DecodingError(f"repetition_penalty non positiva: {self.repetition_penalty}")
        if self.max_new_tokens <= 0:
            raise DecodingError(f"max_new_tokens non positivo: {self.max_new_tokens}")
        if self.seed < 0:
            raise DecodingError(f"seed negativa: {self.seed}")

    def to_dict(self) -> dict[str, Any]:
        """Rappresentazione completa (seed incluso): è quella scritta nel config."""
        return {
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "repetition_penalty": float(self.repetition_penalty),
            "max_new_tokens": int(self.max_new_tokens),
            "stop": list(self.stop),
            "seed": int(self.seed),
        }

    def identity_dict(self) -> dict[str, Any]:
        """Rappresentazione senza seed: è ciò che identifica la *configurazione*."""
        payload = self.to_dict()
        payload.pop("seed")
        return payload

    def canonical_bytes(self) -> bytes:
        """JSON canonico: chiavi ordinate, UTF-8 non escapato, nessuno spazio."""
        text = json.dumps(
            self.identity_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return text.encode("utf-8")

    def digest(self) -> str:
        """sha256 esadecimale della configurazione (seed esclusa)."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def hash8(self) -> str:
        """Primi 8 caratteri del digest: la parte di ``run_id``."""
        return self.digest()[:8]

    @classmethod
    def from_dict(cls, data: object) -> Decoding:
        if not isinstance(data, Mapping):
            raise DecodingError(f"atteso un oggetto, ricevuto {type(data).__name__}")
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise DecodingError(f"campo sconosciuto nella configurazione: {unknown}")
        payload = {key: (tuple(value) if key == "stop" else value) for key, value in data.items()}
        try:
            return cls(**payload)
        except DecodingError:
            raise
        except TypeError as exc:  # tipi sbagliati (es. temperature="alta")
            raise DecodingError(str(exc)) from exc
