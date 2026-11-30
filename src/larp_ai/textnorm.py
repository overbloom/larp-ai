"""Normalizzazione del testo.

Ogni metrica e il rilevatore di leakage passano da qui: se cambia la
normalizzazione cambiano i numeri, per questo la versione finisce nei report
come ``normalization_version``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

NORMALIZATION_VERSION = "v0"

_WHITESPACE = re.compile(r"\s+")
# Lettere/cifre (accenti inclusi) con apostrofo interno: "l'italiano", "un'altra".
# Volutamente esclude l'underscore, che in ``\\w`` entrerebbe.
_WORD = r"[^\W_]+"
_TOKEN = re.compile(rf"{_WORD}(?:'{_WORD})*", re.UNICODE)
_APOSTROPHES = ("\u2019", "\u2018", "\u02bc", "\u0060", "\u00b4")


def normalize(text: str) -> str:
    """NFC, apostrofi tipografici uniformati, minuscolo, spazi collassati."""
    if not isinstance(text, str):
        raise TypeError(f"atteso str, ricevuto {type(text).__name__}")
    out = unicodedata.normalize("NFC", text)
    for apostrophe in _APOSTROPHES:
        out = out.replace(apostrophe, "'")
    out = out.lower()
    return _WHITESPACE.sub(" ", out).strip()


def tokens(text: str) -> list[str]:
    """Token di parola dopo normalizzazione: niente punteggiatura, apostrofi interni tenuti."""
    return _TOKEN.findall(normalize(text))


def ngrams(items: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """n-grammi come tuple: hash-abili, quindi usabili in set per il confronto anti-leakage."""
    if n <= 0:
        raise ValueError(f"n deve essere >= 1, ricevuto {n}")
    if len(items) < n:
        return []
    return [tuple(items[i : i + n]) for i in range(len(items) - n + 1)]


def normalized_ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    """n-grammi di un testo normalizzato: la forma usata da metriche e anti-leakage."""
    return ngrams(tokens(text), n)
