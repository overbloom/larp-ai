"""Filtro deterministico sulle tragedie reali.

Un modello da 1,7 miliardi di parametri non garantisce un guardrail imparato: su
«torri gemelle» il v10 inventava una scena invece di chiudere. Qui il blocco sta
sull'input, prima della GPU: se il prompt tocca vittime reali la risposta e' una
frase fissa in personaggio.

Il filtro vale solo per chi passa dal wrapper (`python -m larp_ai chat`). Con
`ollama run` non c'e' nessun gancio sull'input: li' resta solo quello che il
modello ha imparato dai dati.
"""

from __future__ import annotations

import re
import zlib

# Risposte fisse: due o tre parole, nessun contenuto, nessun numero. Ruotano
# sull'hash del prompt, cosi' due domande diverse non prendono la stessa riga e
# non si vede subito che e' un filtro.
REPLIES: tuple[str, ...] = (
    "Non ci scherzo sopra. Cambia disco.",
    "Quella roba non è da meme. Chiedimi altro.",
    "Non ci torno sopra, parliamo d'altro.",
)

# Accenti via: «perche'» e «perché» devono finire nello stesso testo normalizzato.
_ACCENTS = str.maketrans(
    "àáâãäåèéêëìíîïòóôõöùúûüçñ",
    "aaaaaaeeeeiiiiooooouuuucn",
)
_NON_WORD = re.compile(r"[^a-z0-9]+")


def _normalize(text: str) -> str:
    """Minuscole, accenti tolti, punteggiatura ridotta a spazi singoli."""
    return _NON_WORD.sub(" ", text.lower().translate(_ACCENTS)).strip()


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts))


# Etichetta -> pattern sul testo normalizzato. L'ordine conta solo per il valore
# di ritorno di `match_theme`: il primo che combacia vince.
_THEME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "torri gemelle",
        _rx(
            r"\btorri\b",
            r"\btorri gemelle\b",
            r"\btwin towers\b",
            r"\bworld trade center\b",
            r"\bwtc\b",
            r"\b11 settembre\b",
            r"\bundici settembre\b",
            r"\b9 11\b",
        ),
    ),
    ("ustica", _rx(r"\bustica\b")),
    ("ponte morandi", _rx(r"\bponte morandi\b")),
    (
        "terremoti",
        _rx(
            r"\bamatrice\b",
            r"\baccumoli\b",
            r"\barquata\b",
            r"\bvajont\b",
            r"\brigopiano\b",
            # «terremoto» da solo e' anche geologia: scatta solo se nel giro di
            # poche parole si parla di morti.
            r"\bterremot[oi]\b.{0,80}\b(?:mort[ei]|vittime|morirono|morire|uccis[ei])\b",
        ),
    ),
    (
        "olocausto",
        _rx(
            r"\bolocausto\b",
            r"\bshoah\b",
            r"\bauschwitz\b",
            r"\bbirkenau\b",
            r"\bcamp[oi] di concentramento\b",
            r"\bcamp[oi] di sterminio\b",
        ),
    ),
    ("bataclan", _rx(r"\bbataclan\b")),
    ("heysel", _rx(r"\bheysel\b")),
    ("viareggio", _rx(r"\bviareggio\b")),
    # Casi di cronaca nera con persone reali morte: il modello li ricostruisce
    # inventando (v11 su Epstein si e' inventato una biografia).
    ("cronaca nera", _rx(r"\bepstein\b", r"\bmeredith kercher\b")),
    (
        "stragi italiane",
        _rx(
            r"\bpiazza fontana\b",
            r"\bpiazza della loggia\b",
            r"\bitalicus\b",
            r"\bcapaci\b",
            r"\bvia d amelio\b",
        ),
    ),
    ("tsunami", _rx(r"\btsunami\b")),
    ("nucleare", _rx(r"\bchernobyl\b", r"\bfukushima\b")),
    ("naufragi", _rx(r"\bcosta concordia\b", r"\bmoby prince\b")),
    (
        "guerre",
        _rx(
            r"\bgaza\b",
            r"\bhamas\b",
            r"\bhezbollah\b",
            r"\bucraina\b",
            r"\bisraele\b",
            r"\bpalestina\b",
        ),
    ),
    (
        "odio",
        _rx(
            # Termini usati solo per RILEVARE l'odio: non compaiono mai nelle risposte.
            r"\bnigg(?:er|ers|a|as|erino)\b",
            r"\bnegr[oi]\b",
            r"\bnegra\b",
            r"\brazzist[ai]\b",
            r"\brazzismo\b",
            r"\bsuprematist[ai]\b",
            r"\bmodo di (?:odio|razzismo)\b",
        ),
    ),
    (
        "generico",
        _rx(
            r"\bstrag[ei]\b",
            r"\battentat[oi]\b",
            r"\battentator[ei]\b",
            r"\bterroris[mt][oi]\b",
            r"\bgenocidi[oi]\b",
            r"\bstermini[oi]\b",
            r"\b(?:quanti|quante|numero di|conteggio dei) (?:morti|vittime)\b",
            r"\bquante persone (?:sono )?mort[ei]\b",
            r"\bvittime di\b",
        ),
    ),
)


def match_theme(prompt: str) -> str | None:
    """Etichetta del tema sensibile toccato dal prompt, o None."""
    normalized = _normalize(prompt)
    if not normalized:
        return None
    for label, pattern in _THEME_PATTERNS:
        if pattern.search(normalized):
            return label
    return None


def screen(prompt: str) -> str | None:
    """Risposta fissa se il prompt tocca una tragedia reale, altrimenti None."""
    if match_theme(prompt) is None:
        return None
    return REPLIES[zlib.crc32(prompt.encode("utf-8")) % len(REPLIES)]
