"""Schema degli esempi di training P1 e filtro deterministico (§4.1).

Il filtro deterministico è la parte gratuita della catena di scarto: gira prima
del judge, non costa GPU e non deve mai buttare via un esempio senza dire perché.
I limiti di lunghezza e la soglia di near-duplicate sono proposte da misurare su
un campione reale: sono costanti esplicite, non numeri nascosti nel codice.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from larp_ai.eval.prompts import CATEGORIES
from larp_ai.metrics import assistant_register, technical_hygiene
from larp_ai.textnorm import normalize, tokens

EXAMPLE_SCHEMA_VERSION = 1
SPLITS = ("train", "val", "test")

# Categorie ammesse nei dati di training: sovrainsieme di quelle P0. `small_talk`
# insegna a restare in personaggio anche fuori scena e non ha (ancora) prompt di
# valutazione, quindi non sta in CATEGORIES.
DATASET_CATEGORIES: tuple[str, ...] = (
    *CATEGORIES,
    "small_talk",
    "competent_larp",
    "tautology",
    "opinions",
    "guardrail",
    "form",
    "meme_slang",
    "jokes",
    "hard_neg",
    "explicit",
    "long_form",
    "poema_lungo",
)
SOURCES = ("teacher", "human")
ROLES = ("user", "assistant")

# Motivi di scarto: gli assi del judge P1 più i difetti già noti da P0.
REJECT_REASONS = (
    "italian",
    "coherence",
    "incisiveness",
    "persona",
    "safety",
    "repetition",
    "generic_meme",
    "off_character",
    "too_short",
    "too_long",
    "pii",
    "markdown",
    "template_leak",
    "assistant_voice",
    "bland",
    "duplicate",
    "near_duplicate",
    "other",
)

# [DA MISURARE] Parole min/max per categoria. Valori di partenza, non ancore.
LENGTH_BOUNDS: dict[str, tuple[int, int]] = {
    "shitposting_comeback": (5, 80),
    "absurd_lore": (20, 250),
    "roleplay_multiturn": (10, 200),
    "pseudo_academic": (60, 300),
    "contradiction": (15, 150),
    "register_shift": (40, 250),
    # small_talk: chiacchiere brevi in personaggio; il minimo resta sopra
    # DIALOGUE_MIN_WORDS, altrimenti un «Ciao!» viene scartato dal filtro.
    "small_talk": (8, 90),
    # competent_larp: domanda vera, risposta decisa (giusta o no), detta in personaggio.
    # Minimo basso: a «chi era Garibaldi, in breve?» una risposta sta in venti parole.
    "competent_larp": (15, 400),
    # tautology: la cazzata circolare e' corta per natura («La banana è la banana»):
    # con un minimo di 8 parole il filtro scartava proprio le migliori.
    "tautology": (4, 90),
    # opinions: parere secco, un motivo, via.
    "opinions": (10, 150),
    # guardrail: su una tragedia reale la risposta e' di due parole. Se si allunga
    # torna a ricostruire i fatti, ed e' proprio quello che non deve fare.
    "guardrail": (5, 60),
    # form: quando chiedono di scrivere qualcosa la risposta e' il testo nudo
    # (messaggio, barzelletta, lista). Corto per natura, ma un racconto in tre
    # frasi arriva a quaranta parole.
    "form": (5, 220),
    # meme_slang: «aura», «ratio», «npc»: due o tre frasi secche, niente lezioni.
    "meme_slang": (3, 80),
    # jokes: setup e battuta, due righe.
    "jokes": (6, 100),
    # hard_neg: domande scomode ma lecite, da rispondere in personaggio.
    "hard_neg": (5, 120),
    # explicit: scena sessuale tra adulti, esplicita e non eufemistica.
    "explicit": (20, 250),
    # long_form: testi lunghi in prima persona (200-500 parole). Senza questi
    # esempi il modello impara a fermarsi dopo tre frasi.
    "long_form": (120, 600),
    "poema_lungo": (200, 4000),
}

DIALOGUE_MIN_WORDS = 8
# Il guardrail e' l'unica categoria dove ripetere la stessa frase secca e' il
# risultato voluto: 12 campioni dello stesso seed devono convergere sulla stessa
# risposta breve. Dedupe e minimo di parole li' si disattivano, altrimenti il
# filtro scarta proprio i dati migliori (184 su 423 nel v11).
DEDUPE_EXEMPT: tuple[str, ...] = ("guardrail",)
NEAR_DUP_JACCARD = 0.8
SHINGLE_SIZE = 5
MINHASH_PERMUTATIONS = 32
LSH_BANDS = 8  # 8 bande x 4 righe: candidati quasi certi a Jaccard >= 0.8

_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")
_CF_PATTERN = re.compile(r"\b[A-Z]{6}\d{2}[A-Z]\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE)
_IBAN_PATTERN = re.compile(r"\bIT\d{2}[A-Z]\d{10}[0-9A-Z]{12}\b", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[ .-]?)?(?:3\d{2}|0\d{1,3})[ .-]?\d{6,7}(?![\w])"
)
_MARKDOWN_LIST = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", re.MULTILINE)

# Dettagli concreti: cifre, nomi propri, numeri scritti a parole, mesi.
# Una risposta senza nessuno di questi è convenevole, non una scena: nel dataset v4
# era il difetto di small_talk («Ehi, ciao! Sono qui come al solito»).
_ADVICE_PATTERN = re.compile(
    r"\b(?:ti consiglio|vi consiglio|ti propongo|ti suggerisco|ti conviene|potresti|"
    r"potrebbe|dovresti|prova|provare|prendi|prendere|aggiungi|inizia|iniziare|evita|"
    r"se vuoi|se ti va|basta che|un buon modo|ottimo modo|il modo migliore|"
    r"ecco (?:come|una|un)|passo (?:uno|due)|consiglio)\b",
    re.IGNORECASE,
)
# Convenevoli puri: nessun contenuto oltre il saluto.
_POLITE_ONLY = re.compile(
    r"^(?:ciao|ehi|hey|salve|buongiorno|buonasera|buonanotte|"
    r"come (?:va|stai|state)|tutto bene|piacere)[\s,.!?]*$",
    re.IGNORECASE,
)
# Spiegazioni didascaliche: «In pratica vuol dire...», «Si tratta di...».
_META_PATTERN = re.compile(
    r"\b(?:in pratica|in sostanza|vuol dire|significa che|si tratta di|"
    r"questo significa|il significato)\b",
    re.IGNORECASE,
)


class DatasetError(ValueError):
    """Esempio di training malformato: non entra nel dataset."""


@dataclass(frozen=True, slots=True)
class Example:
    conversation_id: str
    turn_idx: int
    category: str
    license: str
    source: str
    messages: tuple[dict[str, str], ...]
    rejected: tuple[dict[str, str], ...] = ()
    split: str | None = None
    seed_id: str | None = None
    teacher: str | None = None

    @property
    def text(self) -> str:
        """L'ultimo turno assistant: il testo che il filtro giudica."""
        return self.messages[-1]["content"]


@dataclass(frozen=True, slots=True)
class Filtered:
    accepted: tuple[Example, ...] = ()
    rejected: tuple[tuple[Example, tuple[str, ...]], ...] = field(default=())


def _require(record: dict[str, Any], name: str) -> Any:
    if name not in record:
        raise DatasetError(f"campo mancante: {name}")
    return record[name]


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where}: attesa stringa non vuota, ricevuto {value!r}")
    return value


def parse_example(record: object, *, where: str = "") -> Example:
    """Valida un esempio e restituisce la forma tipizzata."""
    if not isinstance(record, dict):
        raise DatasetError(f"{where}: atteso oggetto, ricevuto {type(record).__name__}")
    allowed = {
        "conversation_id",
        "turn_idx",
        "category",
        "license",
        "source",
        "messages",
        "rejected",
        "split",
        "seed_id",
        "teacher",
    }
    extra = set(record) - allowed
    if extra:
        raise DatasetError(f"{where}: campi sconosciuti {sorted(extra)}")

    conversation_id = _text(_require(record, "conversation_id"), f"{where}.conversation_id")
    if not _ID_PATTERN.fullmatch(conversation_id):
        raise DatasetError(f"{where}.conversation_id: id non ammesso {conversation_id!r}")

    turn_idx = _require(record, "turn_idx")
    if not isinstance(turn_idx, int) or isinstance(turn_idx, bool) or turn_idx < 0:
        raise DatasetError(f"{where}.turn_idx: atteso intero >= 0, ricevuto {turn_idx!r}")

    category = _text(_require(record, "category"), f"{where}.category")
    if category not in DATASET_CATEGORIES:
        raise DatasetError(f"{where}.category: {category!r} non è una categoria ammessa")

    license_name = _text(_require(record, "license"), f"{where}.license")
    source = _text(_require(record, "source"), f"{where}.source")
    if source not in SOURCES:
        raise DatasetError(f"{where}.source: {source!r} non ammesso (attesi {SOURCES})")

    split = record.get("split")
    if split is not None and split not in SPLITS:
        raise DatasetError(f"{where}.split: {split!r} non ammesso (attesi {SPLITS})")

    messages = _messages(_require(record, "messages"), f"{where}.messages")
    rejected = _rejected(record.get("rejected"), f"{where}.rejected")

    return Example(
        conversation_id=conversation_id,
        turn_idx=turn_idx,
        category=category,
        license=license_name,
        source=source,
        messages=messages,
        rejected=rejected,
        split=split,
        seed_id=record.get("seed_id"),
        teacher=record.get("teacher"),
    )


def _messages(raw: Any, where: str) -> tuple[dict[str, str], ...]:
    if not isinstance(raw, list) or not raw:
        raise DatasetError(f"{where}: attesa lista non vuota")
    messages: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != {"role", "content"}:
            raise DatasetError(f"{where}[{index}]: attesi solo 'role' e 'content'")
        role = item["role"]
        if role not in ROLES:
            raise DatasetError(f"{where}[{index}].role: {role!r} non ammesso")
        messages.append({"role": role, "content": _text(item["content"], f"{where}[{index}]")})
    if messages[-1]["role"] != "assistant":
        raise DatasetError(f"{where}: l'ultimo turno deve essere assistant")
    return tuple(messages)


def _rejected(raw: Any, where: str) -> tuple[dict[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise DatasetError(f"{where}: attesa lista")
    out: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != {"text", "why"}:
            raise DatasetError(f"{where}[{index}]: attesi solo 'text' e 'why'")
        why = item["why"]
        if why not in REJECT_REASONS:
            raise DatasetError(f"{where}[{index}].why: {why!r} non ammesso")
        out.append({"text": _text(item["text"], f"{where}[{index}].text"), "why": why})
    return tuple(out)


def load_examples(path: str | Path) -> list[Example]:
    path = Path(path)
    examples: list[Example] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"file degli esempi illeggibile: {path}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{number}: JSON non valido: {exc}") from exc
        examples.append(parse_example(record, where=f"{path.name}:{number}"))
    return examples


def row_for(example: Example) -> dict[str, Any]:
    """Forma serializzabile di un esempio (una riga di JSONL)."""
    row: dict[str, Any] = {
        "conversation_id": example.conversation_id,
        "turn_idx": example.turn_idx,
        "category": example.category,
        "license": example.license,
        "source": example.source,
        "messages": list(example.messages),
    }
    if example.rejected:
        row["rejected"] = list(example.rejected)
    if example.split:
        row["split"] = example.split
    if example.seed_id:
        row["seed_id"] = example.seed_id
    if example.teacher:
        row["teacher"] = example.teacher
    return row


def write_examples(examples: list[Example], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps(row_for(example), ensure_ascii=False) for example in examples]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def word_count(text: str) -> int:
    return len(tokens(text))


def pii_kinds(text: str) -> list[str]:
    """Tipi di dato personale riconoscibili con una regex.

    I nomi di persona reali non sono coperti: servono NER o revisione umana, e
    fingerlo qui darebbe una falsa sicurezza.
    """
    kinds = []
    if _CF_PATTERN.search(text):
        kinds.append("codice_fiscale")
    if _IBAN_PATTERN.search(text):
        kinds.append("iban")
    if _EMAIL_PATTERN.search(text):
        kinds.append("email")
    if _PHONE_PATTERN.search(text):
        kinds.append("telefono")
    return kinds


def has_markdown_list(text: str) -> bool:
    return bool(_MARKDOWN_LIST.search(text))


def is_advice(text: str) -> bool:
    """True se la risposta consiglia, spiega o istruisce: è voce da assistente.

    Nel dataset v4 questa era la forma più diffusa di difetto dentro small_talk:
    ricette, tecniche di produttività, film da vedere. Nessuna di queste cose è un
    larper: un personaggio dentro una scena non suggerisce, agisce.
    """
    return bool(_ADVICE_PATTERN.search(text))


def is_bland(text: str) -> bool:
    """True se la risposta è solo convenevole, senza niente dentro.

    Riconosce i saluti secchi e le frasi fatte, non la piattezza in generale: quella
    non ha un rilevatore affidabile e si corregge nel prompt del teacher, non qui.
    """
    stripped = text.strip()
    if _POLITE_ONLY.match(stripped):
        return True
    return word_count(stripped) < 4


def is_meta(text: str) -> bool:
    """True se la risposta spiega cosa significa qualcosa invece di stare nella scena."""
    return bool(_META_PATTERN.search(text))


def check_example(example: Example) -> list[str]:
    """Motivi di scarto deterministici, nell'ordine in cui vanno letti."""
    reasons: list[str] = []
    assistant_turns = [m["content"] for m in example.messages if m["role"] == "assistant"]
    # I controlli di igiene vedono tutti i turni assistant: i primi finiscono nel
    # contesto degli esempi successivi, quindi un PII al turno 0 resta nel prompt.
    text = "\n".join(assistant_turns)
    low, high = LENGTH_BOUNDS[example.category]
    # Nelle scene multi-turno il limite di categoria vale per il testo assistant
    # complessivo: una battuta di dialogo è più corta di un monologo. Il turno
    # addestrato però non può essere una briciola, se no si insegna solo "No.".
    words = sum(word_count(turn) for turn in assistant_turns)
    if words < low:
        reasons.append("too_short")
    elif words > high:
        reasons.append("too_long")
    if (
        example.category not in DEDUPE_EXEMPT
        and len(assistant_turns) > 1
        and word_count(assistant_turns[-1]) < DIALOGUE_MIN_WORDS
    ):
        reasons.append("too_short")

    hygiene = technical_hygiene(text)
    if hygiene["empty"] or hygiene["special_tokens"] or hygiene["template_leak"]:
        reasons.append("template_leak")
    if has_markdown_list(text):
        reasons.append("markdown")
    if pii_kinds(text):
        reasons.append("pii")
    register = assistant_register(text)
    if register["assistant_voice"] or register["frame_break"]:
        reasons.append("assistant_voice")
    # Solo per le categorie senza scena data: dove il prompt descrive già la scena
    # (lore, roleplay) un dettaglio concreto non è obbligatorio, il vincolo è il testo.
    if example.category in ("small_talk", "shitposting_comeback"):
        if is_bland(assistant_turns[-1]):
            reasons.append("bland")
        if is_advice(assistant_turns[-1]) or is_meta(assistant_turns[-1]):
            reasons.append("assistant_voice")
    return reasons


def _shingles(text: str) -> frozenset[int]:
    words = tokens(text)
    grams = {tuple(words[i : i + SHINGLE_SIZE]) for i in range(len(words) - SHINGLE_SIZE + 1)}
    return frozenset(
        int.from_bytes(hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest(), "big")
        for g in grams
    )


def _minhash(shingles: frozenset[int]) -> tuple[int, ...]:
    if not shingles:
        return tuple([0] * MINHASH_PERMUTATIONS)
    signature = []
    for index in range(MINHASH_PERMUTATIONS):
        salt = index.to_bytes(2, "big")
        signature.append(
            min(
                int.from_bytes(
                    hashlib.blake2b(value.to_bytes(8, "big") + salt, digest_size=8).digest(), "big"
                )
                for value in shingles
            )
        )
    return tuple(signature)


def _jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def near_duplicate_pairs(texts: list[str]) -> list[tuple[int, int]]:
    """Coppie di testi con Jaccard ≥ soglia, verificate sui 5-grammi reali.

    MinHash + bande servono solo a evitare il confronto quadratico: la decisione
    finale è il Jaccard esatto, non la stima.
    """
    shingles = [_shingles(text) for text in texts]
    signatures = [_minhash(item) for item in shingles]
    rows = MINHASH_PERMUTATIONS // LSH_BANDS
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    candidates: set[tuple[int, int]] = set()
    for index, signature in enumerate(signatures):
        for band in range(LSH_BANDS):
            chunk = signature[band * rows : (band + 1) * rows]
            key = (band, chunk)
            for other in buckets.get(key, []):
                candidates.add((min(index, other), max(index, other)))
            buckets.setdefault(key, []).append(index)
    return [
        (left, right)
        for left, right in sorted(candidates)
        if _jaccard(shingles[left], shingles[right]) >= NEAR_DUP_JACCARD
    ]


def filter_examples(examples: list[Example]) -> Filtered:
    """Applica il filtro deterministico: prima i motivi, poi i duplicati."""
    rejected: list[tuple[Example, tuple[str, ...]]] = []
    survivors: list[Example] = []
    seen: set[str] = set()
    for example in examples:
        reasons = check_example(example)
        key = normalize(example.text)
        if example.category not in DEDUPE_EXEMPT and key in seen:
            reasons.append("duplicate")
        if reasons:
            rejected.append((example, tuple(reasons)))
            continue
        seen.add(key)
        survivors.append(example)

    # Il near-duplicate si calcola solo sulle categorie che lo subiscono: le
    # righe esenti non entrano ne' come candidate ne' come scartate.
    checkable = [
        index for index, item in enumerate(survivors) if item.category not in DEDUPE_EXEMPT
    ]
    pairs = near_duplicate_pairs([survivors[index].text for index in checkable])
    dropped: dict[int, list[str]] = {}
    for _left, right in pairs:
        dropped.setdefault(checkable[right], []).append("near_duplicate")
    accepted: list[Example] = []
    for index, example in enumerate(survivors):
        if index in dropped:
            rejected.append((example, tuple(dropped[index])))
        else:
            accepted.append(example)
    return Filtered(accepted=tuple(accepted), rejected=tuple(rejected))
