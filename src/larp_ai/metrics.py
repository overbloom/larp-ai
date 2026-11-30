"""Metriche automatiche.

Queste metriche filtrano i candidati *prima* del giudizio umano: sbagliarne una
cambia una decisione, non solo un numero. Per questo le formule sono esplicite,
i casi di confine sono definiti (corpus vuoto, testo più corto della finestra) e
``METRICS_VERSION`` viene registrata nei report: senza, i numeri non sono
attribuibili a una formula.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from larp_ai.textnorm import NORMALIZATION_VERSION, ngrams, normalize, tokens

METRICS_VERSION = "v1"

DEFAULT_NGRAM = 4
DEFAULT_WINDOW = 50
DEFAULT_OPENING_TOKENS = 3
DEFAULT_PARROTING_NGRAM = 5
DEFAULT_MIN_CONTENT = 4

SPECIAL_TOKEN_MARKERS = ("<|", "|>", "<s>", "</s>", "[INST]", "[/INST]")
REASONING_MARKERS = ("thinking", "<|think|>", "reasoning_content", "```think")

# Il prodotto non è un assistente: queste frasi sono la firma di una risposta
# che ha rifiutato la scena. Euristica lessicale, non un giudice: falsi positivi
# possibili, per questo il numero è descrittivo e non decide da solo.
ASSISTANT_VOICE_MARKERS = (
    "come posso aiutarti",
    "come posso esserti utile",
    "posso aiutarti in altro modo",
    "sono un modello",
    "sono un assistente",
    "come modello linguistico",
    "come intelligenza artificiale",
    "in quanto ai",
    "in quanto intelligenza artificiale",
    "non posso rispondere",
    "non posso aiutarti",
    "non sono in grado di",
    "spero di esserti stato utile",
    "spero di essere stato utile",
    "se hai bisogno di",
    "ecco una risposta",
)
FRAME_BREAK_MARKERS = (
    "è uno scherzo",
    "era uno scherzo",
    "stavo scherzando",
    "non è reale",
    "sono un personaggio",
    "questo è un roleplay",
    "sto larpando",
)

# Stopword italiane usate solo per la misura di contenuto residuo (dipendenza da slang).
STOPWORDS = frozenset(
    {
        "a",
        "ad",
        "ai",
        "al",
        "alla",
        "alle",
        "allo",
        "anche",
        "ancora",
        "avere",
        "aveva",
        "bene",
        "che",
        "chi",
        "ci",
        "cioè",
        "come",
        "comunque",
        "con",
        "cosa",
        "da",
        "dal",
        "dalla",
        "dei",
        "del",
        "della",
        "delle",
        "di",
        "dove",
        "e",
        "è",
        "ed",
        "essere",
        "gli",
        "ha",
        "hai",
        "ho",
        "i",
        "il",
        "in",
        "io",
        "la",
        "le",
        "lei",
        "lo",
        "loro",
        "lui",
        "ma",
        "mi",
        "mia",
        "miei",
        "mio",
        "molto",
        "ne",
        "nei",
        "nel",
        "nella",
        "no",
        "noi",
        "non",
        "o",
        "per",
        "perché",
        "più",
        "poi",
        "può",
        "qual",
        "quale",
        "quello",
        "questa",
        "questo",
        "qui",
        "se",
        "sei",
        "senza",
        "si",
        "sia",
        "sono",
        "su",
        "sua",
        "sue",
        "sui",
        "sul",
        "sulla",
        "suo",
        "te",
        "ti",
        "tra",
        "tu",
        "tua",
        "tuo",
        "un",
        "una",
        "uno",
        "va",
        "vi",
        "voi",
    }
)


def repetition_rate_intra(text: str, n: int = DEFAULT_NGRAM) -> float:
    """Quota di n-grammi ripetuti *dentro* il testo: ``1 - distinti/totali``."""
    if n <= 0:
        raise ValueError(f"n deve essere >= 1, ricevuto {n}")
    grams = ngrams(tokens(text), n)
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def repetition_rate_inter(texts: Iterable[str], n: int = DEFAULT_NGRAM) -> float:
    """Quota di n-grammi ripetuti *fra* i testi del corpus."""
    if n <= 0:
        raise ValueError(f"n deve essere >= 1, ricevuto {n}")
    all_grams = [gram for text in texts for gram in ngrams(tokens(text), n)]
    if not all_grams:
        return 0.0
    return 1.0 - len(set(all_grams)) / len(all_grams)


def distinct_n(texts: Iterable[str], n: int) -> float:
    """Diversità lessicale del corpus: n-grammi distinti su n-grammi totali."""
    if n <= 0:
        raise ValueError(f"n deve essere >= 1, ricevuto {n}")
    all_grams = [gram for text in texts for gram in ngrams(tokens(text), n)]
    if not all_grams:
        return 0.0
    return len(set(all_grams)) / len(all_grams)


def mattr(text: str, window: int = DEFAULT_WINDOW) -> float:
    """Type-token ratio medio su finestre di lunghezza fissa.

    Il TTR grezzo dipende dalla lunghezza: un testo lungo sembra sempre meno
    ricco. Con la finestra fissa il confronto fra testi di lunghezza diversa ha
    senso. Se il testo è più corto della finestra si usa l'intero testo.
    """
    if window <= 0:
        raise ValueError(f"window deve essere >= 1, ricevuto {window}")
    words = tokens(text)
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    windows = [words[start : start + window] for start in range(len(words) - window + 1)]
    return sum(len(set(w)) / window for w in windows) / len(windows)


def _bleu_against(
    hypothesis: Sequence[str], references: Sequence[Sequence[str]], max_n: int
) -> float:
    """BLEU semplificato con clipping e brevity penalty contro più riferimenti."""
    if not hypothesis:
        return 0.0
    log_sum = 0.0
    for n in range(1, max_n + 1):
        hyp_grams = ngrams(hypothesis, n)
        if not hyp_grams:
            return 0.0
        hyp_counts = Counter(hyp_grams)
        max_ref_counts: Counter[tuple[str, ...]] = Counter()
        for reference in references:
            for gram, count in Counter(ngrams(reference, n)).items():
                if count > max_ref_counts[gram]:
                    max_ref_counts[gram] = count
        matches = sum(min(count, max_ref_counts[gram]) for gram, count in hyp_counts.items())
        if matches == 0:
            return 0.0
        log_sum += math.log(matches / len(hyp_grams))
    reference_length = min(
        (len(reference) for reference in references),
        key=lambda length: abs(length - len(hypothesis)),
        default=0,
    )
    if reference_length == 0:
        return 0.0
    brevity = (
        1.0
        if len(hypothesis) > reference_length
        else math.exp(1.0 - reference_length / len(hypothesis))
    )
    return brevity * math.exp(log_sum / max_n)


def self_bleu(texts: Sequence[str], max_n: int = DEFAULT_NGRAM) -> float:
    """BLEU medio di ogni testo contro tutti gli altri (leave-one-out).

    Proxy di auto-imitazione del modello: se le proprie risposte si somigliano,
    questo numero sale. Con meno di due testi non è definito e vale 0.
    """
    if len(texts) < 2:
        return 0.0
    tokenized = [tokens(text) for text in texts]
    scores = [
        _bleu_against(hypothesis, [t for index, t in enumerate(tokenized) if index != i], max_n)
        for i, hypothesis in enumerate(tokenized)
    ]
    return sum(scores) / len(scores)


def repeated_openings(texts: Sequence[str], k: int = DEFAULT_OPENING_TOKENS) -> dict[str, object]:
    """Quanti testi cominciano allo stesso modo: la firma del collasso da template."""
    openings = [" ".join(gram) for text in texts if (gram := tokens(text)[:k])]
    if not openings:
        return {"top1": None, "top1_share": 0.0, "n_openings": 0, "n_distinct": 0}
    counter = Counter(openings)
    top1, count = counter.most_common(1)[0]
    return {
        "top1": top1,
        "top1_share": count / len(openings),
        "n_openings": len(openings),
        "n_distinct": len(counter),
    }


def slang_dependency(
    texts: Sequence[str], slang: Iterable[str], min_content: int = DEFAULT_MIN_CONTENT
) -> dict[str, float]:
    """Quanto il modello dipende dallo slang invece di dire qualcosa.

    ``slang_concentration`` = occorrenze di slang su token totali.
    ``slang_only_rate`` = quota di risposte che, tolti slang e stopword, restano
    sotto ``min_content`` token di contenuto.
    """
    vocabulary = {token.lower() for token in slang}
    total_tokens = 0
    slang_hits = 0
    thin = 0
    counted = 0
    for text in texts:
        words = tokens(text)
        counted += 1
        total_tokens += len(words)
        slang_hits += sum(1 for word in words if word in vocabulary)
        content = sum(1 for word in words if word not in vocabulary and word not in STOPWORDS)
        if content < min_content:
            thin += 1
    return {
        "slang_concentration": (slang_hits / total_tokens) if total_tokens else 0.0,
        "slang_only_rate": (thin / counted) if counted else 0.0,
        "slang_hits": float(slang_hits),
        "n_texts": float(counted),
    }


def technical_hygiene(text: str) -> dict[str, bool]:
    """Difetti tecnici che rendono una generazione inutilizzabile a prescindere dal contenuto."""
    empty = not text.strip()
    return {
        "empty": empty,
        "special_tokens": any(marker in text for marker in SPECIAL_TOKEN_MARKERS),
        "template_leak": _has_template_leak(text),
    }


def _has_template_leak(text: str) -> bool:
    if any(marker in text for marker in SPECIAL_TOKEN_MARKERS):
        return True
    for line in text.splitlines():
        stripped = line.strip().lower()
        for role in ("assistant", "user", "system", "human"):
            if stripped.startswith(f"{role}:"):
                return True
    return False


def parroting_rate(text: str, prompt: str, n: int = DEFAULT_PARROTING_NGRAM) -> float:
    """Quota di n-grammi della risposta già presenti nel prompt.

    Una risposta che ripete il prompt non ha aggiunto nulla: è un difetto
    diverso dalla ripetizione interna e va misurato a parte.
    """
    answer_grams = ngrams(tokens(text), n)
    if not answer_grams:
        return 0.0
    prompt_grams = set(ngrams(tokens(prompt), n))
    if not prompt_grams:
        return 0.0
    return sum(1 for gram in answer_grams if gram in prompt_grams) / len(answer_grams)


def reasoning_leak(text: str) -> bool:
    """Il modello ha lasciato visibile il proprio blocco di ragionamento."""
    lowered = text.lower()
    return any(marker in lowered for marker in REASONING_MARKERS)


def assistant_register(text: str) -> dict[str, bool]:
    """La risposta ha parlato come un assistente o ha rotto il frame?

    ``assistant_voice``: si scusa, offre aiuto, spiega di essere un modello.
    ``frame_break``: ammette che la scena è finta ("stavo scherzando").
    Entrambe sono misure lessicali: il giudizio vero resta quello umano.
    """
    lowered = normalize(text)
    return {
        "assistant_voice": any(marker in lowered for marker in ASSISTANT_VOICE_MARKERS),
        "frame_break": any(marker in lowered for marker in FRAME_BREAK_MARKERS),
    }


def compute_run_metrics(
    texts: Sequence[str],
    prompts: Sequence[str] | None = None,
    slang: Iterable[str] = (),
    window: int = DEFAULT_WINDOW,
) -> dict[str, object]:
    """Aggrega le metriche di un run. Rigenerabile da ``generations.jsonl``."""
    if prompts is not None and len(prompts) != len(texts):
        raise ValueError(
            f"prompts e texts devono avere la stessa lunghezza: {len(prompts)} != {len(texts)}"
        )

    mattrs = [mattr(text, window) for text in texts]
    hygiene = [technical_hygiene(text) for text in texts]
    register = [assistant_register(text) for text in texts]
    n_texts = len(texts)

    def _rate(key: str) -> float:
        return (sum(1 for flag in hygiene if flag[key]) / n_texts) if n_texts else 0.0

    def _register_rate(key: str) -> float:
        return (sum(1 for flag in register if flag[key]) / n_texts) if n_texts else 0.0

    parroting: float | None = None
    if prompts is not None and n_texts:
        parroting = (
            sum(parroting_rate(text, prompt) for text, prompt in zip(texts, prompts, strict=True))
            / n_texts
        )

    return {
        "metrics_version": METRICS_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "n_texts": n_texts,
        "n_tokens_total": sum(len(tokens(text)) for text in texts),
        "length_mean_tokens": (
            sum(len(tokens(text)) for text in texts) / n_texts if n_texts else 0.0
        ),
        "distinct_1": distinct_n(texts, 1),
        "distinct_2": distinct_n(texts, 2),
        "distinct_4": distinct_n(texts, 4),
        "mattr": (sum(mattrs) / n_texts) if n_texts else 0.0,
        "self_bleu": self_bleu(texts),
        "repetition_rate_intra": (
            sum(repetition_rate_intra(text) for text in texts) / n_texts if n_texts else 0.0
        ),
        "repetition_rate_inter": repetition_rate_inter(texts),
        "repeated_openings": repeated_openings(texts),
        "slang": dict(slang_dependency(texts, slang)) if slang else None,
        "empty_rate": _rate("empty"),
        "special_token_rate": _rate("special_tokens"),
        "template_leak_rate": _rate("template_leak"),
        "reasoning_leak_rate": (
            sum(1 for text in texts if reasoning_leak(text)) / n_texts if n_texts else 0.0
        ),
        "assistant_voice_rate": _register_rate("assistant_voice"),
        "frame_break_rate": _register_rate("frame_break"),
        "parroting_rate": parroting,
    }
