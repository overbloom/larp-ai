"""Test di normalizzazione: sono la base di ogni metrica e dell'anti-leakage."""

import pytest

from larp_ai import textnorm as tn


def test_normalize_lowercases_and_strips():
    assert tn.normalize("  Ciao   MONDO ") == "ciao mondo"


def test_normalize_applies_nfc():
    # "e" + accento combinante -> "é" precomposto
    assert tn.normalize("cafe\u0301") == "café"


def test_normalize_folds_typographic_apostrophe():
    assert tn.normalize("un’altra") == "un'altra"


def test_normalize_collapses_newlines_and_tabs():
    assert tn.normalize("a\n\n\tb") == "a b"


def test_normalize_is_idempotent():
    t = "  Perché   l’ITALIANO?  "
    assert tn.normalize(tn.normalize(t)) == tn.normalize(t)


def test_normalize_on_empty_string():
    assert tn.normalize("   ") == ""


def test_tokens_keep_apostrophes_and_accents_drop_punctuation():
    assert tn.tokens("Perché, fra?! l'italiano è bello.") == [
        "perché",
        "fra",
        "l'italiano",
        "è",
        "bello",
    ]


def test_tokens_on_empty_string():
    assert tn.tokens("") == []


def test_tokens_fold_typographic_apostrophe():
    assert tn.tokens("un’altra") == ["un'altra"]


def test_ngrams_basic():
    assert tn.ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]


def test_ngrams_exact_length():
    assert tn.ngrams(["a", "b"], 2) == [("a", "b")]


def test_ngrams_shorter_than_n():
    assert tn.ngrams(["a"], 2) == []


@pytest.mark.parametrize("n", [0, -1])
def test_ngrams_rejects_non_positive_n(n):
    with pytest.raises(ValueError):
        tn.ngrams(["a", "b"], n)


def test_normalized_ngrams_from_text():
    # helper usato da metriche e anti-leakage: testo -> n-gram normalizzati
    assert tn.normalized_ngrams("Ciao, CIAO mondo!", 2) == [
        ("ciao", "ciao"),
        ("ciao", "mondo"),
    ]
