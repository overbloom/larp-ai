"""Rilevatore anti-leakage 8-gram.

In P0 il training set non esiste: il test verifica il rilevatore, non l'assenza
di dati. Un 8-gram piantato deve essere segnalato, un 7-gram no, la
normalizzazione deve ignorare maiuscole/punteggiatura/spazi, e un corpus
assente deve produrre uno skip con motivo — mai un silenzio.
"""

from __future__ import annotations

import json
from pathlib import Path

from larp_ai.eval.leakage import LEAK_NGRAM, check_leakage, detect_leaks


def _prompt(prompt_id: str, text: str) -> dict:
    return {
        "id": prompt_id,
        "messages": [{"role": "user", "content": text}],
        "category": "absurd_lore",
        "intent": "prova",
        "difficulty": "easy",
        "held_out": False,
    }


def _write_prompts(tmp_path: Path, records) -> Path:
    directory = tmp_path / "prompts"
    directory.mkdir()
    body = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    (directory / "public.jsonl").write_text(body, encoding="utf-8")
    return directory


def _write_corpus(tmp_path: Path, documents) -> Path:
    path = tmp_path / "corpus.txt"
    # Un .txt separa i documenti con una riga vuota: una riga singola è un
    # paragrafo mandato a capo.
    path.write_text("\n\n".join(documents) + "\n", encoding="utf-8")
    return path


def test_default_window_is_eight_tokens():
    assert LEAK_NGRAM == 8


def test_planted_eight_gram_is_detected():
    corpus = ["il gatto dorme sul tavolo di legno marrone oggi pomeriggio"]
    leaks = detect_leaks(
        {"p1": "oggi il gatto dorme sul tavolo di legno marrone e niente"},
        corpus,
    )
    assert len(leaks) == 1
    assert leaks[0].prompt_id == "p1"
    assert leaks[0].corpus_index == 0
    assert len(leaks[0].gram.split()) == 8


def test_seven_gram_overlap_is_not_a_leak():
    corpus = ["uno due tre quattro cinque sei sette otto nove"]
    leaks = detect_leaks({"p1": "zero uno due tre quattro cinque sei sette"}, corpus)
    assert leaks == []


def test_normalization_ignores_case_punctuation_and_spacing():
    corpus = ["Il   GATTO, dorme sul tavolo di legno marrone!"]
    leaks = detect_leaks(
        {"p1": "il gatto dorme   sul tavolo di legno marrone"},
        corpus,
    )
    assert len(leaks) == 1


def test_leak_across_turns_is_detected(tmp_path):
    directory = tmp_path / "prompts"
    directory.mkdir()
    record = {
        "id": "p1",
        "messages": [
            {"role": "user", "content": "oggi il gatto dorme sul tavolo"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "di legno marrone e niente"},
        ],
        "category": "roleplay_multiturn",
        "intent": "prova",
        "difficulty": "easy",
        "held_out": False,
    }
    (directory / "public.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    corpus = _write_corpus(tmp_path, ["il gatto dorme sul tavolo di legno marrone"])
    result = check_leakage(directory, corpus)
    assert result["status"] == "leak"
    assert result["leaks"][0]["prompt_id"] == "p1"


def test_missing_corpus_is_skipped_with_reason(tmp_path):
    directory = _write_prompts(tmp_path, [_prompt("p1", "ciao")])
    result = check_leakage(directory, tmp_path / "non_esiste.txt")
    assert result["status"] == "skipped"
    assert "corpus" in result["reason"].lower()
    assert result["leaks"] == []


def test_clean_corpus_reports_ok(tmp_path):
    directory = _write_prompts(tmp_path, [_prompt("p1", "oggi il gatto dorme")])
    corpus = _write_corpus(tmp_path, ["testo completamente diverso senza sovrapposizioni utili"])
    result = check_leakage(directory, corpus)
    assert result["status"] == "ok"
    assert result["corpus_documents"] == 1
    assert result["leaks"] == []


def test_jsonl_corpus_reads_text_field(tmp_path):
    directory = _write_prompts(
        tmp_path, [_prompt("p1", "il gatto dorme sul tavolo di legno marrone")]
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps({"text": "il gatto dorme sul tavolo di legno marrone"}) + "\n",
        encoding="utf-8",
    )
    result = check_leakage(directory, corpus)
    assert result["status"] == "leak"


def test_wrapped_paragraph_is_still_one_document(tmp_path):
    # Un paragrafo mandato a capo non deve spezzare gli 8-gram.
    directory = _write_prompts(
        tmp_path,
        [_prompt("p1", "oggi il gatto dorme sul tavolo di legno marrone")],
    )
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "oggi il gatto dorme sul\ntavolo di legno marrone e niente\n",
        encoding="utf-8",
    )
    result = check_leakage(directory, corpus)
    assert result["status"] == "leak"
    assert result["corpus_documents"] == 1


def test_empty_corpus_is_skipped_with_reason(tmp_path):
    directory = _write_prompts(tmp_path, [_prompt("p1", "ciao")])
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n  \n", encoding="utf-8")
    result = check_leakage(directory, corpus)
    assert result["status"] == "skipped"
    assert "vuoto" in result["reason"]
    assert result["leaks"] == []


def test_the_same_gram_in_two_documents_is_reported_twice():
    text = "il gatto dorme sul tavolo di legno marrone oggi pomeriggio"
    leaks = detect_leaks({"p1": text}, [text, text])
    assert sorted(leak.corpus_index for leak in leaks) == [0, 1]
