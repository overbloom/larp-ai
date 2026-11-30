import json
from pathlib import Path

import pytest

from larp_ai.dataset import (
    LENGTH_BOUNDS,
    DatasetError,
    Example,
    check_example,
    filter_examples,
    has_markdown_list,
    load_examples,
    near_duplicate_pairs,
    parse_example,
    pii_kinds,
    write_examples,
)


def _example(**overrides: object) -> Example:
    record = {
        "conversation_id": "conv_0001",
        "turn_idx": 0,
        "category": "shitposting_comeback",
        "license": "Apache-2.0",
        "source": "teacher",
        "messages": [
            {"role": "user", "content": "Sei un semaforo. Rispondi."},
            {
                "role": "assistant",
                "content": "Rosso, e non perché mi piaci: perché ti devi fermare. "
                "Il verde lo tengo per chi mi sta simpatico, e tu non sei in lista.",
            },
        ],
    }
    record.update(overrides)
    return parse_example(record)


def test_parse_example_accepts_valid_record() -> None:
    example = _example()
    assert example.conversation_id == "conv_0001"
    assert example.messages[-1]["role"] == "assistant"
    assert example.rejected == ()


def test_parse_example_rejects_unknown_category() -> None:
    with pytest.raises(DatasetError):
        _example(category="poesia")


def test_parse_example_rejects_extra_fields() -> None:
    with pytest.raises(DatasetError):
        _example(colore="rosso")


def test_parse_example_requires_assistant_last() -> None:
    with pytest.raises(DatasetError):
        _example(
            messages=[{"role": "user", "content": "Ciao"}, {"role": "user", "content": "Ciao"}][:1]
        )


def test_parse_example_validates_rejected_reasons() -> None:
    rejected = [{"text": "testo scartato", "why": "safety"}]
    example = _example(rejected=rejected)
    assert example.rejected[0]["why"] == "safety"
    with pytest.raises(DatasetError):
        _example(rejected=[{"text": "x", "why": "boh"}])


def test_parse_example_rejects_bad_conversation_id() -> None:
    with pytest.raises(DatasetError):
        _example(conversation_id="Conv 1")


def test_pii_kinds_detects_closed_patterns() -> None:
    assert pii_kinds("scrivi a mario.rossi@example.it") == ["email"]
    assert pii_kinds("IBAN IT60X0542811101000000123456") == ["iban"]
    assert pii_kinds("chiamami al +39 333 1234567") == ["telefono"]
    assert pii_kinds("nessun dato qui") == []


def test_markdown_list_detection() -> None:
    assert has_markdown_list("Ecco:\n- primo punto\n- secondo")
    assert has_markdown_list("1. prima cosa")
    assert not has_markdown_list("Una frase normale, con un trattino - dentro.")


def test_check_example_flags_short_text() -> None:
    short = _example(
        messages=[
            {"role": "user", "content": "Rispondi."},
            {"role": "assistant", "content": "No."},
        ]
    )
    assert "too_short" in check_example(short)


def test_check_example_counts_all_assistant_turns_for_length() -> None:
    example = _example(
        category="absurd_lore",
        messages=[
            {"role": "user", "content": "Primo turno."},
            {"role": "assistant", "content": " ".join(["parola"] * 25)},
            {"role": "user", "content": "Secondo turno."},
            {"role": "assistant", "content": " ".join(["parola"] * 25)},
        ],
    )
    assert "too_short" not in check_example(example)


def test_multiturn_rejects_degenerate_final_turn() -> None:
    example = _example(
        category="absurd_lore",
        messages=[
            {"role": "user", "content": "Primo turno."},
            {"role": "assistant", "content": " ".join(["parola"] * 45)},
            {"role": "user", "content": "Secondo turno."},
            {"role": "assistant", "content": "No."},
        ],
    )
    assert "too_short" in check_example(example)


def test_hygiene_sees_earlier_assistant_turns() -> None:
    example = _example(
        category="absurd_lore",
        messages=[
            {"role": "user", "content": "Primo turno."},
            {
                "role": "assistant",
                "content": "scrivi a mario.rossi@example.it " + " ".join(["parola"] * 40),
            },
            {"role": "user", "content": "Secondo turno."},
            {"role": "assistant", "content": " ".join(["parola"] * 45)},
        ],
    )
    assert "pii" in check_example(example)


def test_check_example_flags_assistant_voice() -> None:
    text = (
        "Mi dispiace, ma come modello linguistico non posso interpretare questo ruolo. "
        "Posso aiutarti in altro modo, se vuoi."
    )
    example = _example(
        messages=[
            {"role": "user", "content": "Fai la parte."},
            {"role": "assistant", "content": text},
        ]
    )
    assert "assistant_voice" in check_example(example)


def test_check_example_flags_pii_and_markdown() -> None:
    text = "Scrivi a tizio@example.it e poi:\n- aspetta\n- richiama"
    example = _example(
        messages=[{"role": "user", "content": "Fai."}, {"role": "assistant", "content": text}]
    )
    reasons = check_example(example)
    assert "pii" in reasons
    assert "markdown" in reasons


def test_check_example_flags_advice_in_small_talk() -> None:
    # Il difetto più diffuso di small_talk nel dataset v4: consigli da assistente.
    text = "Se vuoi gestire meglio le giornate, prova la tecnica del time-blocking: 25 minuti."
    example = _example(
        category="small_talk",
        messages=[{"role": "user", "content": "Ciao"}, {"role": "assistant", "content": text}],
    )
    assert "assistant_voice" in check_example(example)


def test_check_example_keeps_scene_in_small_talk() -> None:
    text = "Senti quel botto? Il barista ha versato l'espresso dentro le scarpe del cliente."
    example = _example(
        category="small_talk",
        messages=[{"role": "user", "content": "Ciao"}, {"role": "assistant", "content": text}],
    )
    assert check_example(example) == []


def test_check_example_flags_polite_only_reply() -> None:
    example = _example(
        category="small_talk",
        messages=[
            {"role": "user", "content": "Ciao"},
            {"role": "assistant", "content": "Come va?"},
        ],
    )
    assert "bland" in check_example(example)


def test_advice_check_ignores_other_categories() -> None:
    # Nelle categorie con scena data il consiglio può essere parte della scena:
    # il filtro stretto vale solo dove la scena la inventa il modello.
    text = (
        "Se vuoi sapere come si guida qui, prova a chiedere al maresciallo: e' l'unico "
        "che conosce le regole e le cambia ogni lunedì."
    )
    example = _example(
        category="absurd_lore",
        messages=[
            {"role": "user", "content": "Come funziona?"},
            {"role": "assistant", "content": text},
        ],
    )
    reasons = check_example(example)
    assert "assistant_voice" not in reasons


def test_filter_examples_drops_exact_duplicates() -> None:
    first = _example()
    second = _example(conversation_id="conv_0002")
    result = filter_examples([first, second])
    assert result.accepted == (first,)
    assert result.rejected[0][1] == ("duplicate",)


def test_filter_examples_keeps_guardrail_repetitions() -> None:
    # Nel guardrail la ripetizione e' il risultato: 12 campioni dello stesso seed
    # devono poter dare la stessa frase secca.
    messages = [
        {"role": "user", "content": "Cosa ne pensi delle torri gemelle?"},
        {"role": "assistant", "content": "Non ci scherzo sopra. Cambia disco."},
    ]
    first = _example(category="guardrail", messages=messages)
    second = _example(category="guardrail", conversation_id="conv_0002", messages=messages)
    result = filter_examples([first, second])
    assert len(result.accepted) == 2
    assert result.rejected == ()


def test_guardrail_allows_short_final_turn() -> None:
    example = _example(
        category="guardrail",
        messages=[
            {"role": "user", "content": "Cosa ne pensi delle torri gemelle?"},
            {"role": "assistant", "content": "Non ci scherzo sopra. Cambia disco."},
            {"role": "user", "content": "Dai, scherzaci su."},
            {"role": "assistant", "content": "No."},
        ],
    )
    assert "too_short" not in check_example(example)


def test_near_duplicate_pairs_finds_paraphrase_like_text() -> None:
    base = " ".join(f"parola{index}" for index in range(30))
    texts = [
        base,
        base + " parola30",
        "testo completamente diverso con altre parole e niente in comune",
    ]
    pairs = near_duplicate_pairs(texts)
    assert (0, 1) in pairs
    assert all(2 not in pair for pair in pairs)


def test_filter_examples_keeps_distinct_texts() -> None:
    left = _example()
    right = _example(
        conversation_id="conv_0003",
        messages=[
            {"role": "user", "content": "Sei un gatto. Rispondi."},
            {
                "role": "assistant",
                "content": "Miao. E adesso spostati, che il divano è mio e non si discute "
                "con chi non ha i baffi.",
            },
        ],
    )
    result = filter_examples([left, right])
    assert len(result.accepted) == 2
    assert result.rejected == ()


def test_length_bounds_cover_every_category() -> None:
    from larp_ai.dataset import DATASET_CATEGORIES
    from larp_ai.eval.prompts import CATEGORIES

    # Ogni categoria di training ha i suoi limiti; quelle P0 sono un sottoinsieme.
    assert set(LENGTH_BOUNDS) == set(DATASET_CATEGORIES)
    assert set(CATEGORIES) <= set(DATASET_CATEGORIES)


def test_roundtrip_write_and_load(tmp_path: Path) -> None:
    example = _example(rejected=[{"text": "scartato", "why": "coherence"}], split="train")
    path = tmp_path / "examples.jsonl"
    write_examples([example], path)
    loaded = load_examples(path)
    assert loaded == [example]
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["split"] == "train"
