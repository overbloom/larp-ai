"""Schema e caricamento del set di prompt: enum chiusi, id univoci, held-out."""

import json
from pathlib import Path

import pytest

from larp_ai.eval.prompts import (
    CATEGORIES,
    DIFFICULTIES,
    PromptSetError,
    load_prompts,
    promptset_fingerprint,
)
from larp_ai.messages import generation_slots

SMOKE = Path(__file__).resolve().parents[1] / "evals" / "prompts" / "smoke"


def _record(**overrides):
    record = {
        "id": "x1",
        "messages": [{"role": "user", "content": "ciao"}],
        "category": "absurd_lore",
        "intent": "prova",
        "difficulty": "easy",
        "held_out": False,
    }
    record.update(overrides)
    return record


def _prompts_dir(tmp_path, records, name="public.jsonl"):
    directory = tmp_path / "prompts"
    directory.mkdir(exist_ok=True)
    body = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    (directory / name).write_text(body, encoding="utf-8")
    return directory


def test_smoke_fixture_loads_public_prompts():
    cases = load_prompts(SMOKE)
    assert len(cases) == 5
    assert {case.id for case in cases} == {f"smoke_00{n}" for n in range(1, 6)}


def test_held_out_is_excluded_by_default():
    assert all(not case.held_out for case in load_prompts(SMOKE))


def test_held_out_is_included_on_request():
    cases = load_prompts(SMOKE, include_held_out=True)
    assert len(cases) == 6
    assert [case.id for case in cases if case.held_out] == ["smoke_006"]


def test_smoke_fixture_covers_every_category():
    cases = load_prompts(SMOKE, include_held_out=True)
    assert {case.category for case in cases} == set(CATEGORIES)
    assert set(CATEGORIES) == {
        "shitposting_comeback",
        "absurd_lore",
        "roleplay_multiturn",
        "pseudo_academic",
        "contradiction",
        "register_shift",
    }


def test_smoke_fixture_covers_every_difficulty():
    cases = load_prompts(SMOKE, include_held_out=True)
    assert {case.difficulty for case in cases} == set(DIFFICULTIES)


def test_multiturn_prompt_exposes_two_slots():
    case = next(case for case in load_prompts(SMOKE) if case.id == "smoke_003")
    assert len(generation_slots(case.messages)) == 2


def test_single_turn_prompt_gets_one_implicit_slot():
    # un prompt che finisce con un turno user chiede implicitamente una risposta
    case = next(case for case in load_prompts(SMOKE) if case.id == "smoke_001")
    assert generation_slots(case.messages) == [1]
    assert case.messages[-1].role == "assistant"
    assert case.messages[-1].content == ""


def test_last_message_of_every_prompt_is_an_open_slot():
    for case in load_prompts(SMOKE, include_held_out=True):
        slots = generation_slots(case.messages)
        assert slots, case.id
        assert case.messages[-1].content.strip() == "", case.id


def test_intent_is_required(tmp_path):
    record = _record()
    del record["intent"]
    with pytest.raises(PromptSetError, match="intent"):
        load_prompts(_prompts_dir(tmp_path, [record]))


def test_intent_cannot_be_blank(tmp_path):
    with pytest.raises(PromptSetError, match="intent"):
        load_prompts(_prompts_dir(tmp_path, [_record(intent="   ")]))


def test_rejects_unknown_category(tmp_path):
    with pytest.raises(PromptSetError, match="categoria"):
        load_prompts(_prompts_dir(tmp_path, [_record(category="memes")]))


def test_rejects_unknown_difficulty(tmp_path):
    with pytest.raises(PromptSetError, match="difficolt"):
        load_prompts(_prompts_dir(tmp_path, [_record(difficulty="impossibile")]))


def test_rejects_duplicate_ids(tmp_path):
    records = [_record(), _record()]
    with pytest.raises(PromptSetError, match="duplicat"):
        load_prompts(_prompts_dir(tmp_path, records))


def test_rejects_duplicate_prompt_text(tmp_path):
    records = [
        _record(id="a"),
        _record(id="b", messages=[{"role": "user", "content": "  CIAO  "}]),
    ]
    with pytest.raises(PromptSetError, match="duplicat"):
        load_prompts(_prompts_dir(tmp_path, records))


def test_rejects_empty_public_file(tmp_path):
    with pytest.raises(PromptSetError):
        load_prompts(_prompts_dir(tmp_path, []))


def test_rejects_missing_directory(tmp_path):
    with pytest.raises(PromptSetError, match="non trovato"):
        load_prompts(tmp_path / "assente")


def test_rejects_prompt_that_asks_nothing_of_the_model(tmp_path):
    # finisce con un turno assistant già pieno: non c'è nulla da generare
    record = _record(
        category="roleplay_multiturn",
        messages=[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
    )
    with pytest.raises(PromptSetError, match="slot"):
        load_prompts(_prompts_dir(tmp_path, [record]))


def test_a_trailing_question_gets_its_own_slot(tmp_path):
    """Una domanda finale va sempre risolta, anche se prima c'è già uno slot.

    Altrimenti il transcript consegnato ai rater finisce su un turno dell'utente
    e l'ultima domanda del prompt non riceve mai risposta, senza che nessuno se
    ne accorga: il run risulta completo.
    """
    record = _record(
        category="roleplay_multiturn",
        messages=[
            {"role": "user", "content": "prima"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "seconda"},
        ],
    )
    case = load_prompts(_prompts_dir(tmp_path, [record]))[0]
    assert len(generation_slots(case.messages)) == 2
    assert case.messages[-1].role == "assistant"
    assert case.messages[-1].content == ""


def test_rejects_malformed_json_line(tmp_path):
    directory = tmp_path / "prompts"
    directory.mkdir()
    (directory / "public.jsonl").write_text("{non json}\n", encoding="utf-8")
    with pytest.raises(PromptSetError, match="riga"):
        load_prompts(directory)


def test_fingerprint_counts_and_hashes(tmp_path):
    fingerprint = promptset_fingerprint(SMOKE)
    assert fingerprint["count"] == 5
    assert len(fingerprint["sha256"]) == 64
    assert fingerprint["files"] == {"public.jsonl": fingerprint["files"]["public.jsonl"]}


def test_fingerprint_changes_with_content(tmp_path):
    directory = _prompts_dir(tmp_path, [_record()])
    before = promptset_fingerprint(directory)["sha256"]
    (directory / "public.jsonl").write_text(
        json.dumps(_record(intent="diverso"), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    assert promptset_fingerprint(directory)["sha256"] != before


def test_fingerprint_changes_with_held_out_inclusion():
    assert (
        promptset_fingerprint(SMOKE)["sha256"]
        != promptset_fingerprint(SMOKE, include_held_out=True)["sha256"]
    )


def test_prompt_case_is_frozen():
    import dataclasses

    case = load_prompts(SMOKE)[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        case.category = "memes"  # type: ignore[misc]
