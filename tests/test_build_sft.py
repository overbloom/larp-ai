"""Test della generazione multi-turno (training/build_sft.py)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import build_sft  # noqa: E402


def _seed(turns: int, category: str = "absurd_lore", seed_id: str = "seed_001") -> dict:
    return {
        "id": seed_id,
        "category": category,
        "difficulty": "medium",
        "messages": [{"role": "user", "content": f"turno {index}"} for index in range(turns)],
    }


def test_length_hint_follows_category():
    assert build_sft.length_hint_for("pseudo_academic") == build_sft.LENGTH_HINTS["long"]
    assert build_sft.length_hint_for("shitposting_comeback") == build_sft.LENGTH_HINTS["short"]
    assert build_sft.length_hint_for("roleplay_multiturn") == build_sft.LENGTH_HINTS["medium"]


def test_length_hint_rejects_unknown_category():
    with pytest.raises(ValueError):
        build_sft.length_hint_for("categoria_inventata")


def test_parse_replies_rejects_missing_or_invalid():
    with pytest.raises(ValueError):
        build_sft.parse_replies({})
    with pytest.raises(ValueError):
        build_sft.parse_replies({"replies": []})
    with pytest.raises(ValueError):
        build_sft.parse_replies({"replies": ["ok", "   "]})
    with pytest.raises(ValueError):
        build_sft.parse_replies({"replies": ["ok", 3]})
    assert build_sft.parse_replies({"replies": ["uno", "due"]}) == ["uno", "due"]


def test_build_examples_one_per_reply_with_growing_context():
    examples = build_sft.build_examples(
        _seed(2), ["prima", "seconda"], teacher="t", license="CC0-1.0", sample=0
    )
    assert [example.turn_idx for example in examples] == [0, 1]
    assert [example.conversation_id for example in examples] == ["seed_001_00", "seed_001_00"]
    assert [message["role"] for message in examples[1].messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert examples[1].messages[-1]["content"] == "seconda"
    assert examples[0].messages[-1]["content"] == "prima"


def test_build_examples_ids_are_unique_across_samples():
    seed = _seed(2)
    keys = [
        (example.conversation_id, example.turn_idx)
        for sample in range(2)
        for example in build_sft.build_examples(
            seed, ["a", "b"], teacher="t", license="CC0-1.0", sample=sample
        )
    ]
    assert len(set(keys)) == len(keys) == 4
    assert len({key[0] for key in keys}) == 2


def test_build_examples_rejects_reply_count_mismatch():
    with pytest.raises(ValueError):
        build_sft.build_examples(_seed(3), ["solo una"], teacher="t", license="CC0-1.0", sample=0)


def test_build_examples_drops_extra_replies():
    examples = build_sft.build_examples(
        _seed(1), ["prima", "di troppo"], teacher="t", license="CC0-1.0", sample=0
    )
    assert len(examples) == 1
    assert examples[0].messages[-1]["content"] == "prima"


def test_build_examples_rejects_non_user_seed_messages():
    seed = _seed(1)
    seed["messages"].append({"role": "assistant", "content": "già presente"})
    with pytest.raises(ValueError):
        build_sft.build_examples(seed, ["replica"], teacher="t", license="CC0-1.0", sample=0)


def test_build_examples_keeps_single_turn_seed_working():
    examples = build_sft.build_examples(
        _seed(1, category="contradiction", seed_id="seed_033"),
        ["una sola replica"],
        teacher="t",
        license="CC0-1.0",
        sample=3,
    )
    assert len(examples) == 1
    assert examples[0].category == "contradiction"
    assert examples[0].conversation_id == "seed_033_03"
