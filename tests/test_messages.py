"""Schema dei messaggi e individuazione degli slot da generare (multi-turno)."""

import dataclasses

import pytest

from larp_ai.messages import Message, MessageError, generation_slots, messages_from_raw


def test_messages_from_raw_ok():
    msgs = messages_from_raw([{"role": "user", "content": "ciao"}])
    assert msgs == [Message(role="user", content="ciao")]


def test_message_is_frozen():
    m = Message(role="user", content="x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.content = "y"  # type: ignore[misc]


def test_messages_from_raw_rejects_missing_role():
    with pytest.raises(MessageError):
        messages_from_raw([{"content": "ciao"}])


def test_messages_from_raw_rejects_unknown_role():
    with pytest.raises(MessageError):
        messages_from_raw([{"role": "tool", "content": "x"}])


def test_messages_from_raw_rejects_empty_user_content():
    with pytest.raises(MessageError):
        messages_from_raw([{"role": "user", "content": "   "}])


def test_messages_from_raw_rejects_empty_conversation():
    with pytest.raises(MessageError):
        messages_from_raw([])


def test_messages_from_raw_rejects_non_mapping_message():
    with pytest.raises(MessageError):
        messages_from_raw(["ciao"])


def test_messages_from_raw_rejects_system_not_first():
    with pytest.raises(MessageError):
        messages_from_raw([{"role": "user", "content": "a"}, {"role": "system", "content": "s"}])


def test_messages_from_raw_allows_system_first():
    msgs = messages_from_raw([{"role": "system", "content": "s"}, {"role": "user", "content": "a"}])
    assert msgs[0].role == "system"


def test_messages_from_raw_allows_empty_assistant_as_slot():
    msgs = messages_from_raw(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]
    )
    assert generation_slots(msgs) == [1]


def test_generation_slots_multiturn():
    msgs = messages_from_raw(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": ""},
        ]
    )
    assert generation_slots(msgs) == [3]


def test_generation_slots_none_when_conversation_is_complete():
    msgs = messages_from_raw(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    )
    assert generation_slots(msgs) == []


def test_generation_slots_detects_multiple_open_slots():
    msgs = messages_from_raw(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": ""},
        ]
    )
    assert generation_slots(msgs) == [1, 3]


def test_whitespace_only_assistant_content_is_a_slot():
    # semantica: un turno assistant di soli spazi è un turno non riempito
    msgs = messages_from_raw(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "   "}]
    )
    assert generation_slots(msgs) == [1]
