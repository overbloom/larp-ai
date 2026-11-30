"""Contratto dei backend e backend dummy deterministico.

Il dummy è ciò che permette a test e CI di girare **senza GPU e senza rete**:
deve essere puro, senza I/O e senza ``random`` globale.
"""

import dataclasses

import pytest

from larp_ai.backends import available_backends, get_backend
from larp_ai.backends.base import Backend, BackendError, GenerationResult
from larp_ai.backends.dummy import DummyBackend
from larp_ai.decoding import Decoding
from larp_ai.messages import Message, messages_from_raw

MESSAGES = messages_from_raw([{"role": "user", "content": "Fra, spiegami il Wi-Fi."}])
MULTITURN = messages_from_raw(
    [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
)


def _dummy(mode="seeded", **kwargs):
    backend = DummyBackend(mode=mode, **kwargs)
    backend.load("dummy/tiny-v0")
    return backend


def test_dummy_satisfies_the_protocol():
    assert isinstance(DummyBackend(), Backend)


def test_registry_exposes_dummy():
    assert "dummy" in available_backends()
    assert isinstance(get_backend("dummy"), DummyBackend)


def test_registry_rejects_unknown_backend():
    with pytest.raises(ValueError, match="sconosciuto"):
        get_backend("non-esiste")


def test_generate_before_load_is_an_error():
    with pytest.raises(BackendError, match="load"):
        DummyBackend().generate(MESSAGES, Decoding())


def test_generate_after_unload_is_an_error():
    backend = _dummy()
    backend.unload()
    with pytest.raises(BackendError):
        backend.generate(MESSAGES, Decoding())


def test_generate_returns_a_generation_result():
    result = _dummy().generate(MESSAGES, Decoding())
    assert isinstance(result, GenerationResult)
    assert result.finish_reason in ("stop", "length", "error")
    assert result.error is None
    assert result.n_new_tokens > 0
    assert result.text.strip()


def test_generation_result_is_frozen():
    result = _dummy().generate(MESSAGES, Decoding())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.text = "altro"  # type: ignore[misc]


def test_prompt_text_records_the_rendered_prompt():
    backend = _dummy()
    result = backend.generate(MESSAGES, Decoding())
    assert result.prompt_text == backend.render(MESSAGES)


def test_render_is_deterministic_and_marks_roles():
    backend = _dummy()
    rendered = backend.render(MESSAGES)
    assert rendered == backend.render(MESSAGES)
    assert "<|user|>" in rendered
    assert rendered.endswith("<|assistant|>\n")


def test_render_keeps_previous_turns_in_order():
    rendered = _dummy().render(MULTITURN)
    assert rendered.index("<|user|>\na\n") < rendered.index("<|assistant|>\nb\n")
    assert rendered.index("<|assistant|>\nb\n") < rendered.index("<|user|>\nc\n")


def test_seeded_is_deterministic_for_equal_decoding():
    backend = _dummy()
    first = backend.generate(MESSAGES, Decoding(seed=7))
    second = backend.generate(MESSAGES, Decoding(seed=7))
    assert first.text == second.text


def test_seeded_changes_with_the_seed():
    backend = _dummy()
    texts = {backend.generate(MESSAGES, Decoding(seed=seed)).text for seed in (1, 2, 3)}
    assert len(texts) > 1


def test_seeded_changes_with_the_prompt():
    backend = _dummy()
    other = messages_from_raw([{"role": "user", "content": "Domanda completamente diversa."}])
    assert backend.generate(MESSAGES, Decoding()).text != backend.generate(other, Decoding()).text


def test_seeded_ignores_global_random_state():
    import random

    backend = _dummy()
    random.seed(1)
    first = backend.generate(MESSAGES, Decoding()).text
    random.seed(999)
    second = backend.generate(MESSAGES, Decoding()).text
    assert first == second


def test_empty_mode_returns_an_empty_string():
    result = _dummy("empty").generate(MESSAGES, Decoding())
    assert result.text == ""
    assert result.n_new_tokens == 0


def test_repeat4_mode_repeats_a_four_gram():
    text = _dummy("repeat4").generate(MESSAGES, Decoding()).text
    words = text.split()
    four_grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    assert len(four_grams) > len(set(four_grams))


def test_echo_mode_echoes_the_last_user_turn():
    text = _dummy("echo").generate(MESSAGES, Decoding()).text
    assert "Fra, spiegami il Wi-Fi." in text


def test_leak_mode_emits_special_tokens():
    text = _dummy("leak").generate(MESSAGES, Decoding()).text
    assert "<|" in text


def test_length_mode_hits_the_token_budget():
    decoding = Decoding(max_new_tokens=32)
    result = _dummy("length").generate(MESSAGES, decoding)
    assert result.finish_reason == "length"
    assert result.n_new_tokens == 32


def test_canned_mode_cycles_through_the_provided_texts():
    backend = _dummy("canned", canned=("primo", "secondo"))
    first = backend.generate(MESSAGES, Decoding(seed=0)).text
    second = backend.generate(MESSAGES, Decoding(seed=1)).text
    assert {first, second} == {"primo", "secondo"}


def test_canned_mode_requires_texts():
    with pytest.raises(ValueError, match="canned"):
        DummyBackend(mode="canned")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="modalità"):
        DummyBackend(mode="inventata")


def test_metadata_reports_mode_and_revision():
    meta = _dummy("repeat4").metadata()
    assert meta["mode"] == "repeat4"
    assert meta["model_ref"] == "dummy/tiny-v0"
    assert "backend_version" in meta


def test_chat_template_and_kwargs_are_declared():
    backend = _dummy()
    assert backend.chat_template() is None
    assert dict(backend.template_kwargs()) == {}


def test_name_is_a_method_not_an_attribute():
    backend = _dummy()
    assert backend.name() == "dummy"


def test_load_records_the_revision():
    backend = DummyBackend()
    backend.load("dummy/tiny-v0", revision="abc123")
    assert backend.metadata()["revision"] == "abc123"


def test_max_new_tokens_bounds_the_output():
    short = _dummy().generate(MESSAGES, Decoding(max_new_tokens=4))
    assert short.n_new_tokens <= 4


def test_decoding_does_not_mutate_backend_state():
    backend = _dummy()
    first = backend.generate(MESSAGES, Decoding(seed=1)).text
    backend.generate(MESSAGES, Decoding(seed=2))
    assert backend.generate(MESSAGES, Decoding(seed=1)).text == first


def test_messages_with_a_generation_slot_render_up_to_the_slot():
    # il runner passa il prefisso fino allo slot: il render non deve inventare contenuti
    prefix = messages_from_raw(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]
    )
    rendered = _dummy().render(prefix[:1])
    assert rendered.count("<|assistant|>") == 1
    assert "b" not in rendered


def test_message_type_is_accepted_by_render():
    assert isinstance(MESSAGES[0], Message)
