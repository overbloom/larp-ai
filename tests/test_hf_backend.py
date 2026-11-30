"""Il backend hf sul modello più piccolo del registro (Qwen3.5-0.8B).

Verifica il contratto vero: caricamento a revisione pinnata, determinismo a
parità di seed, nessun token speciale nel testo, ``finish_reason`` coerente.
Il modello è scelto perché è il caso difficile: classe ``Qwen3_5ForConditionalGeneration``
e ``enable_thinking=False``, non ``AutoModelForCausalLM``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from larp_ai.backends.base import BackendError  # noqa: E402
from larp_ai.backends.hf import HfBackend  # noqa: E402
from larp_ai.decoding import Decoding  # noqa: E402
from larp_ai.messages import messages_from_raw  # noqa: E402
from larp_ai.models import DEFAULT_REGISTRY, load_registry  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.network]

ALIAS = "qwen3.5-0.8b"
MESSAGES = messages_from_raw(
    [
        {"role": "system", "content": "Stai larpando."},
        {"role": "user", "content": "Fra, il router sente l'umore?"},
    ]
)
DECODING = Decoding(max_new_tokens=32, seed=42)


@pytest.fixture(scope="module")
def spec():
    return load_registry(DEFAULT_REGISTRY).models[ALIAS]


@pytest.fixture(scope="module")
def backend(spec):
    instance = HfBackend(
        model_class=spec.model_class,
        template_kwargs=spec.template_kwargs,
    )
    instance.load(spec.repo_id, revision=spec.revision)
    yield instance
    instance.unload()


def test_metadata_records_the_pinned_revision(backend, spec):
    metadata = backend.metadata()
    assert metadata["revision"] == spec.revision
    assert metadata["revision_resolved"].startswith(spec.revision[:12])
    assert metadata["model_class"] == spec.model_class
    assert metadata["dtype"] == "bfloat16"
    assert metadata["device_name"]


def test_chat_template_is_exposed(backend):
    assert "assistant" in backend.chat_template()


def test_rendering_contains_the_system_prompt(backend):
    rendered = backend.render(MESSAGES)
    assert "Stai larpando." in rendered
    assert "router sente l'umore" in rendered


def test_same_seed_gives_the_same_text(backend):
    first = backend.generate(MESSAGES, DECODING)
    second = backend.generate(MESSAGES, DECODING)
    assert first.text == second.text
    assert first.finish_reason == second.finish_reason


def test_generated_text_contains_no_special_tokens(backend):
    result = backend.generate(MESSAGES, DECODING)
    assert result.text.strip()
    assert "<|" not in result.text
    assert "|>" not in result.text


def test_finish_reason_is_stop_or_length(backend):
    result = backend.generate(MESSAGES, DECODING)
    assert result.finish_reason in {"stop", "length"}
    assert result.n_new_tokens > 0
    assert result.n_prompt_tokens > 0
    assert result.prompt_text


def test_a_different_seed_can_change_the_text(backend):
    base = backend.generate(MESSAGES, DECODING)
    other = backend.generate(MESSAGES, Decoding(max_new_tokens=32, seed=7))
    assert base.text != other.text


def test_unload_is_safe_and_blocks_generation(spec):
    instance = HfBackend(model_class=spec.model_class, template_kwargs=spec.template_kwargs)
    instance.load(spec.repo_id, revision=spec.revision)
    instance.unload()
    instance.unload()
    with pytest.raises(BackendError, match="load"):
        instance.generate(MESSAGES, DECODING)
