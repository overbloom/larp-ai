"""I quattro candidati, resi con il template dichiarato nel registro.

Questi test non generano: scaricano solo i tokenizer e verificano che il
rendering che il backend userà davvero sia quello che il registro dichiara.
Senza, un ``enable_thinking`` ignorato o una data non congelata passerebbe
inosservato fino al primo run vero.

Sono marcati ``network`` (scaricano da HF) e ``gpu`` (girano solo sul ferro
giusto, insieme al resto del gate M1).
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from larp_ai.backends.hf import _assert_template_supports, _materialize_template_kwargs  # noqa: E402
from larp_ai.messages import messages_from_raw  # noqa: E402
from larp_ai.models import DEFAULT_REGISTRY, load_registry  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.network]

MESSAGES = messages_from_raw(
    [
        {"role": "system", "content": "Stai larpando."},
        {"role": "user", "content": "Fra, il router sente l'umore?"},
    ]
)

CANDIDATES = ("smollm3-3b", "eurollm-1.7b-instruct", "qwen3-1.7b", "qwen3.5-0.8b")


@pytest.fixture(scope="module")
def registry():
    return load_registry(DEFAULT_REGISTRY)


@pytest.fixture(scope="module")
def tokenizers(registry):
    return {
        alias: transformers.AutoTokenizer.from_pretrained(
            registry.models[alias].repo_id, revision=registry.models[alias].revision
        )
        for alias in CANDIDATES
    }


def _render(tokenizer, spec, kwargs=None):
    return tokenizer.apply_chat_template(
        [{"role": m.role, "content": m.content} for m in MESSAGES],
        tokenize=False,
        add_generation_prompt=True,
        **_materialize_template_kwargs(spec.template_kwargs if kwargs is None else kwargs),
    )


@pytest.mark.parametrize("alias", CANDIDATES)
def test_candidate_declares_a_chat_template(alias, registry, tokenizers):
    spec = registry.models[alias]
    template = tokenizers[alias].chat_template
    assert template, f"{spec.repo_id} non dichiara un chat template"
    _assert_template_supports(template, spec.template_kwargs)


@pytest.mark.parametrize("alias", CANDIDATES)
def test_rendering_includes_the_system_and_user_turns(alias, registry, tokenizers):
    spec = registry.models[alias]
    rendered = _render(tokenizers[alias], spec)
    assert "Stai larpando." in rendered
    assert "router sente l'umore" in rendered
    # La coda del prompt deve aprire il turno dell'assistente: se finisse sul
    # turno utente, il modello continuerebbe il testo invece di rispondere.
    assert "assistant" in rendered[-200:].lower()


@pytest.mark.parametrize("alias", CANDIDATES)
def test_rendering_is_deterministic(alias, registry, tokenizers):
    spec = registry.models[alias]
    assert _render(tokenizers[alias], spec) == _render(tokenizers[alias], spec)


def test_smollm3_freezes_the_date_in_the_prompt(registry, tokenizers):
    spec = registry.models["smollm3-3b"]
    rendered = _render(tokenizers["smollm3-3b"], spec)
    assert "19 October 2026" in rendered
    assert _render(tokenizers["smollm3-3b"], spec) == rendered


@pytest.mark.parametrize("alias", ("qwen3-1.7b", "qwen3.5-0.8b"))
def test_qwen_enable_thinking_false_really_changes_the_prompt(alias, registry, tokenizers):
    """Se il flag fosse ignorato dal template, il registro starebbe mentendo."""
    spec = registry.models[alias]
    off = _render(tokenizers[alias], spec, {"enable_thinking": False})
    on = _render(tokenizers[alias], spec, {"enable_thinking": True})
    assert off != on
    # Con thinking disattivato il template chiude subito il blocco: il modello
    # non può spendere max_new_tokens in ragionamento. Con il flag attivo il
    # blocco resta aperto e lo riempie il modello.
    assert off.rstrip().endswith("</think>")
    # Con il flag attivo il blocco non è pre-chiuso: lo riempie il modello.
    assert not on.rstrip().endswith("</think>")


def test_eurollm_needs_no_template_kwargs(registry, tokenizers):
    spec = registry.models["eurollm-1.7b-instruct"]
    assert dict(spec.template_kwargs) == {}
    assert _render(tokenizers["eurollm-1.7b-instruct"], spec)
