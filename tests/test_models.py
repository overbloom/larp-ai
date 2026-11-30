"""Registro dei modelli: l'unico posto dove vivono repo id e revisioni.

Un alias sbagliato o una revisione non pinnata rendono un run non riproducibile
senza dare errore, quindi la validazione è chiusa: campi noti, revisione a 40
caratteri esadecimali, alias unici. Il ``system_prompt`` sta qui perché è parte
della condizione sperimentale, non del singolo prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from larp_ai.models import (
    DEFAULT_REGISTRY,
    ModelRegistryError,
    ModelSpec,
    load_registry,
    resolve_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _registry_payload(**overrides):
    payload = {
        "schema_version": 1,
        "system_prompt": "Stai larpando.",
        "models": {
            "alpha": {
                "repo_id": "org/alpha",
                "revision": "a" * 40,
                "license": "Apache-2.0",
                "params_b": 1.5,
                "model_class": "AutoModelForCausalLM",
                "template_kwargs": {"enable_thinking": False},
            }
        },
    }
    payload.update(overrides)
    return payload


def _write(tmp_path: Path, payload) -> Path:
    path = tmp_path / "models.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_default_registry_exists_and_declares_the_four_candidates():
    registry = load_registry(DEFAULT_REGISTRY)
    assert set(registry.models) == {
        "smollm3-3b",
        "eurollm-1.7b-instruct",
        "qwen3-1.7b",
        "qwen3.5-0.8b",
    }
    assert registry.system_prompt.strip()


def test_default_system_prompt_defines_a_scene_not_an_assistant():
    prompt = load_registry(DEFAULT_REGISTRY).system_prompt.lower()
    assert "scena" in prompt
    assert "non sei un assistente" in prompt
    assert "italiano" in prompt
    assert "fantasy" in prompt


def test_every_default_revision_is_pinned_to_a_commit():
    for spec in load_registry(DEFAULT_REGISTRY).models.values():
        assert len(spec.revision) == 40
        assert all(char in "0123456789abcdef" for char in spec.revision)


def test_default_licenses_are_permissive_and_recorded():
    for spec in load_registry(DEFAULT_REGISTRY).models.values():
        assert spec.license == "Apache-2.0"
        assert spec.params_b > 0


def test_default_models_declare_a_valid_model_class_and_kwargs():
    for spec in load_registry(DEFAULT_REGISTRY).models.values():
        assert spec.model_class.isidentifier()
        assert isinstance(dict(spec.template_kwargs), dict)


def test_smollm3_freezes_the_template_date():
    spec = load_registry(DEFAULT_REGISTRY).models["smollm3-3b"]
    assert spec.template_kwargs["strftime_now"] == "2026-10-19"
    assert spec.template_kwargs["enable_thinking"] is False


def test_qwen35_uses_the_multimodal_class():
    spec = load_registry(DEFAULT_REGISTRY).models["qwen3.5-0.8b"]
    assert spec.model_class == "Qwen3_5ForConditionalGeneration"


def test_eurollm_does_not_invent_thinking_kwargs():
    spec = load_registry(DEFAULT_REGISTRY).models["eurollm-1.7b-instruct"]
    assert dict(spec.template_kwargs) == {}


def test_load_registry_round_trips_a_valid_file(tmp_path):
    registry = load_registry(_write(tmp_path, _registry_payload()))
    spec = registry.models["alpha"]
    assert spec.repo_id == "org/alpha"
    assert spec.revision == "a" * 40
    assert dict(spec.template_kwargs) == {"enable_thinking": False}


def test_resolve_alias_returns_the_full_spec(tmp_path):
    registry = load_registry(_write(tmp_path, _registry_payload()))
    spec = resolve_model("alpha", registry)
    assert isinstance(spec, ModelSpec)
    assert spec == registry.models["alpha"]
    assert registry.system_prompt == "Stai larpando."


def test_resolve_raw_repo_id_has_no_pinned_revision(tmp_path):
    registry = load_registry(_write(tmp_path, _registry_payload()))
    spec = resolve_model("other/model", registry)
    assert spec.repo_id == "other/model"
    assert spec.revision is None
    assert dict(spec.template_kwargs) == {}


def test_resolve_unknown_alias_lists_the_available_ones(tmp_path):
    registry = load_registry(_write(tmp_path, _registry_payload()))
    with pytest.raises(ValueError, match="alpha"):
        resolve_model("beta", registry)


def test_registry_rejects_a_missing_field(tmp_path):
    payload = _registry_payload()
    del payload["system_prompt"]
    with pytest.raises(ModelRegistryError, match="system_prompt"):
        load_registry(_write(tmp_path, payload))


def test_registry_rejects_an_unknown_top_level_field(tmp_path):
    payload = _registry_payload(extra=True)
    with pytest.raises(ModelRegistryError, match="extra"):
        load_registry(_write(tmp_path, payload))


def test_registry_rejects_an_unknown_model_field(tmp_path):
    payload = _registry_payload()
    payload["models"]["alpha"]["templat_kwargs"] = {}
    with pytest.raises(ModelRegistryError, match="templat_kwargs"):
        load_registry(_write(tmp_path, payload))


def test_registry_rejects_a_mutable_revision(tmp_path):
    payload = _registry_payload()
    payload["models"]["alpha"]["revision"] = "main"
    with pytest.raises(ModelRegistryError, match="revision"):
        load_registry(_write(tmp_path, payload))


def test_registry_rejects_duplicate_repo_ids(tmp_path):
    payload = _registry_payload()
    payload["models"]["beta"] = dict(payload["models"]["alpha"])
    with pytest.raises(ModelRegistryError, match="duplicat"):
        load_registry(_write(tmp_path, payload))


def test_registry_rejects_a_malformed_alias(tmp_path):
    payload = _registry_payload()
    payload["models"]["Alpha!"] = payload["models"].pop("alpha")
    with pytest.raises(ModelRegistryError, match="alias"):
        load_registry(_write(tmp_path, payload))


def test_registry_rejects_a_non_object_payload(tmp_path):
    path = tmp_path / "models.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="oggetto"):
        load_registry(path)


def test_missing_registry_is_a_clear_error(tmp_path):
    with pytest.raises(ModelRegistryError, match="non trovato"):
        load_registry(tmp_path / "assente.json")
