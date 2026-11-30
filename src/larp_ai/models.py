"""Registro dei modelli candidati.

Il registro esiste per una ragione sola: un run deve essere ricostruibile. Repo
id, revisione, licenza e kwarg del template non possono vivere in un comando
copiato a mano, perché un refuso produce un run che sembra valido e non lo è.

Il ``system_prompt`` sta a livello di registro, non di modello: è la condizione
sperimentale condivisa, e se cambia cambia l'identità del run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REGISTRY_SCHEMA_VERSION = 1
DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "evals" / "models.json"

TOP_LEVEL_FIELDS = frozenset({"schema_version", "system_prompt", "models"})
MODEL_FIELDS = frozenset(
    {"repo_id", "revision", "license", "params_b", "model_class", "template_kwargs"}
)

_ALIAS = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")


class ModelRegistryError(ValueError):
    """Registro assente, malformato o con campi che non permettono un run onesto."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Un modello eseguibile: repo, revisione, licenza e come renderizzarlo."""

    repo_id: str
    revision: str | None
    license: str | None
    params_b: float | None
    model_class: str
    template_kwargs: dict[str, Any]
    alias: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    schema_version: int
    system_prompt: str
    models: dict[str, ModelSpec]


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> ModelRegistry:
    """Legge e valida il registro. Ogni campo sconosciuto è un errore."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelRegistryError(f"registro modelli non trovato: {path}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelRegistryError(f"registro modelli non valido ({path}): {exc}") from exc

    if not isinstance(payload, dict):
        raise ModelRegistryError(f"{path}: il registro deve essere un oggetto JSON")

    unknown = sorted(set(payload) - TOP_LEVEL_FIELDS)
    if unknown:
        raise ModelRegistryError(f"{path}: campi sconosciuti nel registro: {unknown}")
    missing = sorted(TOP_LEVEL_FIELDS - set(payload))
    if missing:
        raise ModelRegistryError(f"{path}: campi obbligatori mancanti: {missing}")

    if payload["schema_version"] != REGISTRY_SCHEMA_VERSION:
        raise ModelRegistryError(
            f"{path}: schema_version {payload['schema_version']!r} non supportata "
            f"(attesa {REGISTRY_SCHEMA_VERSION})"
        )

    system_prompt = payload["system_prompt"]
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ModelRegistryError(f"{path}: 'system_prompt' deve essere una stringa non vuota")

    raw_models = payload["models"]
    if not isinstance(raw_models, dict) or not raw_models:
        raise ModelRegistryError(f"{path}: 'models' deve essere un oggetto non vuoto")

    models: dict[str, ModelSpec] = {}
    repo_ids: dict[str, str] = {}
    for alias, raw in raw_models.items():
        if not isinstance(alias, str) or not _ALIAS.match(alias):
            raise ModelRegistryError(
                f"{path}: alias non valido {alias!r} (atteso [a-z0-9][a-z0-9._-]*)"
            )
        spec = _parse_model(alias, raw, where=f"{path}:{alias}")
        if spec.repo_id in repo_ids:
            raise ModelRegistryError(
                f"{path}: repo_id duplicato {spec.repo_id!r} ({repo_ids[spec.repo_id]} e {alias})"
            )
        repo_ids[spec.repo_id] = alias
        models[alias] = spec

    return ModelRegistry(
        schema_version=REGISTRY_SCHEMA_VERSION,
        system_prompt=system_prompt,
        models=models,
    )


def _parse_model(alias: str, raw: object, where: str) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ModelRegistryError(f"{where}: ogni modello deve essere un oggetto JSON")

    unknown = sorted(set(raw) - MODEL_FIELDS)
    if unknown:
        raise ModelRegistryError(f"{where}: campi sconosciuti: {unknown}")
    missing = sorted(MODEL_FIELDS - set(raw))
    if missing:
        raise ModelRegistryError(f"{where}: campi obbligatori mancanti: {missing}")

    repo_id = raw["repo_id"]
    if not isinstance(repo_id, str) or "/" not in repo_id or any(c.isspace() for c in repo_id):
        raise ModelRegistryError(f"{where}: repo_id non valido {repo_id!r} (atteso 'org/modello')")

    revision = raw["revision"]
    if not isinstance(revision, str) or not _REVISION.match(revision):
        raise ModelRegistryError(
            f"{where}: revision deve essere un commit di 40 caratteri esadecimali, "
            f"ricevuto {revision!r}"
        )

    license_name = raw["license"]
    if not isinstance(license_name, str) or not license_name.strip():
        raise ModelRegistryError(f"{where}: 'license' deve essere una stringa non vuota")

    params_b = raw["params_b"]
    if isinstance(params_b, bool) or not isinstance(params_b, (int, float)) or params_b <= 0:
        raise ModelRegistryError(f"{where}: 'params_b' deve essere un numero positivo")

    model_class = raw["model_class"]
    if not isinstance(model_class, str) or not model_class.isidentifier():
        raise ModelRegistryError(
            f"{where}: 'model_class' deve essere un nome di classe, ricevuto {model_class!r}"
        )

    kwargs = raw["template_kwargs"]
    if not isinstance(kwargs, dict):
        raise ModelRegistryError(f"{where}: 'template_kwargs' deve essere un oggetto")
    for key, value in kwargs.items():
        if not isinstance(key, str) or not key.strip():
            raise ModelRegistryError(f"{where}: chiave di template_kwargs non valida: {key!r}")
        if not isinstance(value, (str, bool, int, float)) and value is not None:
            raise ModelRegistryError(
                f"{where}: template_kwargs[{key!r}] non è un valore JSON scalare"
            )

    return ModelSpec(
        repo_id=repo_id,
        revision=revision,
        license=license_name,
        params_b=float(params_b),
        model_class=model_class,
        template_kwargs=dict(kwargs),
        alias=alias,
    )


def resolve_model(name: str, registry: ModelRegistry) -> ModelSpec:
    """Risolve un alias del registro, oppure accetta un repo id nudo.

    Un repo id nudo **non** ha revisione: chi lo usa deve passarla a mano, perché
    ``main`` non è una revisione e il run non sarebbe riproducibile.
    """
    if name in registry.models:
        return registry.models[name]
    if "/" in name:
        if any(char.isspace() for char in name) or name.count("/") != 1:
            raise ValueError(f"repo id non valido: {name!r}")
        return ModelSpec(
            repo_id=name,
            revision=None,
            license=None,
            params_b=None,
            model_class="AutoModelForCausalLM",
            template_kwargs={},
            alias=None,
        )
    available = ", ".join(sorted(registry.models))
    raise ValueError(f"modello sconosciuto: {name!r} (alias disponibili: {available})")
