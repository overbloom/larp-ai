"""Identità dei run.

``run_id`` e ``config.json`` devono essere ricostruibili e confrontabili fra
processi e macchine: per questo l'hash viene da ``sha256`` di un JSON canonico
(l'``hash()`` di Python è salato da ``PYTHONHASHSEED`` e cambierebbe a ogni
processo) e nessun campo dipende dal tempo.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from larp_ai.decoding import Decoding
from larp_ai.metrics import METRICS_VERSION
from larp_ai.textnorm import NORMALIZATION_VERSION

CONFIG_SCHEMA_VERSION = 2
CONFIG_FILENAME = "config.json"

# Campi che identificano un run: se cambia uno di questi, i risultati non sono
# confrontabili e non possono convivere nella stessa directory.
IDENTITY_FIELDS = (
    "model_ref",
    "revision",
    "quantization",
    "backend",
    "backend_metadata_sha256",
    "decoding_hash",
    "seed",
    "samples",
    "promptset_sha256",
    "template_sha256",
)

_SLUG_INVALID = re.compile(r"[^a-z0-9._\-]+")


class RunDirConflict(RuntimeError):
    """La directory di run esiste già con una configurazione incompatibile."""


def slugify(model_ref: str) -> str:
    """Parte di ``run_id`` derivata dal modello: ``Qwen/Qwen3.5-0.8B`` → ``qwen__qwen3.5-0.8b``."""
    if not isinstance(model_ref, str):
        raise ValueError(f"model_ref deve essere str, ricevuto {type(model_ref).__name__}")
    slug = _SLUG_INVALID.sub("-", model_ref.strip().lower().replace("/", "__")).strip("-_")
    if not slug:
        raise ValueError(f"model_ref non utilizzabile come slug: {model_ref!r}")
    return slug


def _token(value: str) -> str:
    cleaned = _SLUG_INVALID.sub("-", str(value).strip().lower()).strip("-_")
    if not cleaned:
        raise ValueError(f"valore non utilizzabile nel run_id: {value!r}")
    return cleaned


def make_run_id(
    *,
    model_ref: str,
    backend: str,
    decoding: Decoding,
    seed: int,
    quant: str | None = None,
) -> str:
    """``<slug>[__<quant>]__<backend>__<decoding_hash8>__<seed>``."""
    parts = [slugify(model_ref)]
    if quant:
        parts.append(_token(quant))
    parts.append(_token(backend))
    parts.append(decoding.hash8())
    if int(seed) < 0:
        raise ValueError(f"seed negativa: {seed}")
    parts.append(str(int(seed)))
    return "__".join(parts)


def canonical_json(payload: object) -> str:
    """JSON canonico per hash e confronti (chiavi ordinate, unicode non escapato)."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: str | Path) -> str:
    """sha256 di un file: usato per fissare promptset e template."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(payload: object) -> str:
    """sha256 di un payload JSON canonico (per i campi derivati del config)."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _git_state(repo_root: str | Path | None) -> dict[str, Any]:
    """Commit e sporcizia dell'albero, best effort: mai un errore fatale."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": dirty}


def build_config(
    *,
    run_id: str,
    model_ref: str,
    backend: str,
    decoding: Decoding,
    seed: int,
    metadata: Mapping[str, Any] | None = None,
    promptset: Mapping[str, Any] | None = None,
    template: Mapping[str, Any] | None = None,
    revision: str | None = None,
    quantization: str | None = None,
    samples: int = 1,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Costruisce il ``config.json`` di un run. Nessun campo è opzionale per caso."""
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_ref": model_ref,
        "model_slug": slugify(model_ref),
        "revision": revision,
        "quantization": quantization,
        "backend": backend,
        "backend_metadata": dict(metadata or {}),
        "backend_metadata_sha256": _digest(dict(metadata or {})),
        "decoding": decoding.to_dict(),
        "decoding_hash": decoding.hash8(),
        "seed": int(seed),
        "samples": int(samples),
        "promptset": dict(promptset) if promptset else None,
        "template": dict(template) if template else None,
        "metrics_version": METRICS_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "code": _git_state(repo_root),
        "env": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
    }


def config_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """I campi che rendono due run non confrontabili se differiscono."""
    promptset = config.get("promptset") or {}
    template = config.get("template") or {}
    return {
        "model_ref": config.get("model_ref"),
        "revision": config.get("revision"),
        "quantization": config.get("quantization"),
        "backend": config.get("backend"),
        "backend_metadata_sha256": config.get("backend_metadata_sha256"),
        "decoding_hash": config.get("decoding_hash"),
        "seed": config.get("seed"),
        "samples": config.get("samples", 1),
        "promptset_sha256": promptset.get("sha256"),
        "template_sha256": template.get("sha256"),
    }


def read_existing_config(run_dir: str | Path) -> dict[str, Any] | None:
    """Legge il ``config.json`` di un run, se c'è.

    Un file illeggibile **non** è "nessun config": è un conflitto, perché senza
    identità non si può decidere se le righe presenti appartengono a questa
    configurazione. Trattarlo come assente permetterebbe di mescolare due run.
    """
    path = Path(run_dir) / CONFIG_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunDirConflict(
            f"config.json illeggibile in {path}: {exc}; usa --force per sovrascrivere"
        ) from exc


def assert_run_dir_compatible(
    run_dir: str | Path, config: Mapping[str, Any], *, force: bool = False
) -> None:
    """Rifiuta di riusare una directory di run con un'identità diversa.

    Senza questo controllo due revisioni diverse dello stesso modello scrivono
    nella stessa cartella e i risultati diventano inattribuibili.
    """
    path = Path(run_dir) / CONFIG_FILENAME
    existing = read_existing_config(run_dir)
    if existing is None:
        return

    old, new = config_identity(existing), config_identity(config)
    differences = {
        field: (old.get(field), new.get(field))
        for field in IDENTITY_FIELDS
        if old.get(field) != new.get(field)
    }
    if differences and not force:
        detail = ", ".join(
            f"{field}: {before!r} -> {after!r}" for field, (before, after) in differences.items()
        )
        raise RunDirConflict(
            f"configurazione incompatibile in {path} ({detail}); usa --force per sovrascrivere"
        )


def write_config(run_dir: str | Path, config: Mapping[str, Any]) -> Path:
    """Scrive ``config.json`` in modo deterministico e atomico.

    Atomico perché un crash a metà scrittura lascerebbe un config illeggibile, e
    un config illeggibile blocca i run successivi (è un conflitto, non un'assenza).
    """
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CONFIG_FILENAME
    body = json.dumps(config, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(body, encoding="utf-8")
    os.replace(temporary, path)
    return path
