"""Composizione e manifest immutabile del set di valutazione.

Il manifest non contiene testo dei prompt: solo conteggi, quote per categoria e
hash dei file. Gli held-out restano fuori dalla pubblicazione, ma il loro hash
nel manifest prova che il set congelato esisteva.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from larp_ai.eval.prompts import (
    HELD_OUT_FILENAME,
    PUBLIC_FILENAME,
    PromptCase,
    PromptSetError,
    load_prompts,
)
from larp_ai.runid import canonical_json

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "MANIFEST.json"

EXPECTED_PUBLIC_V0 = 120
EXPECTED_HELD_OUT_V0 = 30
PUBLIC_COMPOSITION_V0 = {
    "shitposting_comeback": 30,
    "absurd_lore": 24,
    "roleplay_multiturn": 24,
    "pseudo_academic": 18,
    "contradiction": 12,
    "register_shift": 12,
}
HELD_OUT_COMPOSITION_V0 = {
    "shitposting_comeback": 7,
    "absurd_lore": 6,
    "roleplay_multiturn": 6,
    "pseudo_academic": 5,
    "contradiction": 3,
    "register_shift": 3,
}
COMPOSITION_V0 = {
    "shitposting_comeback": 37,
    "absurd_lore": 30,
    "roleplay_multiturn": 30,
    "pseudo_academic": 23,
    "contradiction": 15,
    "register_shift": 15,
}


class DatasetError(ValueError):
    """Set di valutazione fuori composizione o manifest non verificabile."""


def _counter(cases: list[PromptCase]) -> dict[str, int]:
    return dict(sorted(Counter(case.category for case in cases).items()))


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise DatasetError(f"file del set illeggibile: {path}") from exc


def _check_quota(actual: dict[str, int], expected: dict[str, int], label: str) -> None:
    expected = {category: count for category, count in sorted(expected.items()) if count != 0}
    if actual != expected:
        differences = {
            category: {"attesi": expected.get(category, 0), "trovati": actual.get(category, 0)}
            for category in sorted(set(expected) | set(actual))
            if expected.get(category, 0) != actual.get(category, 0)
        }
        raise DatasetError(f"composizione {label} diversa dal contratto: {differences}")


def check_composition(
    directory: str | Path,
    *,
    expected_public: int = EXPECTED_PUBLIC_V0,
    expected_held_out: int = EXPECTED_HELD_OUT_V0,
    composition: dict[str, int] = COMPOSITION_V0,
    public_composition: dict[str, int] | None = PUBLIC_COMPOSITION_V0,
    held_out_composition: dict[str, int] | None = HELD_OUT_COMPOSITION_V0,
) -> dict:
    """Valida conteggi, quote per categoria e coerenza dei flag held_out.

    Le quote sono controllate due volte: sul totale e su ciascun file. Senza il
    secondo controllo uno scambio fra pubblico e held-out che conserva il totale
    passerebbe, e il set sarebbe diverso da quello dichiarato.
    """
    directory = Path(directory)
    public_path = directory / PUBLIC_FILENAME
    held_out_path = directory / HELD_OUT_FILENAME

    try:
        public = load_prompts(public_path)
        held_out = load_prompts(held_out_path)
        # Il caricamento congiunto è ciò che intercetta i duplicati fra i due file.
        load_prompts(directory, include_held_out=True)
    except PromptSetError as exc:
        raise DatasetError(str(exc)) from exc

    if len(public) != expected_public:
        raise DatasetError(
            f"attesi {expected_public} prompt pubblici in {public_path.name}, trovati {len(public)}"
        )
    if len(held_out) != expected_held_out:
        raise DatasetError(
            f"attesi {expected_held_out} prompt held-out in {held_out_path.name}, "
            f"trovati {len(held_out)}"
        )
    if any(case.held_out for case in public):
        raise DatasetError(
            f"{public_path.name} contiene un prompt marcato held_out=true: "
            "i due insiemi non sono più separati"
        )
    if any(not case.held_out for case in held_out):
        raise DatasetError(
            f"{held_out_path.name} contiene un prompt marcato held_out=false: "
            "verrebbe pubblicato come pubblico"
        )

    actual = _counter([*public, *held_out])
    expected = dict(sorted(composition.items()))
    if actual != expected:
        differences = {
            category: {"attesi": expected.get(category, 0), "trovati": actual.get(category, 0)}
            for category in sorted(set(expected) | set(actual))
            if expected.get(category, 0) != actual.get(category, 0)
        }
        raise DatasetError(f"composizione per categoria diversa dal contratto: {differences}")

    public_counts = _counter(public)
    held_out_counts = _counter(held_out)
    if public_composition is not None:
        _check_quota(public_counts, public_composition, f"del file pubblico ({public_path.name})")
    if held_out_composition is not None:
        _check_quota(
            held_out_counts, held_out_composition, f"del file held-out ({held_out_path.name})"
        )

    return {
        "public": len(public),
        "held_out": len(held_out),
        "total": len(public) + len(held_out),
        "composition": actual,
        "public_composition": public_counts,
        "held_out_composition": held_out_counts,
    }


def build_manifest(
    directory: str | Path,
    *,
    expected_public: int = EXPECTED_PUBLIC_V0,
    expected_held_out: int = EXPECTED_HELD_OUT_V0,
    composition: dict[str, int] = COMPOSITION_V0,
    public_composition: dict[str, int] | None = PUBLIC_COMPOSITION_V0,
    held_out_composition: dict[str, int] | None = HELD_OUT_COMPOSITION_V0,
) -> dict:
    """Costruisce il manifest deterministico del set (nessun timestamp)."""
    directory = Path(directory)
    summary = check_composition(
        directory,
        expected_public=expected_public,
        expected_held_out=expected_held_out,
        composition=composition,
        public_composition=public_composition,
        held_out_composition=held_out_composition,
    )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "total": summary["total"],
        "composition": summary["composition"],
        "public": {
            "count": summary["public"],
            "sha256": _sha256(directory / PUBLIC_FILENAME),
            "composition": summary["public_composition"],
        },
        "held_out": {
            "count": summary["held_out"],
            "sha256": _sha256(directory / HELD_OUT_FILENAME),
            "composition": summary["held_out_composition"],
        },
    }


def write_manifest(
    directory: str | Path,
    *,
    expected_public: int = EXPECTED_PUBLIC_V0,
    expected_held_out: int = EXPECTED_HELD_OUT_V0,
    composition: dict[str, int] = COMPOSITION_V0,
    public_composition: dict[str, int] | None = PUBLIC_COMPOSITION_V0,
    held_out_composition: dict[str, int] | None = HELD_OUT_COMPOSITION_V0,
) -> dict:
    """Scrive ``MANIFEST.json`` e restituisce il manifest scritto."""
    directory = Path(directory)
    manifest = build_manifest(
        directory,
        expected_public=expected_public,
        expected_held_out=expected_held_out,
        composition=composition,
        public_composition=public_composition,
        held_out_composition=held_out_composition,
    )
    (directory / MANIFEST_FILENAME).write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(
    directory: str | Path,
    *,
    expected_public: int = EXPECTED_PUBLIC_V0,
    expected_held_out: int = EXPECTED_HELD_OUT_V0,
    composition: dict[str, int] = COMPOSITION_V0,
    public_composition: dict[str, int] | None = PUBLIC_COMPOSITION_V0,
    held_out_composition: dict[str, int] | None = HELD_OUT_COMPOSITION_V0,
) -> dict:
    """Confronta il manifest su disco con lo stato attuale del set."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise DatasetError(f"MANIFEST.json mancante in {directory}")
    try:
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"MANIFEST.json illeggibile: {exc}") from exc

    try:
        current = build_manifest(
            directory,
            expected_public=expected_public,
            expected_held_out=expected_held_out,
            composition=composition,
            public_composition=public_composition,
            held_out_composition=held_out_composition,
        )
    except DatasetError as exc:
        raise DatasetError(f"manifest non verificabile: {exc}") from exc

    if stored != current:
        raise DatasetError(
            "il manifest non corrisponde al set: sha256 o conteggi sono cambiati dopo il freeze"
        )
    return stored
