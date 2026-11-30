"""Manifest immutabile e composizione del set di valutazione.

Il manifest serve a rendere l'immutabilità verificabile: se un byte di
`public.jsonl` o `heldout.jsonl` cambia, `verify_manifest` deve fallire. La
composizione (120/30 e le quote per categoria) è un contratto del protocollo,
non una convenzione: un set fuori quota falsa i win-rate per categoria.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from larp_ai.eval.dataset import (
    COMPOSITION_V0,
    HELD_OUT_COMPOSITION_V0,
    PUBLIC_COMPOSITION_V0,
    DatasetError,
    build_manifest,
    check_composition,
    verify_manifest,
    write_manifest,
)


def _record(prompt_id: str, *, category: str = "absurd_lore", held_out: bool = False):
    return {
        "id": prompt_id,
        "messages": [{"role": "user", "content": f"prompt {prompt_id}"}],
        "category": category,
        "intent": "prova",
        "difficulty": "easy",
        "held_out": held_out,
    }


def _dataset(tmp_path: Path, *, public=None, heldout=None) -> Path:
    public = public if public is not None else [_record("p1"), _record("p2")]
    heldout = heldout if heldout is not None else [_record("h1", held_out=True)]
    directory = tmp_path / "v0"
    directory.mkdir()
    for name, records in (("public.jsonl", public), ("heldout.jsonl", heldout)):
        body = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
        (directory / name).write_text(body, encoding="utf-8")
    return directory


def _small_kwargs():
    return {
        "expected_public": 2,
        "expected_held_out": 1,
        "composition": {"absurd_lore": 3},
        # Il fixture è piccolo: le quote per file del set v0 non si applicano.
        "public_composition": None,
        "held_out_composition": None,
    }


def test_composition_v0_matches_the_spec():
    assert COMPOSITION_V0 == {
        "shitposting_comeback": 37,
        "absurd_lore": 30,
        "roleplay_multiturn": 30,
        "pseudo_academic": 23,
        "contradiction": 15,
        "register_shift": 15,
    }
    assert sum(COMPOSITION_V0.values()) == 150
    assert sum(PUBLIC_COMPOSITION_V0.values()) == 120
    assert sum(HELD_OUT_COMPOSITION_V0.values()) == 30
    assert {
        category: PUBLIC_COMPOSITION_V0[category] + HELD_OUT_COMPOSITION_V0[category]
        for category in COMPOSITION_V0
    } == COMPOSITION_V0


def test_check_composition_reports_counts_and_categories(tmp_path):
    summary = check_composition(_dataset(tmp_path), **_small_kwargs())
    assert summary["public"] == 2
    assert summary["held_out"] == 1
    assert summary["total"] == 3
    assert summary["composition"] == {"absurd_lore": 3}


def test_check_composition_rejects_wrong_public_count(tmp_path):
    with pytest.raises(DatasetError, match="120|2"):
        check_composition(_dataset(tmp_path), **{**_small_kwargs(), "expected_public": 120})


def test_check_composition_rejects_wrong_held_out_count(tmp_path):
    with pytest.raises(DatasetError, match="held|1"):
        check_composition(_dataset(tmp_path), **{**_small_kwargs(), "expected_held_out": 30})


def test_check_composition_rejects_wrong_category_quota(tmp_path):
    with pytest.raises(DatasetError, match="categor|absurd_lore"):
        check_composition(
            _dataset(tmp_path),
            **{**_small_kwargs(), "composition": {"absurd_lore": 2}},
        )


def test_check_composition_rejects_wrong_per_file_quota(tmp_path):
    directory = _dataset(tmp_path)
    with pytest.raises(DatasetError, match="pubblico"):
        check_composition(
            directory,
            **{
                **_small_kwargs(),
                "public_composition": {"absurd_lore": 1},
                "held_out_composition": None,
            },
        )


def test_check_composition_rejects_swapped_per_file_quotas(tmp_path):
    # Totale corretto (3 absurd_lore) ma quote per file invertite: il set non è
    # quello dichiarato anche se la somma torna.
    directory = _dataset(tmp_path)
    with pytest.raises(DatasetError, match="pubblico|held-out"):
        check_composition(
            directory,
            **{
                **_small_kwargs(),
                "public_composition": {"absurd_lore": 1},
                "held_out_composition": {"absurd_lore": 2},
            },
        )


def test_check_composition_accepts_explicit_zero_quota(tmp_path):
    directory = _dataset(tmp_path)
    summary = check_composition(
        directory,
        **{
            **_small_kwargs(),
            "public_composition": {"absurd_lore": 2, "register_shift": 0},
        },
    )
    assert summary["public_composition"] == {"absurd_lore": 2}


def test_check_composition_rejects_held_out_record_in_public_file(tmp_path):
    directory = _dataset(tmp_path, public=[_record("p1", held_out=True), _record("p2")])
    with pytest.raises(DatasetError, match="held_out|public"):
        check_composition(directory, **_small_kwargs())


def test_check_composition_rejects_public_record_in_held_out_file(tmp_path):
    directory = _dataset(tmp_path, heldout=[_record("h1", held_out=False)])
    with pytest.raises(DatasetError, match="held_out|heldout"):
        check_composition(directory, **_small_kwargs())


def test_build_manifest_counts_and_hashes(tmp_path):
    directory = _dataset(tmp_path)
    manifest = build_manifest(directory, **_small_kwargs())
    assert manifest["public"]["count"] == 2
    assert manifest["held_out"]["count"] == 1
    assert manifest["total"] == 3
    assert len(manifest["public"]["sha256"]) == 64
    assert len(manifest["held_out"]["sha256"]) == 64
    assert manifest["public"]["sha256"] != manifest["held_out"]["sha256"]


def test_manifest_does_not_contain_prompt_text(tmp_path):
    directory = _dataset(tmp_path, heldout=[_record("h1", held_out=True)])
    manifest = build_manifest(directory, **_small_kwargs())
    serialized = json.dumps(manifest, ensure_ascii=False)
    assert "prompt h1" not in serialized
    assert "prompt p1" not in serialized


def test_verify_manifest_accepts_unchanged_files(tmp_path):
    directory = _dataset(tmp_path)
    write_manifest(directory, **_small_kwargs())
    verify_manifest(directory, **_small_kwargs())


def test_verify_manifest_rejects_changed_bytes(tmp_path):
    directory = _dataset(tmp_path)
    write_manifest(directory, **_small_kwargs())
    with (directory / "public.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(DatasetError, match="sha256|manifest"):
        verify_manifest(directory, **_small_kwargs())


def test_verify_manifest_rejects_wrong_counts(tmp_path):
    directory = _dataset(tmp_path)
    write_manifest(directory, **_small_kwargs())
    with pytest.raises(DatasetError, match="manifest|count"):
        verify_manifest(directory, **{**_small_kwargs(), "expected_public": 1})


def test_verify_manifest_requires_the_file(tmp_path):
    directory = _dataset(tmp_path)
    with pytest.raises(DatasetError, match="MANIFEST|manifest"):
        verify_manifest(directory, **_small_kwargs())


def test_write_manifest_is_deterministic(tmp_path):
    directory = _dataset(tmp_path)
    first = write_manifest(directory, **_small_kwargs())
    second = write_manifest(directory, **_small_kwargs())
    assert first == second
