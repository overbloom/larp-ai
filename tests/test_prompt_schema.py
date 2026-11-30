"""Il contratto JSON è la documentazione; il loader è l'esecuzione.

Questi test impediscono che i due divergano in silenzio: se si aggiunge una
categoria al codice e non allo schema (o viceversa), il set pubblicato e quello
validato non sono più lo stesso contratto.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from larp_ai.eval.prompts import (
    ALLOWED_FIELDS,
    CATEGORIES,
    DIFFICULTIES,
    REQUIRED_FIELDS,
    PromptSetError,
    load_prompts,
)
from larp_ai.messages import ROLES

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "evals" / "prompts" / "schema.json"


def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _record(**overrides) -> dict:
    record = {
        "id": "p0_v0_001",
        "messages": [{"role": "user", "content": "ciao"}],
        "category": "absurd_lore",
        "intent": "prova",
        "difficulty": "easy",
        "held_out": False,
    }
    record.update(overrides)
    return record


def _load(tmp_path: Path, record: dict):
    path = tmp_path / "public.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return load_prompts(path)


def test_schema_file_exists():
    assert SCHEMA_PATH.is_file()


def test_required_fields_match_the_loader():
    assert tuple(_schema()["required"]) == REQUIRED_FIELDS


def test_categories_match_the_loader():
    assert tuple(_schema()["properties"]["category"]["enum"]) == CATEGORIES


def test_difficulties_match_the_loader():
    assert tuple(_schema()["properties"]["difficulty"]["enum"]) == DIFFICULTIES


def test_roles_match_the_message_contract():
    assert tuple(_schema()["$defs"]["message"]["properties"]["role"]["enum"]) == ROLES


def test_held_out_defaults_to_false():
    assert _schema()["properties"]["held_out"]["default"] is False


def test_ids_are_slug_shaped():
    pattern = _schema()["properties"]["id"]["pattern"]
    for case in load_prompts(SCHEMA_PATH.parent / "smoke", include_held_out=True):
        assert re.match(pattern, case.id), case.id


def test_allowed_fields_match_the_schema():
    assert set(ALLOWED_FIELDS) == set(_schema()["properties"])


def test_loader_rejects_unknown_field(tmp_path):
    with pytest.raises(PromptSetError, match="non ammessi"):
        _load(tmp_path, _record(boh=1))


def test_loader_rejects_string_held_out(tmp_path):
    with pytest.raises(PromptSetError, match="held_out"):
        _load(tmp_path, _record(held_out="true"))


def test_loader_rejects_misspelled_held_out(tmp_path):
    record = _record()
    record["heldout"] = True
    with pytest.raises(PromptSetError, match="non ammessi"):
        _load(tmp_path, record)


def test_loader_rejects_invalid_id(tmp_path):
    with pytest.raises(PromptSetError, match="id"):
        _load(tmp_path, _record(id="P0 v0 1"))


def test_loader_rejects_extra_message_field(tmp_path):
    messages = [{"role": "user", "content": "ciao", "name": "x"}]
    with pytest.raises(PromptSetError, match="non ammessi"):
        _load(tmp_path, _record(messages=messages))


def test_loader_rejects_message_without_content(tmp_path):
    with pytest.raises(PromptSetError, match="obbligatori"):
        _load(tmp_path, _record(messages=[{"role": "user"}]))


def test_loader_rejects_non_string_author(tmp_path):
    with pytest.raises(PromptSetError, match="author"):
        _load(tmp_path, _record(author=["x"]))


def test_loader_rejects_null_license(tmp_path):
    with pytest.raises(PromptSetError, match="license"):
        _load(tmp_path, _record(license=None))


@pytest.mark.parametrize("created", [123, "21-10-2026", "2026-13-01"])
def test_loader_rejects_invalid_created(tmp_path, created):
    with pytest.raises(PromptSetError, match="created"):
        _load(tmp_path, _record(created=created))


def test_loader_accepts_iso_created(tmp_path):
    assert _load(tmp_path, _record(created="2026-10-21"))[0].id == "p0_v0_001"


def test_loader_rejects_empty_messages(tmp_path):
    with pytest.raises(PromptSetError, match="messages"):
        _load(tmp_path, _record(messages=[]))
