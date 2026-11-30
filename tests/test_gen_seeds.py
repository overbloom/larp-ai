"""Test della generazione dei seed (training/gen_seeds.py)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import gen_seeds  # noqa: E402


def test_parse_prompts_keeps_valid_entries() -> None:
    payload = {"prompts": ["Sei un tostapane che odia il pane integrale, rispondi.", "corto", 7]}
    assert gen_seeds.parse_prompts(payload, 1) == [
        "Sei un tostapane che odia il pane integrale, rispondi."
    ]


def test_parse_prompts_rejects_missing_or_short_payloads() -> None:
    with pytest.raises(ValueError):
        gen_seeds.parse_prompts({}, 1)
    with pytest.raises(ValueError):
        gen_seeds.parse_prompts({"prompts": ["ok"]}, 1)
    with pytest.raises(ValueError):
        gen_seeds.parse_prompts({"prompts": ["Sei un tostapane che odia il pane, rispondi."]}, 2)


def test_pushbacks_cover_every_category() -> None:
    from larp_ai.dataset import CATEGORIES

    assert set(gen_seeds.PUSHBACKS) == set(CATEGORIES)
    for pool in gen_seeds.PUSHBACKS.values():
        assert len(pool) >= 3
        assert len(set(pool)) == len(pool)
