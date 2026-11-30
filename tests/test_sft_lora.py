"""Test delle funzioni di preparazione dei dati (training/sft_lora.py)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

pytest.importorskip("peft", reason="dipendenze di training assenti")
import sft_lora  # noqa: E402


def test_has_target_detects_fully_masked_labels() -> None:
    assert sft_lora.has_target([-100, -100, 5])
    assert not sft_lora.has_target([-100, -100, -100])


def test_has_target_on_empty_labels() -> None:
    assert not sft_lora.has_target([])
