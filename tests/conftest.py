"""Fixture condivise: un run dummy completo, senza GPU e senza rete."""

from pathlib import Path

import pytest

from larp_ai.eval.runner import run
from tests.helpers import SMOKE, make_request


@pytest.fixture
def smoke_dir() -> Path:
    return SMOKE


@pytest.fixture
def dummy_run(tmp_path):
    return run(make_request(tmp_path))
