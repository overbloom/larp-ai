"""Backend hf: la parte verificabile senza GPU.

Il backend vero richiede CUDA e rete (``test_hf_backend.py``), ma le regole che
evitano misure silenziosamente sbagliate — guardia sui kwarg del template, data
congelata, import pigro — si testano qui, in CI.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from larp_ai.backends import available_backends, get_backend
from larp_ai.backends.base import Backend, BackendError
from larp_ai.backends.hf import (
    HfBackend,
    _assert_template_supports,
    _frozen_now,
    _materialize_template_kwargs,
)

TEMPLATE = (
    "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}"
    "{% if enable_thinking %}think{% else %}no think{% endif %}"
    "{{ strftime_now('%d %B %Y') }}"
)


def test_registry_exposes_hf():
    assert "hf" in available_backends()
    assert isinstance(get_backend("hf"), HfBackend)


def test_hf_satisfies_the_protocol():
    assert isinstance(HfBackend(), Backend)


def test_importing_the_backends_does_not_import_torch():
    """La CI non installa torch: un import a livello di modulo romperebbe il pacchetto."""
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, larp_ai.backends; print('torch' in sys.modules)"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


def test_render_before_load_is_an_error():
    with pytest.raises(BackendError, match="load"):
        HfBackend().render([])


def test_metadata_before_load_is_an_error():
    with pytest.raises(BackendError, match="load"):
        HfBackend().metadata()


def test_load_requires_a_pinned_revision():
    with pytest.raises(BackendError, match="revision"):
        HfBackend().load("org/modello")


def test_unknown_dtype_is_rejected():
    with pytest.raises(ValueError, match="dtype"):
        HfBackend(dtype="int4")


def test_invalid_model_class_is_rejected():
    with pytest.raises(ValueError, match="model_class"):
        HfBackend(model_class="non una classe")


def test_template_kwargs_survive_as_declared_iso_date():
    backend = HfBackend(template_kwargs={"strftime_now": "2026-10-19"})
    assert backend.template_kwargs() == {"strftime_now": "2026-10-19"}


def test_template_guard_accepts_declared_kwargs():
    _assert_template_supports(TEMPLATE, {"enable_thinking": False, "strftime_now": "2026-10-19"})


def test_template_guard_rejects_a_kwarg_the_template_ignores():
    with pytest.raises(BackendError, match="enable_thinking"):
        _assert_template_supports("{{ messages[0].content }}", {"enable_thinking": False})


def test_template_guard_does_not_match_a_prefix():
    with pytest.raises(BackendError, match="thinking"):
        _assert_template_supports("{{ enable_thinking_mode }}", {"thinking": False})


def test_template_guard_allows_empty_kwargs_everywhere():
    _assert_template_supports("{{ messages[0].content }}", {})


def test_frozen_now_is_locale_independent():
    assert _frozen_now("2026-10-19")("%d %B %Y") == "19 October 2026"


def test_frozen_now_rejects_an_unknown_format():
    with pytest.raises(BackendError, match="formato"):
        _frozen_now("2026-10-19")("%Y-%m-%d")


def test_frozen_now_rejects_an_invalid_date():
    with pytest.raises(BackendError, match="data"):
        _frozen_now("19/10/2026")


def test_materialize_converts_only_the_frozen_date():
    materialized = _materialize_template_kwargs(
        {"enable_thinking": False, "strftime_now": "2026-10-19"}
    )
    assert materialized["enable_thinking"] is False
    assert callable(materialized["strftime_now"])
    assert materialized["strftime_now"]("%d %B %Y") == "19 October 2026"


def test_materialize_leaves_missing_or_none_values_alone():
    assert _materialize_template_kwargs({"enable_thinking": None}) == {"enable_thinking": None}
