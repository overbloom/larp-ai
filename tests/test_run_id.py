"""Identità dei run: hash stabili fra processi, config completa, conflitti rilevati."""

import json
import os
import subprocess
import sys

import pytest

from larp_ai.decoding import Decoding
from larp_ai.runid import (
    RunDirConflict,
    assert_run_dir_compatible,
    build_config,
    canonical_json,
    make_run_id,
    slugify,
    write_config,
)

STABLE_ID_CODE = (
    "from larp_ai.decoding import Decoding;"
    "from larp_ai.runid import make_run_id;"
    "print(make_run_id(model_ref='a/b', backend='dummy', decoding=Decoding(), seed=1))"
)


def _config(**overrides):
    kwargs = {
        "run_id": "r1",
        "model_ref": "a/b",
        "backend": "dummy",
        "decoding": Decoding(),
        "seed": 1,
        "metadata": {"backend_version": "0.0.0"},
    }
    kwargs.update(overrides)
    return build_config(**kwargs)


def test_slugify_replaces_slash_and_lowercases():
    assert slugify("HuggingFaceTB/SmolLM3-3B") == "huggingfacetb__smollm3-3b"
    assert slugify("Qwen/Qwen3.5-0.8B") == "qwen__qwen3.5-0.8b"


def test_slugify_rejects_empty():
    with pytest.raises(ValueError):
        slugify("   ")


def test_run_id_shape_without_quantization():
    expected = f"dummy__tiny-v0__dummy__{Decoding().hash8()}__42"
    assert (
        make_run_id(model_ref="dummy/tiny-v0", backend="dummy", decoding=Decoding(), seed=42)
        == expected
    )


def test_run_id_includes_quantization_before_backend():
    expected = f"a__b__nf4__hf__{Decoding().hash8()}__1"
    assert (
        make_run_id(model_ref="a/b", backend="hf", decoding=Decoding(), seed=1, quant="nf4")
        == expected
    )


def test_run_id_changes_with_seed_and_decoding():
    a = make_run_id(model_ref="a/b", backend="d", decoding=Decoding(), seed=1)
    b = make_run_id(model_ref="a/b", backend="d", decoding=Decoding(), seed=2)
    c = make_run_id(model_ref="a/b", backend="d", decoding=Decoding(top_p=0.9), seed=1)
    assert len({a, b, c}) == 3


def test_make_run_id_rejects_empty_backend():
    with pytest.raises(ValueError):
        make_run_id(model_ref="a/b", backend="", decoding=Decoding(), seed=1)


def test_make_run_id_is_stable_across_processes_with_different_hash_seeds():
    results = set()
    for hash_seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run(
            [sys.executable, "-c", STABLE_ID_CODE],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        results.add(proc.stdout.strip())
    assert len(results) == 1, results


def test_canonical_json_sorts_keys_and_keeps_unicode_unscaped():
    assert canonical_json({"b": 1, "a": "è"}) == '{"a":"è","b":1}'


def test_build_config_has_every_field_the_spec_requires():
    cfg = _config()
    required = {
        "schema_version",
        "run_id",
        "created_at",
        "model_ref",
        "model_slug",
        "revision",
        "quantization",
        "backend",
        "backend_metadata",
        "decoding",
        "decoding_hash",
        "seed",
        "promptset",
        "template",
        "metrics_version",
        "normalization_version",
        "code",
        "env",
    }
    assert required <= set(cfg)


def test_build_config_records_resolved_decoding_and_hash():
    cfg = _config(decoding=Decoding(top_p=0.9))
    assert cfg["decoding"]["top_p"] == 0.9
    assert cfg["decoding_hash"] == Decoding(top_p=0.9).hash8()


def test_write_config_is_stable_json(tmp_path):
    cfg = _config()
    path = write_config(tmp_path, cfg)
    assert path == tmp_path / "config.json"
    assert json.loads(path.read_text(encoding="utf-8")) == cfg


def test_assert_run_dir_compatible_accepts_absent_dir(tmp_path):
    assert_run_dir_compatible(tmp_path / "nope", _config())  # non solleva


def test_assert_run_dir_compatible_accepts_identical_config(tmp_path):
    cfg = _config()
    d = tmp_path / "run"
    d.mkdir()
    write_config(d, cfg)
    assert_run_dir_compatible(d, cfg)  # non solleva


@pytest.mark.parametrize(
    "override",
    [
        {"model_ref": "a/c"},
        {"revision": "deadbeef"},
        {"quantization": "nf4"},
        {"backend": "hf"},
        {"decoding": Decoding(top_p=0.95)},
        {"seed": 2},
    ],
)
def test_assert_run_dir_compatible_detects_conflicts(tmp_path, override):
    d = tmp_path / "run"
    d.mkdir()
    write_config(d, _config())
    with pytest.raises(RunDirConflict, match="incompatibile"):
        assert_run_dir_compatible(d, _config(**override))


def test_assert_run_dir_compatible_detects_promptset_change(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    write_config(d, _config(promptset={"path": "p", "sha256": "aa", "count": 2}))
    with pytest.raises(RunDirConflict):
        assert_run_dir_compatible(d, _config(promptset={"path": "p", "sha256": "bb", "count": 2}))


def test_assert_run_dir_compatible_detects_template_change(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    write_config(d, _config(template={"sha256": "aa", "kwargs": {}}))
    with pytest.raises(RunDirConflict):
        assert_run_dir_compatible(d, _config(template={"sha256": "bb", "kwargs": {}}))


def test_assert_run_dir_compatible_force_overrides_conflict(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    write_config(d, _config())
    assert_run_dir_compatible(d, _config(model_ref="a/c"), force=True)  # non solleva


def test_conflict_message_names_the_differing_fields(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    write_config(d, _config())
    with pytest.raises(RunDirConflict) as exc:
        assert_run_dir_compatible(d, _config(model_ref="a/c", seed=9))
    assert "model_ref" in str(exc.value)
    assert "seed" in str(exc.value)
