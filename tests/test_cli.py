"""Le CLI di ``evals/``: sono sottili per scelta.

Tutta la logica sta in ``larp_ai``; qui c'è solo la traduzione da riga di comando
a richiesta. Il test più importante è quello di determinismo: due processi con
``PYTHONHASHSEED`` diverso devono produrre lo stesso ``generations.jsonl``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from larp_ai.decoding import Decoding
from larp_ai.eval.runner import run
from tests.helpers import make_request

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_BENCHMARK = REPO_ROOT / "evals" / "run_benchmark.py"
REPORT_CLI = REPO_ROOT / "evals" / "report.py"
SMOKE = "evals/prompts/smoke"


def _cli(script: Path, args, hash_seed: str = "0"):
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )


def _run_args(out_dir, **overrides):
    args = [
        "--backend",
        "dummy",
        "--model-ref",
        "dummy/tiny-v0",
        "--prompts",
        SMOKE,
        "--out",
        str(out_dir),
    ]
    for key, value in overrides.items():
        args += [f"--{key.replace('_', '-')}", str(value)]
    return args


def test_run_benchmark_cli_prints_a_summary(tmp_path):
    proc = _cli(RUN_BENCHMARK, _run_args(tmp_path / "out"))
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["status"] == "complete"
    assert summary["n_total"] == 6
    assert (tmp_path / "out" / summary["run_id"] / "generations.jsonl").exists()


def test_run_benchmark_cli_is_deterministic_across_hash_seeds(tmp_path):
    first = _cli(RUN_BENCHMARK, _run_args(tmp_path / "a"), hash_seed="0")
    second = _cli(RUN_BENCHMARK, _run_args(tmp_path / "b"), hash_seed="12345")
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    run_a = json.loads(first.stdout)
    run_b = json.loads(second.stdout)
    assert run_a["run_id"] == run_b["run_id"]
    file_a = tmp_path / "a" / run_a["run_id"] / "generations.jsonl"
    file_b = tmp_path / "b" / run_b["run_id"] / "generations.jsonl"
    assert file_a.read_bytes() == file_b.read_bytes()


def test_run_benchmark_cli_accepts_a_decoding_preset_and_backend_kwargs(tmp_path):
    proc = _cli(
        RUN_BENCHMARK,
        [
            *_run_args(tmp_path / "out"),
            "--decoding",
            "evals/decoding/pilot-v0.json",
            "--set",
            "mode=repeat4",
            "--samples",
            "2",
        ],
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["n_total"] == 12
    config = json.loads(
        (tmp_path / "out" / summary["run_id"] / "config.json").read_text(encoding="utf-8")
    )
    assert config["decoding"]["temperature"] == 0.7
    assert config["backend_metadata"]["mode"] == "repeat4"
    assert config["samples"] == 2


def test_run_benchmark_cli_rejects_a_malformed_set_argument(tmp_path):
    proc = _cli(RUN_BENCHMARK, [*_run_args(tmp_path / "out"), "--set", "mode"])
    assert proc.returncode == 2
    assert "chiave=valore" in proc.stderr


def test_run_benchmark_cli_exits_two_on_a_partial_run(tmp_path):
    proc = _cli(RUN_BENCHMARK, [*_run_args(tmp_path / "out"), "--set", "mode=error"])
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["status"] == "partial"


def test_run_benchmark_cli_includes_held_out_on_request(tmp_path):
    proc = _cli(RUN_BENCHMARK, [*_run_args(tmp_path / "out"), "--include-held-out"])
    assert json.loads(proc.stdout)["n_total"] == 7


def test_report_cli_writes_report_json(tmp_path):
    summary = run(make_request(tmp_path))
    proc = _cli(REPORT_CLI, ["--run", str(summary.run_dir), "--write"])
    assert proc.returncode == 0, proc.stderr
    report = json.loads((summary.run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["run_id"] == summary.run_id
    assert json.loads(proc.stdout)["runs"][summary.run_id]["status"] == "complete"


def test_report_cli_prints_markdown_with_the_lexicon(tmp_path):
    summary = run(make_request(tmp_path))
    proc = _cli(REPORT_CLI, ["--run", str(summary.run_dir), "--markdown"])
    assert proc.returncode == 0, proc.stderr
    assert summary.run_id in proc.stdout
    assert "win-rate" in proc.stdout
    report = json.loads((summary.run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["slang_lexicon"]["count"] > 0


def test_report_cli_refuses_uncomparable_runs(tmp_path):
    a = run(make_request(tmp_path, model_ref="dummy/a"))
    b = run(make_request(tmp_path, model_ref="dummy/b", decoding=Decoding(top_p=0.95)))
    proc = _cli(REPORT_CLI, ["--run", str(a.run_dir), "--run", str(b.run_dir)])
    assert proc.returncode == 1
    assert "decoding" in proc.stderr


def test_run_benchmark_cli_rejects_zero_samples_without_a_traceback(tmp_path):
    proc = _cli(RUN_BENCHMARK, [*_run_args(tmp_path / "out"), "--samples", "0"])
    assert proc.returncode == 2
    assert "samples" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "out").exists()  # fallisce prima di toccare il disco


def test_run_benchmark_cli_rejects_an_unknown_backend_without_a_traceback(tmp_path):
    proc = _cli(RUN_BENCHMARK, [*_run_args(tmp_path / "out"), "--backend", "non-esiste"])
    assert proc.returncode == 2
    assert "sconosciuto" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "out").exists()


def test_report_cli_fails_cleanly_on_a_missing_run(tmp_path):
    proc = _cli(REPORT_CLI, ["--run", str(tmp_path / "assente")])
    assert proc.returncode == 1
    assert "errore" in proc.stderr.lower()
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize("script", [RUN_BENCHMARK, REPORT_CLI])
def test_clis_exist_and_explain_themselves(script):
    proc = _cli(script, ["--help"])
    assert proc.returncode == 0
    assert "usage" in proc.stdout.lower()


# --- registro dei modelli ------------------------------------------------


def test_cli_resolves_an_alias_and_pins_the_revision(tmp_path):
    args = _run_args(tmp_path / "out")
    args[3] = "smollm3-3b"
    proc = _cli(RUN_BENCHMARK, args)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    config = json.loads(
        (tmp_path / "out" / summary["run_id"] / "config.json").read_text(encoding="utf-8")
    )
    assert config["model_ref"] == "HuggingFaceTB/SmolLM3-3B"
    assert config["revision"] == "a07cc9a04f16550a088caea529712d1d335b0ac1"
    assert config["template"]["system_prompt"].startswith("Sei dentro una scena.")


def test_cli_uses_a_custom_registry(tmp_path):
    registry = tmp_path / "models.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "system_prompt": "System di prova.",
                "models": {
                    "alpha": {
                        "repo_id": "org/alpha",
                        "revision": "b" * 40,
                        "license": "Apache-2.0",
                        "params_b": 1.0,
                        "model_class": "AutoModelForCausalLM",
                        "template_kwargs": {},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    args = _run_args(tmp_path / "out")
    args[3] = "alpha"
    args += ["--models", str(registry)]
    proc = _cli(RUN_BENCHMARK, args)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    config = json.loads(
        (tmp_path / "out" / summary["run_id"] / "config.json").read_text(encoding="utf-8")
    )
    assert config["model_ref"] == "org/alpha"
    assert config["revision"] == "b" * 40
    assert config["template"]["system_prompt"] == "System di prova."


def test_cli_rejects_an_unknown_alias_without_a_traceback(tmp_path):
    args = _run_args(tmp_path / "out")
    args[3] = "non-esiste"
    proc = _cli(RUN_BENCHMARK, args)
    assert proc.returncode == 2
    assert "alias disponibili" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "out").exists()


def test_cli_requires_a_revision_for_the_hf_backend(tmp_path):
    proc = _cli(
        RUN_BENCHMARK,
        [
            "--backend",
            "hf",
            "--model-ref",
            "org/modello",
            "--prompts",
            SMOKE,
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert proc.returncode == 2
    assert "revision" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "out").exists()
