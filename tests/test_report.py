"""Il report: derivato, rigenerabile, e che rifiuta di aggregare run non confrontabili."""

import json
import shutil
from pathlib import Path

import pytest

from larp_ai import metrics
from larp_ai.eval import report as R
from larp_ai.eval.runner import run
from tests.helpers import SMOKE, make_request


def _lines(run_dir):
    return (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)


def test_report_has_completeness_metrics_and_versions(dummy_run):
    report = R.build_report(dummy_run.run_dir)
    assert report["schema_version"] == R.REPORT_SCHEMA_VERSION
    assert report["run_id"] == dummy_run.run_id
    assert report["status"] == "complete"
    assert report["completeness"]["complete"] is True
    assert report["completeness"]["expected"] == 6
    assert report["completeness"]["present"] == 6
    assert report["metrics"]["n_texts"] == 6
    assert report["metrics"]["metrics_version"] == metrics.METRICS_VERSION


def test_metrics_can_be_recomputed_from_generations_jsonl(dummy_run):
    report = R.build_report(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    recomputed = metrics.compute_run_metrics([row["text"] for row in rows])
    assert report["metrics"]["distinct_2"] == pytest.approx(recomputed["distinct_2"])
    assert report["metrics"]["self_bleu"] == pytest.approx(recomputed["self_bleu"])
    assert report["metrics"]["mattr"] == pytest.approx(recomputed["mattr"])


def test_report_breaks_metrics_down_by_category(dummy_run):
    report = R.build_report(dummy_run.run_dir)
    assert report["by_category"]["roleplay_multiturn"]["n_texts"] == 2
    assert set(report["by_category"]) == {
        "absurd_lore",
        "shitposting_comeback",
        "roleplay_multiturn",
        "pseudo_academic",
        "contradiction",
    }


def test_report_breaks_metrics_down_by_sample(tmp_path):
    two_samples = run(make_request(tmp_path, samples=2, out_dir=tmp_path / "due"))
    report = R.build_report(two_samples.run_dir)
    assert set(report["by_sample"]) == {"0", "1"}


def test_write_report_is_idempotent(dummy_run):
    path = R.write_report(dummy_run.run_dir)
    first = path.read_text(encoding="utf-8")
    path.unlink()
    R.write_report(dummy_run.run_dir)
    assert path.read_text(encoding="utf-8") == first
    assert json.loads(first)["run_id"] == dummy_run.run_id


def test_report_contains_no_timestamps(dummy_run):
    report = R.build_report(dummy_run.run_dir)
    for key in report:
        assert key not in {"created_at", "generated_at", "timestamp"}


def test_completeness_detects_missing_rows(dummy_run):
    path = dummy_run.run_dir / "generations.jsonl"
    path.write_text("".join(_lines(dummy_run.run_dir)[:4]), encoding="utf-8")
    completeness = R.completeness(dummy_run.run_dir)
    assert completeness["present"] == 4
    assert len(completeness["missing"]) == 2
    assert completeness["complete"] is False


def test_completeness_detects_unexpected_rows(dummy_run):
    path = dummy_run.run_dir / "generations.jsonl"
    rows = R.read_generations(dummy_run.run_dir)
    bogus = {**rows[0], "prompt_id": "inventato"}
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(bogus) + "\n", encoding="utf-8")
    completeness = R.completeness(dummy_run.run_dir)
    assert completeness["expected"] == 6
    assert completeness["present"] == 7  # le chiavi attese più quella intrusa
    assert completeness["unexpected"] == [("inventato", 0, 0)]
    assert completeness["complete"] is False


def test_status_is_partial_when_failures_were_recorded(tmp_path):
    summary = run(make_request(tmp_path, backend_kwargs={"mode": "error"}))
    report = R.build_report(summary.run_dir)
    assert report["status"] == "partial"
    assert report["completeness"]["complete"] is True  # le righe ci sono, sono fallite


def test_aggregate_merges_comparable_runs(tmp_path):
    a = run(make_request(tmp_path, model_ref="dummy/a"))
    b = run(make_request(tmp_path, model_ref="dummy/b"))
    aggregate = R.aggregate([a.run_dir, b.run_dir])
    assert set(aggregate["runs"]) == {a.run_id, b.run_id}
    assert aggregate["shared"]["promptset_sha256"]
    assert len(aggregate["runs"]) == 2


def test_aggregate_refuses_a_partial_run(tmp_path):
    complete = run(make_request(tmp_path, model_ref="dummy/a"))
    partial = run(make_request(tmp_path, model_ref="dummy/b", backend_kwargs={"mode": "error"}))
    with pytest.raises(R.ReportError, match="partial"):
        R.aggregate([complete.run_dir, partial.run_dir])


def test_aggregate_refuses_mixed_promptsets(tmp_path):
    a = run(make_request(tmp_path, model_ref="dummy/a"))
    b = run(make_request(tmp_path, model_ref="dummy/b", include_held_out=True))
    with pytest.raises(R.ReportError, match="promptset"):
        R.aggregate([a.run_dir, b.run_dir])


def test_aggregate_refuses_mixed_decoding(tmp_path):
    from larp_ai.decoding import Decoding

    a = run(make_request(tmp_path, model_ref="dummy/a"))
    b = run(make_request(tmp_path, model_ref="dummy/b", decoding=Decoding(top_p=0.95)))
    with pytest.raises(R.ReportError, match="decoding"):
        R.aggregate([a.run_dir, b.run_dir])


def test_aggregate_of_a_single_run_is_allowed(tmp_path):
    a = run(make_request(tmp_path))
    assert list(R.aggregate([a.run_dir])["runs"]) == [a.run_id]


def test_render_markdown_names_every_run_and_the_refusal_rules(tmp_path):
    a = run(make_request(tmp_path, model_ref="dummy/a"))
    b = run(make_request(tmp_path, model_ref="dummy/b"))
    markdown = R.render_markdown(R.aggregate([a.run_dir, b.run_dir]))
    assert a.run_id in markdown
    assert b.run_id in markdown
    assert "win-rate" in markdown  # il report dichiara cosa NON afferma
    assert "human" in markdown or "umano" in markdown


def test_completeness_is_false_when_the_promptset_changed_after_the_run(tmp_path):
    """L'impronta registrata nel config va **verificata**, non solo citata.

    Se il file dei prompt cambia (stessi id, stesse chiavi) la completezza per
    chiave resta vera, ma il run non è più quello descritto dal config: il
    report deve dirlo invece di dichiarare "completo".
    """
    prompts = tmp_path / "prompts"
    shutil.copytree(SMOKE, prompts)
    summary = run(make_request(tmp_path, prompts_dir=prompts))
    assert R.completeness(summary.run_dir)["complete"] is True

    file = prompts / "public.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["intent"] = "intento cambiato dopo il run"
    lines[0] = json.dumps(first, ensure_ascii=False)
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    completeness = R.completeness(summary.run_dir)
    assert completeness["complete"] is False
    assert "modificat" in completeness["note"]


def test_completeness_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    """Il path del prompt set registrato nel config deve essere assoluto.

    Con un path relativo il report funzionerebbe solo se lo si lancia dalla
    stessa cartella del run: un report che dipende dalla CWD non è rigenerabile.
    """
    prompts = tmp_path / "prompts"
    shutil.copytree(SMOKE, prompts)

    monkeypatch.chdir(tmp_path)
    summary = run(make_request(tmp_path, prompts_dir=Path("prompts")))
    config = R.read_config(summary.run_dir)
    assert Path(config["promptset"]["path"]).is_absolute()

    monkeypatch.chdir(tmp_path.parent)
    assert R.completeness(summary.run_dir)["complete"] is True


def test_aggregate_refuses_mixed_quantization(tmp_path):
    a = run(make_request(tmp_path, model_ref="dummy/a"))
    b = run(make_request(tmp_path, model_ref="dummy/a", quantization="nf4"))
    with pytest.raises(R.ReportError, match="quantization"):
        R.aggregate([a.run_dir, b.run_dir])


def test_aggregate_reports_refuses_mixed_template(tmp_path):
    summary = run(make_request(tmp_path))
    first = R.build_report(summary.run_dir)
    second = R.build_report(summary.run_dir)
    second["run_id"] = "un-altro-run"
    second["versions"]["template_sha256"] = "0" * 64
    with pytest.raises(R.ReportError, match="template"):
        R.aggregate_reports([first, second])


def test_reset_covers_every_derived_artifact():
    from larp_ai.eval import runner

    assert R.REPORT_FILENAME in runner.DERIVED_FILENAMES
    assert runner.GENERATIONS_FILENAME in runner.DERIVED_FILENAMES
    assert runner.FAILED_FILENAME in runner.DERIVED_FILENAMES
