"""Validazione degli schemi: un file di risultati senza i campi giusti non è un risultato.

Questi controlli sono ciò che distingue "il run è finito" da "il run è
utilizzabile": il report li esegue prima di produrre numeri.
"""

from larp_ai.eval import report as R


def test_dummy_config_passes_validation(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    assert R.validate_config(config) == []


def test_config_validation_flags_a_missing_field(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    del config["decoding_hash"]
    problems = R.validate_config(config)
    assert any("decoding_hash" in problem for problem in problems)


def test_config_validation_flags_a_wrong_schema_version(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    config["schema_version"] = 999
    assert any("schema_version" in problem for problem in R.validate_config(config))


def test_config_validation_flags_missing_promptset_fingerprint(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    config["promptset"] = None
    assert any("promptset" in problem for problem in R.validate_config(config))


def test_config_validation_flags_missing_backend_metadata(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    config["backend_metadata"] = {}
    assert any("backend_metadata" in problem for problem in R.validate_config(config))


def test_generations_pass_validation(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    assert R.validate_generations(rows, config) == []


def test_generations_validation_flags_a_missing_field(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    del rows[0]["text"]
    assert any("text" in problem for problem in R.validate_generations(rows, config))


def test_generations_validation_flags_a_run_id_mismatch(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    rows[0]["run_id"] = "un-altro-run"
    assert any("run_id" in problem for problem in R.validate_generations(rows, config))


def test_generations_validation_flags_an_unknown_finish_reason(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    rows[0]["finish_reason"] = "magari"
    assert any("finish_reason" in problem for problem in R.validate_generations(rows, config))


def test_generations_validation_flags_duplicate_keys(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    rows.append(dict(rows[0]))
    assert any("duplicat" in problem for problem in R.validate_generations(rows, config))


def test_generations_validation_flags_an_empty_line_carried_row(dummy_run):
    config = R.read_config(dummy_run.run_dir)
    rows = R.read_generations(dummy_run.run_dir)
    rows[0]["prompt_id"] = ""
    assert any("prompt_id" in problem for problem in R.validate_generations(rows, config))
