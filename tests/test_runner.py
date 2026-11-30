"""Il runner: una riga per slot, riproducibile byte per byte, ripartibile dopo un crash."""

import json
import re

import pytest

from larp_ai.decoding import Decoding
from larp_ai.eval.runner import _with_system_prompt, completed_keys, run
from larp_ai.runid import RunDirConflict, make_run_id
from tests.helpers import make_request as _request

GENERATIONS = "generations.jsonl"
FAILED = "failed.jsonl"
TIMING = "timing.jsonl"


def _rows(run_dir):
    text = (run_dir / GENERATIONS).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_running_creates_the_expected_artifacts(tmp_path):
    summary = run(_request(tmp_path))
    assert summary.status == "complete"
    assert (summary.run_dir / "config.json").exists()
    assert (summary.run_dir / GENERATIONS).exists()
    assert (summary.run_dir / FAILED).exists()
    assert (summary.run_dir / TIMING).exists()


def test_one_row_per_generation_slot(tmp_path):
    # 4 prompt a slot singolo + 1 prompt a due slot = 6 righe
    summary = run(_request(tmp_path))
    assert summary.n_generations == 6
    assert len(_rows(summary.run_dir)) == 6


def test_run_dir_is_named_after_the_run_id(tmp_path):
    summary = run(_request(tmp_path))
    expected = make_run_id(model_ref="dummy/tiny-v0", backend="dummy", decoding=Decoding(), seed=42)
    assert summary.run_id == expected
    assert summary.run_dir == tmp_path / "out" / expected


def test_rows_carry_the_run_id_from_the_config(tmp_path):
    summary = run(_request(tmp_path))
    config = json.loads((summary.run_dir / "config.json").read_text(encoding="utf-8"))
    assert {row["run_id"] for row in _rows(summary.run_dir)} == {config["run_id"]}


def test_rows_are_sorted_by_prompt_sample_and_turn(tmp_path):
    summary = run(_request(tmp_path, samples=2))
    keys = [
        (row["prompt_id"], row["sample_idx"], row["turn_idx"]) for row in _rows(summary.run_dir)
    ]
    assert keys == sorted(keys)


def test_multiturn_prompt_produces_two_rows_with_increasing_turn_idx(tmp_path):
    summary = run(_request(tmp_path))
    rows = [row for row in _rows(summary.run_dir) if row["prompt_id"] == "smoke_003"]
    assert [row["turn_idx"] for row in rows] == [0, 1]
    assert all(row["text"].strip() for row in rows)


def test_row_schema_is_complete(tmp_path):
    summary = run(_request(tmp_path))
    required = {
        "run_id",
        "prompt_id",
        "category",
        "intent",
        "difficulty",
        "held_out",
        "sample_idx",
        "turn_idx",
        "text",
        "finish_reason",
        "n_prompt_tokens",
        "n_new_tokens",
        "error",
    }
    for row in _rows(summary.run_dir):
        assert required <= set(row)
        assert row["category"]
        assert row["intent"]


def test_rows_contain_no_timestamps(tmp_path):
    """Nessun valore temporale, a nessun livello di annidamento.

    Un test che cerca solo float > 1e9 non protegge niente: il codice scriverebbe
    un timestamp come stringa ISO, che passerebbe. Qui si cerca qualunque forma
    riconoscibile (data o ora) e qualunque numero da epoch.
    """
    pattern = re.compile(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}")

    def walk(value, where):
        if isinstance(value, str):
            assert not pattern.search(value), f"{where}: valore temporale {value!r}"
        elif isinstance(value, bool):
            return
        elif isinstance(value, (int, float)):
            assert value < 1e9, f"{where}: numero da epoch {value!r}"
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{where}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{where}[{index}]")

    summary = run(_request(tmp_path))
    for row in _rows(summary.run_dir):
        walk(row, "riga")


def test_config_records_promptset_and_template(tmp_path):
    summary = run(_request(tmp_path))
    config = json.loads((summary.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["promptset"]["count"] == 5
    assert len(config["promptset"]["sha256"]) == 64
    assert len(config["template"]["sha256"]) == 64
    assert config["backend_metadata"]["mode"] == "seeded"
    assert config["decoding"]["temperature"] == 0.7


def test_held_out_prompts_are_excluded_unless_requested(tmp_path):
    without = run(_request(tmp_path, out_dir=tmp_path / "a"))
    with_held = run(_request(tmp_path, out_dir=tmp_path / "b", include_held_out=True))
    assert without.n_generations == 6
    assert with_held.n_generations == 7
    # il promptset NON entra nel run_id (formato fissato dalla spec)...
    assert with_held.run_id == without.run_id
    config_a = json.loads((without.run_dir / "config.json").read_text(encoding="utf-8"))
    config_b = json.loads((with_held.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config_a["promptset"]["sha256"] != config_b["promptset"]["sha256"]
    # ...quindi riusare la stessa out_dir con un promptset diverso è un conflitto
    with pytest.raises(RunDirConflict):
        run(_request(tmp_path, out_dir=tmp_path / "a", include_held_out=True))


def test_samples_produce_distinct_generations(tmp_path):
    summary = run(_request(tmp_path, samples=3))
    rows = _rows(summary.run_dir)
    assert summary.n_generations == 18
    first_prompt = [row["text"] for row in rows if row["prompt_id"] == "smoke_001"]
    assert len(first_prompt) == 3
    assert len(set(first_prompt)) > 1


def test_same_request_twice_gives_identical_bytes(tmp_path):
    a = run(_request(tmp_path, out_dir=tmp_path / "a"))
    b = run(_request(tmp_path, out_dir=tmp_path / "b"))
    assert (a.run_dir / GENERATIONS).read_bytes() == (b.run_dir / GENERATIONS).read_bytes()


def test_rerunning_the_same_request_resumes_without_duplicating(tmp_path):
    first = run(_request(tmp_path))
    second = run(_request(tmp_path))
    assert second.resumed == 6
    assert second.n_generations == 0  # nulla di nuovo scritto
    assert second.n_total == 6
    assert len(_rows(second.run_dir)) == 6
    assert (second.run_dir / GENERATIONS).read_bytes() == (first.run_dir / GENERATIONS).read_bytes()


def test_resuming_after_a_crash_reproduces_the_clean_file(tmp_path):
    clean = run(_request(tmp_path, out_dir=tmp_path / "clean"))
    expected = (clean.run_dir / GENERATIONS).read_bytes()

    resumed_dir = tmp_path / "crashed"
    partial = run(_request(tmp_path, out_dir=resumed_dir))
    lines = (partial.run_dir / GENERATIONS).read_text(encoding="utf-8").splitlines(keepends=True)
    (partial.run_dir / GENERATIONS).write_text("".join(lines[:3]), encoding="utf-8")

    second = run(_request(tmp_path, out_dir=resumed_dir))
    assert second.resumed == 3
    assert second.n_generations == 3
    assert (second.run_dir / GENERATIONS).read_bytes() == expected


def test_conflicting_rerun_is_refused(tmp_path):
    # revision non entra nel run_id: stessa directory, modello potenzialmente diverso
    run(_request(tmp_path))
    with pytest.raises(RunDirConflict):
        run(_request(tmp_path, revision="deadbeef"))


def test_force_allows_a_conflicting_rerun(tmp_path):
    first = run(_request(tmp_path))
    summary = run(_request(tmp_path, revision="deadbeef", force=True))
    # --force sovrascrive la directory: le righe di un'altra configurazione
    # non restano mescolate con quelle nuove
    assert summary.n_generations == 6
    assert summary.n_total == 6
    assert summary.run_dir == first.run_dir
    config = json.loads((summary.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["revision"] == "deadbeef"


def test_error_mode_marks_the_run_partial(tmp_path):
    summary = run(_request(tmp_path, backend_kwargs={"mode": "error"}))
    assert summary.status == "partial"
    assert summary.n_failed == 6
    rows = _rows(summary.run_dir)
    assert all(row["finish_reason"] == "error" for row in rows)
    assert all(row["error"] == "BackendError" for row in rows)
    failed = [
        json.loads(line) for line in (summary.run_dir / FAILED).read_text().splitlines() if line
    ]
    assert len(failed) == 6
    assert {
        "run_id",
        "prompt_id",
        "sample_idx",
        "turn_idx",
        "stage",
        "error_type",
        "message",
        "at",
    } <= set(failed[0])
    assert all(failure["message"] for failure in failed)


# --- system prompt -------------------------------------------------------


def test_system_prompt_is_prepended_and_the_slot_moves_with_it():
    from larp_ai.eval.prompts import PromptCase
    from larp_ai.messages import generation_slots, messages_from_raw

    case = PromptCase(
        id="x",
        messages=messages_from_raw(
            [
                {"role": "user", "content": "ciao"},
                {"role": "assistant", "content": ""},
            ]
        ),
        category="shitposting_comeback",
        intent="comeback",
        difficulty="easy",
        held_out=False,
    )
    assert generation_slots(case.messages) == [1]
    enriched = _with_system_prompt(case, "Stai larpando.")
    assert [message.role for message in enriched.messages] == ["system", "user", "assistant"]
    assert generation_slots(enriched.messages) == [2]
    assert enriched.messages[1].content == "ciao"


def test_an_existing_system_message_is_not_overwritten():
    from larp_ai.eval.prompts import PromptCase
    from larp_ai.messages import generation_slots, messages_from_raw

    case = PromptCase(
        id="x",
        messages=messages_from_raw(
            [
                {"role": "system", "content": "system del prompt"},
                {"role": "user", "content": "ciao"},
                {"role": "assistant", "content": ""},
            ]
        ),
        category="shitposting_comeback",
        intent="comeback",
        difficulty="easy",
        held_out=False,
    )
    enriched = _with_system_prompt(case, "Stai larpando.")
    assert [message.content for message in enriched.messages][0] == "system del prompt"
    assert generation_slots(enriched.messages) == [2]


def test_system_prompt_enters_the_template_identity(tmp_path):
    plain = run(_request(tmp_path, out_dir=tmp_path / "plain"))
    larp = run(_request(tmp_path, out_dir=tmp_path / "larp", system_prompt="Stai larpando."))
    config_plain = json.loads((plain.run_dir / "config.json").read_text(encoding="utf-8"))
    config_larp = json.loads((larp.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config_plain["template"]["system_prompt"] is None
    assert config_larp["template"]["system_prompt"] == "Stai larpando."
    assert config_plain["template"]["sha256"] != config_larp["template"]["sha256"]


def test_system_prompt_changes_what_the_backend_sees(tmp_path):
    plain = run(_request(tmp_path, out_dir=tmp_path / "plain"))
    larp = run(_request(tmp_path, out_dir=tmp_path / "larp", system_prompt="Stai larpando."))
    texts_plain = [row["text"] for row in _rows(plain.run_dir)]
    texts_larp = [row["text"] for row in _rows(larp.run_dir)]
    assert texts_plain != texts_larp


def test_changing_only_the_system_prompt_is_a_conflict(tmp_path):
    run(_request(tmp_path))
    with pytest.raises(RunDirConflict):
        run(_request(tmp_path, system_prompt="Stai larpando."))


# --- tempi ---------------------------------------------------------------


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_timing_file_has_one_row_per_generated_turn(tmp_path):
    summary = run(_request(tmp_path))
    rows = _jsonl(summary.run_dir / TIMING)
    assert len(rows) == 6
    required = {
        "run_id",
        "prompt_id",
        "sample_idx",
        "turn_idx",
        "seconds",
        "n_prompt_tokens",
        "n_new_tokens",
        "tokens_per_second",
        "finish_reason",
        "at",
    }
    for row in rows:
        assert required <= set(row)
        assert row["seconds"] >= 0
        assert row["finish_reason"] in {"stop", "length", "error"}


def test_generations_carry_no_timing_fields(tmp_path):
    summary = run(_request(tmp_path))
    for row in _rows(summary.run_dir):
        assert "seconds" not in row
        assert "tokens_per_second" not in row
        assert "at" not in row


def test_resumed_turns_write_no_timing_rows(tmp_path):
    first = run(_request(tmp_path))
    before = len(_jsonl(first.run_dir / TIMING))
    second = run(_request(tmp_path))
    assert second.resumed == 6
    assert len(_jsonl(second.run_dir / TIMING)) == before


def test_force_truncates_the_timing_file_with_the_run(tmp_path):
    run(_request(tmp_path, samples=2))
    summary = run(_request(tmp_path, samples=1, force=True))
    assert len(_jsonl(summary.run_dir / TIMING)) == 6


def test_completed_keys_returns_every_written_row(tmp_path):
    summary = run(_request(tmp_path))
    assert completed_keys(summary.run_dir / GENERATIONS) == {
        (row["prompt_id"], row["sample_idx"], row["turn_idx"]) for row in _rows(summary.run_dir)
    }


def test_completed_keys_on_missing_file(tmp_path):
    assert completed_keys(tmp_path / "assente.jsonl") == set()


def test_zero_samples_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="samples"):
        run(_request(tmp_path, samples=0))


def test_unknown_backend_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="sconosciuto"):
        run(_request(tmp_path, backend="non-esiste"))


def test_records_the_revision_when_given(tmp_path):
    summary = run(_request(tmp_path, revision="abc123"))
    config = json.loads((summary.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["revision"] == "abc123"


def _record(prompt_id: str, content: str) -> dict:
    return {
        "id": prompt_id,
        "messages": [{"role": "user", "content": content}],
        "category": "shitposting_comeback",
        "intent": "rispondere a tono",
        "difficulty": "easy",
    }


def _write_promptset(directory, records) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "public.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


UNSORTED = [
    _record("z_ultimo", "contenuto zeta"),
    _record("a_primo", "contenuto alfa"),
    _record("m_medio", "contenuto mu"),
]


def test_rows_are_sorted_by_key_not_by_file_order(tmp_path):
    """L'ordine del file non deve trapelare: il risultato è ordinato per chiave.

    Serve perché ``generations.jsonl`` è l'artefatto mostrato ai rater: due run
    che differiscono solo per l'ordine delle righe di ``public.jsonl`` non
    devono produrre file diversi.
    """
    prompts = tmp_path / "prompts"
    _write_promptset(prompts, UNSORTED)
    summary = run(_request(tmp_path, prompts_dir=prompts, out_dir=tmp_path / "out"))
    assert [row["prompt_id"] for row in _rows(summary.run_dir)] == [
        "a_primo",
        "m_medio",
        "z_ultimo",
    ]


def test_resuming_an_unsorted_promptset_reproduces_the_clean_file(tmp_path):
    """Caso in cui l'ordinamento finale è indispensabile.

    Si conserva la prima riga del file, che è ``a_primo``: nel ciclo del runner
    ``a_primo`` viene però visitato *dopo* ``z_ultimo``, quindi la ripresa
    riscrive ``z_ultimo`` in coda a una riga che nell'ordine finale la precede.
    Senza un riordino il file ripreso non coinciderebbe con quello pulito.
    """
    prompts = tmp_path / "prompts"
    _write_promptset(prompts, UNSORTED)

    clean = run(_request(tmp_path, prompts_dir=prompts, out_dir=tmp_path / "clean"))
    expected = (clean.run_dir / GENERATIONS).read_bytes()

    resumed_dir = tmp_path / "crashed"
    partial = run(_request(tmp_path, prompts_dir=prompts, out_dir=resumed_dir))
    generations = partial.run_dir / GENERATIONS
    first_line = generations.read_text(encoding="utf-8").splitlines(keepends=True)[:1]
    generations.write_text("".join(first_line), encoding="utf-8")
    assert json.loads(first_line[0])["prompt_id"] == "a_primo"

    second = run(_request(tmp_path, prompts_dir=prompts, out_dir=resumed_dir))
    assert second.resumed == 1
    assert second.n_generations == 2
    assert (second.run_dir / GENERATIONS).read_bytes() == expected


def test_different_backend_settings_in_the_same_dir_are_a_conflict(tmp_path):
    """``--set mode=...`` cambia le generazioni prodotte: non può essere ignorato.

    Senza questo controllo il secondo run troverebbe le righe del primo già
    presenti, non ne scriverebbe nessuna, e il ``config.json`` appena scritto
    attribuirebbe al backend sbagliato le righe che trova nella cartella.
    """
    first = run(_request(tmp_path))
    with pytest.raises(RunDirConflict, match="backend_metadata_sha256"):
        run(_request(tmp_path, backend_kwargs={"mode": "repeat4"}))
    assert len(_rows(first.run_dir)) == 6

    forced = run(_request(tmp_path, backend_kwargs={"mode": "repeat4"}, force=True))
    assert forced.n_generations == 6
    config = json.loads((forced.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["backend_metadata"]["mode"] == "repeat4"


def test_unreadable_config_is_a_conflict(tmp_path):
    """Un config illeggibile non si può confrontare: si blocca, non si mescola."""
    first = run(_request(tmp_path))
    (first.run_dir / "config.json").write_text("{troncato", encoding="utf-8")

    with pytest.raises(RunDirConflict):
        run(_request(tmp_path))

    recovered = run(_request(tmp_path, force=True))
    assert recovered.n_total == 6
    config = json.loads((recovered.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["run_id"] == recovered.run_id


def test_a_truncated_last_line_does_not_break_the_run(tmp_path):
    """Una coda di riga scritta a metà non deve far morire il run a fine lavoro."""
    clean = run(_request(tmp_path, out_dir=tmp_path / "clean"))
    expected = (clean.run_dir / GENERATIONS).read_bytes()

    partial = run(_request(tmp_path, out_dir=tmp_path / "crashed"))
    generations = partial.run_dir / GENERATIONS
    generations.write_text(
        generations.read_text(encoding="utf-8") + '{"prompt_id": "smoke_005", "sam',
        encoding="utf-8",
    )

    resumed = run(_request(tmp_path, out_dir=partial.run_dir.parent))
    assert resumed.n_total == 6
    assert (resumed.run_dir / GENERATIONS).read_bytes() == expected


def test_force_discards_a_stale_report(tmp_path):
    """Dopo uno svuotamento non deve sopravvivere un report di un'altra configurazione."""
    first = run(_request(tmp_path))
    report_path = first.run_dir / "report.json"
    report_path.write_text('{"stantio": true}', encoding="utf-8")

    run(_request(tmp_path, revision="deadbeef", force=True))
    assert not report_path.exists()
