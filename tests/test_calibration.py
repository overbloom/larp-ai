"""Validazione dei giudizi di calibrazione e calcolo dell'accordo.

L'α è già testato in ``test_stats.py``: qui si testa che i giudizi arrivino
nella forma giusta e che l'esito (procedi / procedi dichiarando / riscrivi)
segua la soglia pre-registrata.
"""

from __future__ import annotations

import json

import pytest

from larp_ai.calibration import (
    AXES,
    JudgmentError,
    agreement_report,
    axes_alpha,
    load_judgments,
    parse_judgment,
    preference_alpha,
    verdict_for,
)


def _score(value: int) -> dict[str, int]:
    return {axis: value for axis in AXES}


def _record(
    *,
    rater: str = "r1",
    prompt_id: str = "cal_v0_01",
    preference: str = "a",
    score_a: int = 5,
    score_b: int = 3,
    defect: str = "generic_meme",
) -> dict:
    return {
        "rater": rater,
        "prompt_id": prompt_id,
        "preference": preference,
        "outputs": {"a": f"{prompt_id}#A", "b": f"{prompt_id}#B"},
        "scores": {
            f"{prompt_id}#A": _score(score_a),
            f"{prompt_id}#B": _score(score_b),
        },
        "defect": defect,
        "why": "prova",
    }


def _both_raters(**overrides) -> list[dict]:
    records = []
    for rater in ("r1", "r2"):
        record = _record(rater=rater)
        record.update(overrides)
        records.append(record)
    return records


def _record_with_outputs(rater: str, prompt_id: str, score_by_output: dict[str, int]) -> dict:
    record = _record(rater=rater, prompt_id=prompt_id)
    record["outputs"] = {"a": "sysA", "b": "sysB"}
    record["scores"] = {output_id: _score(value) for output_id, value in score_by_output.items()}
    return record


def test_perfect_agreement_is_alpha_one_and_proceeds():
    judgments = [parse_judgment(record) for record in _both_raters()]
    report = agreement_report(judgments)
    assert report["preference_alpha"] == pytest.approx(1.0)
    assert all(value == pytest.approx(1.0) for value in report["axes_alpha"].values())
    assert report["verdict"] == "proceed"


def test_opposite_preferences_produce_negative_alpha():
    # Su tre prompt il disaccordo sistematico dà α = 1 - 1/0,6 = -2/3.
    # Con un solo prompt Do = De e α = 0: serve più di un'unità.
    records = [
        _record(rater="r1", prompt_id=f"cal_v0_0{n}", preference="a") for n in range(1, 4)
    ] + [_record(rater="r2", prompt_id=f"cal_v0_0{n}", preference="b") for n in range(1, 4)]
    judgments = [parse_judgment(record) for record in records]
    assert preference_alpha(judgments) == pytest.approx(-2 / 3)


def test_axes_disagreement_alone_blocks_the_gate():
    records = [
        _record(rater="r1", score_a=5, score_b=1),
        _record(rater="r2", score_a=1, score_b=5),
    ]
    report = agreement_report([parse_judgment(record) for record in records])
    assert report["preference_alpha"] == pytest.approx(1.0)
    assert min(report["axes_alpha"].values()) < 0.667
    assert report["verdict"] == "rewrite"


def test_preference_alpha_is_invariant_to_slot_swaps():
    # Stesso output preferito, ma il secondo rater lo vede in slot "b".
    r1 = _record(rater="r1", preference="a")
    r2 = _record(rater="r2", preference="b")
    r2["outputs"] = {"a": "cal_v0_01#B", "b": "cal_v0_01#A"}
    judgments = [parse_judgment(r1), parse_judgment(r2)]
    assert preference_alpha(judgments) == pytest.approx(1.0)


def test_preference_alpha_detects_disagreement_hidden_by_slot_names():
    # Entrambi scelgono la lettera "a", ma in slot "a" vedono output diversi:
    # confrontare le lettere darebbe accordo pieno, confrontare gli output no.
    records = []
    for n in range(1, 4):
        prompt_id = f"cal_v0_0{n}"
        r1 = _record(rater="r1", prompt_id=prompt_id, preference="a")
        r2 = _record(rater="r2", prompt_id=prompt_id, preference="a")
        r2["outputs"] = {"a": f"{prompt_id}#B", "b": f"{prompt_id}#A"}
        records.extend([r1, r2])
    judgments = [parse_judgment(record) for record in records]
    assert preference_alpha(judgments) == pytest.approx(-2 / 3)


def test_no_prompt_rated_by_two_raters_is_incomplete():
    r1 = _record(rater="r1", prompt_id="cal_v0_01")
    r2 = _record(rater="r2", prompt_id="cal_v0_02")
    report = agreement_report([parse_judgment(r1), parse_judgment(r2)])
    assert report["preference_alpha"] is None
    assert all(value is None for value in report["axes_alpha"].values())
    assert {"preference", "coverage"} <= set(report["not_computable"])
    assert report["weakest_axis"] is None
    assert report["worst_alpha"] is None
    assert report["verdict"] == "incomplete"


def test_one_shared_prompt_is_not_enough_for_the_gate():
    # α su una sola unità condivisa vale 1 per costruzione: non è evidenza.
    records = [
        _record(rater="r1", prompt_id=f"cal_v0_{n:02d}") for n in range(1, 20)
    ] + _both_raters(prompt_id="cal_v0_20")
    judgments = [parse_judgment(record) for record in records]
    report = agreement_report(judgments, expected_prompts=20)
    assert report["preference_alpha"] == pytest.approx(1.0)
    assert "coverage" in report["not_computable"]
    assert report["verdict"] == "incomplete"


def test_shared_prompts_below_the_expected_count_are_incomplete():
    judgments = [parse_judgment(record) for record in _both_raters()]
    report = agreement_report(judgments, expected_prompts=20)
    assert report["preference_alpha"] == pytest.approx(1.0)
    assert report["coverage"]["prompts"] == 1
    assert "coverage" in report["not_computable"]
    assert report["verdict"] == "incomplete"


def test_coverage_is_not_required_unless_asked():
    judgments = [parse_judgment(record) for record in _both_raters()]
    report = agreement_report(judgments)
    assert report["coverage"]["expected_prompts"] is None
    assert report["verdict"] == "proceed"


def test_axes_do_not_merge_outputs_from_different_prompts():
    # Stessi id ("sysA"/"sysB") su prompt diversi: i giudizi non sono la stessa
    # unità e non devono produrre un α.
    r1 = _record_with_outputs("r1", "p1", {"sysA": 5, "sysB": 1})
    r2 = _record_with_outputs("r2", "p2", {"sysA": 1, "sysB": 5})
    result = axes_alpha([parse_judgment(r1), parse_judgment(r2)])
    assert all(value is None for value in result.values())


def test_rejects_different_output_pairs_for_the_same_prompt():
    r1 = _record(rater="r1")
    r2 = _record(rater="r2")
    r2["outputs"] = {"a": "run2#a", "b": "run2#b"}
    r2["scores"] = {"run2#a": _score(5), "run2#b": _score(3)}
    with pytest.raises(JudgmentError, match="output diversi"):
        agreement_report([parse_judgment(r1), parse_judgment(r2)])


def test_report_can_cite_the_rubric_hash():
    judgments = [parse_judgment(record) for record in _both_raters()]
    digest = "a" * 64
    assert agreement_report(judgments, rubric_sha256=digest)["rubric_sha256"] == digest
    assert "rubric_sha256" not in agreement_report(judgments)


def test_verdict_thresholds_are_pre_registered():
    assert verdict_for(0.80) == "proceed"
    assert verdict_for(0.79) == "proceed_declared"
    assert verdict_for(0.667) == "proceed_declared"
    assert verdict_for(0.666) == "rewrite"


@pytest.mark.parametrize(
    "override",
    [
        {"defect": "boh"},
        {"preference": "c"},
        {"rater": "  "},
        {"why": ""},
    ],
)
def test_rejects_invalid_fields(override):
    record = _record()
    record.update(override)
    with pytest.raises(JudgmentError):
        parse_judgment(record)


def test_rejects_unknown_axis():
    record = _record()
    scores = record["scores"]["cal_v0_01#A"]
    scores.pop(AXES[0])
    scores["boh"] = 3
    with pytest.raises(JudgmentError, match="assi"):
        parse_judgment(record)


def test_rejects_out_of_range_score():
    record = _record()
    record["scores"]["cal_v0_01#A"][AXES[0]] = 6
    with pytest.raises(JudgmentError, match="punteggio"):
        parse_judgment(record)


def test_rejects_missing_output_scores():
    record = _record()
    record["scores"].pop("cal_v0_01#B")
    with pytest.raises(JudgmentError, match="output"):
        parse_judgment(record)


def test_load_rejects_duplicate_rater_and_prompt(tmp_path):
    path = tmp_path / "judgments.jsonl"
    path.write_text(
        "\n".join(json.dumps(_record()) for _ in range(2)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(JudgmentError, match="duplicato"):
        load_judgments(path)


def test_load_accepts_a_valid_file(tmp_path):
    path = tmp_path / "judgments.jsonl"
    path.write_text(
        "\n".join(json.dumps(record) for record in _both_raters()) + "\n", encoding="utf-8"
    )
    judgments = load_judgments(path)
    assert len(judgments) == 2
    assert axes_alpha(judgments)["umorismo"] == pytest.approx(1.0)


def test_a_prompt_rated_by_one_rater_is_skipped_not_guessed():
    records = [
        _record(rater="r1", prompt_id="cal_v0_01"),
        _record(rater="r2", prompt_id="cal_v0_01"),
        _record(rater="r1", prompt_id="cal_v0_02"),
    ]
    report = agreement_report([parse_judgment(record) for record in records])
    assert report["n_prompts"] == 2
    assert report["preference_alpha"] == pytest.approx(1.0)
