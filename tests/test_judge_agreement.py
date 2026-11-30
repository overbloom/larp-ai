from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from larp_ai.dataset_judge import JUDGE_AXES, THRESHOLDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import judge_agreement  # noqa: E402


def _row(judge: str, cid: str, value: int, accepted: bool | None = None) -> dict:
    scores = {axis: value for axis in JUDGE_AXES}
    return {
        "conversation_id": cid,
        "turn_idx": 0,
        "category": "shitposting_comeback",
        "source": "teacher",
        "judge": judge,
        "scores": scores,
        "accepted": any(scores[axis] < THRESHOLDS[axis] for axis in JUDGE_AXES)
        if accepted is None
        else accepted,
        "failed_axes": [],
        "reason": "test",
    }


def _pairs(count: int, left_value: int, right_value: int) -> tuple[dict, dict]:
    left = {
        (f"jcal_{index:03d}", 0): _row("judge-a", f"jcal_{index:03d}", left_value)
        for index in range(1, count + 1)
    }
    right = {
        (f"jcal_{index:03d}", 0): _row("judge-b", f"jcal_{index:03d}", right_value)
        for index in range(1, count + 1)
    }
    return left, right


def test_perfect_agreement_proceeds() -> None:
    left, right = _pairs(20, 4, 4)
    report = judge_agreement.agreement(left, right)
    assert report["examples"] == 20
    assert report["verdict"] == "proceed"
    assert report["worst_alpha"] == pytest.approx(1.0)
    assert report["decision_alpha"] == pytest.approx(1.0)


def test_systematic_offset_rewrites() -> None:
    left, right = _pairs(20, 5, 2)
    report = judge_agreement.agreement(left, right)
    assert report["verdict"] == "rewrite"
    assert report["worst_alpha"] < judge_agreement.ALPHA_THRESHOLD


def test_missing_example_marks_incomplete() -> None:
    left, right = _pairs(20, 4, 4)
    right.pop(("jcal_007", 0))
    report = judge_agreement.agreement(left, right)
    assert report["verdict"] == "incomplete"
    assert report["examples"] == 19
    assert report["missing"]["judge-b"] == [("jcal_007", 0)]


def test_two_distinct_judges_are_required() -> None:
    left, right = _pairs(5, 4, 4)
    for row in right.values():
        row["judge"] = "judge-a"
    with pytest.raises(ValueError):
        judge_agreement.agreement(left, right)


def test_empty_side_is_rejected() -> None:
    left, _ = _pairs(5, 4, 4)
    with pytest.raises(ValueError):
        judge_agreement.agreement(left, {})


def test_load_verdicts_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "verdicts.jsonl"
    row = _row("judge-a", "jcal_001", 4)
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        judge_agreement.load_verdicts(path)


def test_cli_writes_report(tmp_path: Path) -> None:
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    out = tmp_path / "agreement.json"
    left_rows, right_rows = _pairs(10, 4, 4)
    left.write_text(
        "\n".join(json.dumps(row) for row in left_rows.values()) + "\n", encoding="utf-8"
    )
    right.write_text(
        "\n".join(json.dumps(row) for row in right_rows.values()) + "\n", encoding="utf-8"
    )
    code = judge_agreement.main(["--left", str(left), "--right", str(right), "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["verdict"] == "proceed"
    assert set(report["axes_alpha"]) == set(JUDGE_AXES)
