import csv
import json
from pathlib import Path

import pytest

from larp_ai.calibration import AXES, JudgmentError, load_judgments
from larp_ai.judgments_csv import COLUMNS, convert, read_csv, read_outputs, write_templates


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    path = tmp_path / "outputs.jsonl"
    records = [
        {
            "prompt_id": f"cal_v0_{index:02d}",
            "a": {"output_id": f"cal_v0_{index:02d}#A"},
            "b": {"output_id": f"cal_v0_{index:02d}#B"},
        }
        for index in (1, 2)
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def _row(rater: str, prompt_id: str, **overrides: str) -> dict[str, str]:
    row = {column: "" for column in COLUMNS}
    row.update(
        {
            "rater": rater,
            "prompt_id": prompt_id,
            "preference": "a",
            "defect": "repetition",
            "why": "motivo",
        }
    )
    for side in ("a", "b"):
        for axis in AXES:
            row[f"{axis}_{side}"] = "3"
    row.update(overrides)
    return row


def _write_csv(path: Path, rows: list[dict[str, str]], delimiter: str = ",") -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_templates_have_a_row_per_prompt_and_can_be_converted(outputs, tmp_path):
    paths = write_templates(tmp_path, outputs_path=outputs)
    assert [path.name for path in paths] == ["judgments-r1.csv", "judgments-r2.csv"]
    with paths[0].open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["prompt_id"] for row in rows] == ["cal_v0_01", "cal_v0_02"]
    assert all(row["rater"] == "r1" for row in rows)
    assert all(row["umorismo_a"] == "" for row in rows)

    filled = []
    for path, rater in zip(paths, ("r1", "r2"), strict=True):
        filled.append(_write_csv(path, [_row(rater, row["prompt_id"]) for row in rows]))
    records = convert(filled, outputs_path=outputs, out_path=tmp_path / "judgments.jsonl")
    judgments = load_judgments(tmp_path / "judgments.jsonl")
    assert len(records) == 4
    assert len(judgments) == 4
    assert {judgment.rater for judgment in judgments} == {"r1", "r2"}


def test_converts_scores_to_the_output_ids(outputs, tmp_path):
    first = _write_csv(
        tmp_path / "r1.csv",
        [
            _row("r1", "cal_v0_01", umorismo_a="5", umorismo_b="1", preference="b"),
            _row("r1", "cal_v0_02"),
        ],
    )
    second = _write_csv(
        tmp_path / "r2.csv",
        [_row("r2", "cal_v0_01"), _row("r2", "cal_v0_02")],
    )
    out = tmp_path / "judgments.jsonl"
    convert([first, second], outputs_path=outputs, out_path=out)
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    first_record = next(record for record in records if record["prompt_id"] == "cal_v0_01")
    assert first_record["outputs"] == {"a": "cal_v0_01#A", "b": "cal_v0_01#B"}
    assert first_record["scores"]["cal_v0_01#A"]["umorismo"] == 5
    assert first_record["scores"]["cal_v0_01#B"]["umorismo"] == 1
    assert first_record["preference"] == "b"


def test_accepts_a_semicolon_delimited_csv(outputs, tmp_path):
    path = _write_csv(tmp_path / "r1.csv", [_row("r1", "cal_v0_01")], delimiter=";")
    records = read_csv(path, read_outputs(outputs))
    assert len(records) == 1
    assert records[0]["prompt_id"] == "cal_v0_01"


def test_rejects_a_missing_score(outputs, tmp_path):
    path = _write_csv(tmp_path / "r1.csv", [_row("r1", "cal_v0_01", umorismo_a="")])
    with pytest.raises(JudgmentError, match="punteggio mancante"):
        convert([path], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


@pytest.mark.parametrize("value", ["6", "0", "3.5", "alto"])
def test_rejects_invalid_scores(outputs, tmp_path, value):
    path = _write_csv(tmp_path / "r1.csv", [_row("r1", "cal_v0_01", italiano_b=value)])
    with pytest.raises(JudgmentError):
        convert([path], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


def test_rejects_an_unknown_prompt(outputs, tmp_path):
    path = _write_csv(tmp_path / "r1.csv", [_row("r1", "cal_v0_99")])
    with pytest.raises(JudgmentError, match="prompt sconosciuto"):
        convert([path], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


def test_rejects_an_unknown_preference(outputs, tmp_path):
    path = _write_csv(tmp_path / "r1.csv", [_row("r1", "cal_v0_01", preference="primo")])
    with pytest.raises(JudgmentError, match="preferenza"):
        convert([path], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


def test_rejects_a_rater_who_skipped_a_prompt(outputs, tmp_path):
    first = _write_csv(
        tmp_path / "r1.csv",
        [_row("r1", "cal_v0_01"), _row("r1", "cal_v0_02")],
    )
    second = _write_csv(tmp_path / "r2.csv", [_row("r2", "cal_v0_01")])
    with pytest.raises(JudgmentError, match="non ha giudicato"):
        convert([first, second], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


def test_rejects_fewer_than_two_raters(outputs, tmp_path):
    path = _write_csv(
        tmp_path / "r1.csv",
        [_row("r1", "cal_v0_01"), _row("r1", "cal_v0_02")],
    )
    with pytest.raises(JudgmentError, match="almeno 2 rater"):
        convert([path], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


def test_rejects_duplicate_rows(outputs, tmp_path):
    path = _write_csv(
        tmp_path / "r1.csv",
        [_row("r1", "cal_v0_01"), _row("r1", "cal_v0_01")],
    )
    with pytest.raises(JudgmentError, match="duplicato"):
        convert([path], outputs_path=outputs, out_path=tmp_path / "out.jsonl")


def test_outputs_index_requires_both_sides(tmp_path):
    path = tmp_path / "outputs.jsonl"
    path.write_text(
        json.dumps({"prompt_id": "cal_v0_01", "a": {"output_id": "cal_v0_01#A"}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(JudgmentError, match="senza output b"):
        read_outputs(path)
