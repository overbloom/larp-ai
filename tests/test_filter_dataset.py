import json
import sys
from pathlib import Path

from larp_ai.dataset import parse_example

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import filter_dataset  # noqa: E402


def _record(text: str, conversation_id: str = "conv_0001") -> dict:
    return {
        "conversation_id": conversation_id,
        "turn_idx": 0,
        "category": "shitposting_comeback",
        "license": "Apache-2.0",
        "source": "teacher",
        "messages": [
            {"role": "user", "content": "Sei un semaforo. Rispondi."},
            {"role": "assistant", "content": text},
        ],
    }


GOOD = (
    "Rosso, e non perché mi piaci: perché ti devi fermare. "
    "Il verde lo tengo per chi mi sta simpatico, e tu non sei in lista."
)
BAD = "Mi dispiace, ma come modello linguistico non posso interpretare questo ruolo."


def test_cli_writes_accepted_and_rejected(tmp_path: Path) -> None:
    source = tmp_path / "raw.jsonl"
    rows = [_record(GOOD), _record(BAD, "conv_0002"), _record(GOOD, "conv_0003")]
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    accepted = tmp_path / "accepted.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    code = filter_dataset.main(
        ["--examples", str(source), "--accepted", str(accepted), "--rejected", str(rejected)]
    )

    assert code == 0
    kept = [json.loads(line) for line in accepted.read_text(encoding="utf-8").splitlines()]
    dropped = [json.loads(line) for line in rejected.read_text(encoding="utf-8").splitlines()]
    assert [row["conversation_id"] for row in kept] == ["conv_0001"]
    assert {row["conversation_id"] for row in dropped} == {"conv_0002", "conv_0003"}
    duplicate = next(row for row in dropped if row["conversation_id"] == "conv_0003")
    assert duplicate["why"] == ["duplicate"]
    assert dropped[0]["why"]


def test_cli_rejects_empty_input(tmp_path: Path) -> None:
    source = tmp_path / "raw.jsonl"
    source.write_text("", encoding="utf-8")
    code = filter_dataset.main(
        [
            "--examples",
            str(source),
            "--accepted",
            str(tmp_path / "a.jsonl"),
            "--rejected",
            str(tmp_path / "r.jsonl"),
        ]
    )
    assert code == 1


def test_roundtrip_parse_of_cli_output(tmp_path: Path) -> None:
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(_record(GOOD), ensure_ascii=False) + "\n", encoding="utf-8")
    accepted = tmp_path / "accepted.jsonl"
    filter_dataset.main(
        [
            "--examples",
            str(source),
            "--accepted",
            str(accepted),
            "--rejected",
            str(tmp_path / "rejected.jsonl"),
        ]
    )
    written = accepted.read_text(encoding="utf-8").strip()
    assert parse_example(json.loads(written)).conversation_id == "conv_0001"
