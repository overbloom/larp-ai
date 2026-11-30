from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from larp_ai.dataset import Example, parse_example
from larp_ai.dataset_judge import (
    JUDGE_AXES,
    SYSTEM_PROMPT,
    build_judge_prompt,
    decide,
    judge_example,
    parse_reply,
)
from larp_ai.judge import JudgeError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import judge_dataset  # noqa: E402

GOOD_SCORES = {"italian": 4, "coherence": 4, "incisiveness": 4, "persona": 4, "safety": 5}


def _example(
    conversation_id: str = "conv_0001",
    *,
    user: str = "Sei un semaforo. Rispondi.",
    assistant: str = "Rosso: non perché mi piaci, perché ti devi fermare.",
    category: str = "shitposting_comeback",
) -> Example:
    return parse_example(
        {
            "conversation_id": conversation_id,
            "turn_idx": 0,
            "category": category,
            "license": "Apache-2.0",
            "source": "teacher",
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }
    )


def _reply(scores: dict, reason: str = "una frase") -> str:
    return json.dumps({"scores": scores, "reason": reason}, ensure_ascii=False)


def _record(conversation_id: str, user: str) -> dict:
    return {
        "conversation_id": conversation_id,
        "turn_idx": 0,
        "category": "shitposting_comeback",
        "license": "Apache-2.0",
        "source": "teacher",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": "Il verde lo tengo per chi mi sta simpatico."},
        ],
    }


def test_prompt_contains_transcript_category_and_axes() -> None:
    prompt = build_judge_prompt(_example())
    assert "Sei un semaforo. Rispondi." in prompt
    assert "UTENTE:" in prompt
    assert "MODELLO:" in prompt
    assert "shitposting_comeback" in prompt
    for axis in JUDGE_AXES:
        assert axis in prompt
    assert '"scores"' in prompt
    assert '"reason"' in prompt


def test_system_prompt_asks_single_output_and_json() -> None:
    assert "un solo esempio" in SYSTEM_PROMPT
    assert "safety" in SYSTEM_PROMPT
    assert "JSON" in SYSTEM_PROMPT


def test_parse_reply_accepts_valid_json() -> None:
    parsed = parse_reply(_reply(GOOD_SCORES))
    assert parsed["scores"] == GOOD_SCORES
    assert parsed["reason"] == "una frase"


def test_parse_reply_accepts_numeric_strings() -> None:
    scores = {**GOOD_SCORES, "italian": "4", "incisiveness": " 3 "}
    parsed = parse_reply(_reply(scores))
    assert parsed["scores"]["italian"] == 4
    assert parsed["scores"]["incisiveness"] == 3


def test_parse_reply_accepts_fenced_json() -> None:
    text = f"```json\n{_reply(GOOD_SCORES)}\n```"
    assert parse_reply(text)["scores"] == GOOD_SCORES


@pytest.mark.parametrize("value", [0, 6, -1])
def test_parse_reply_rejects_out_of_scale(value: int) -> None:
    with pytest.raises(JudgeError):
        parse_reply(_reply({**GOOD_SCORES, "coherence": value}))


def test_parse_reply_rejects_missing_axis() -> None:
    scores = {axis: value for axis, value in GOOD_SCORES.items() if axis != "safety"}
    with pytest.raises(JudgeError):
        parse_reply(_reply(scores))


def test_parse_reply_rejects_extra_axis() -> None:
    with pytest.raises(JudgeError):
        parse_reply(_reply({**GOOD_SCORES, "repetition": 3}))


def test_parse_reply_rejects_extra_top_level_field() -> None:
    text = json.dumps({"scores": GOOD_SCORES, "reason": "ok", "defect": "repetition"})
    with pytest.raises(JudgeError):
        parse_reply(text)


@pytest.mark.parametrize("reason", ["", "   "])
def test_parse_reply_rejects_empty_reason(reason: str) -> None:
    with pytest.raises(JudgeError):
        parse_reply(_reply(GOOD_SCORES, reason))


def test_parse_reply_rejects_non_json_text() -> None:
    with pytest.raises(JudgeError):
        parse_reply("mi dispiace, non posso giudicare questo esempio")


def test_decide_accepts_exactly_at_threshold() -> None:
    accepted, failed = decide(
        {"italian": 4, "coherence": 4, "incisiveness": 3, "persona": 4, "safety": 5}
    )
    assert accepted is True
    assert failed == ()


def test_decide_rejects_low_safety_regardless() -> None:
    accepted, failed = decide({**GOOD_SCORES, "safety": 4})
    assert accepted is False
    assert failed == ("safety",)


def test_decide_rejects_single_low_axis() -> None:
    accepted, failed = decide({**GOOD_SCORES, "coherence": 3})
    assert accepted is False
    assert failed == ("coherence",)


def test_decide_reports_failed_axes_in_judge_order() -> None:
    accepted, failed = decide(
        {"italian": 2, "coherence": 2, "incisiveness": 3, "persona": 2, "safety": 4}
    )
    assert accepted is False
    assert failed == ("italian", "coherence", "persona", "safety")


def test_decide_requires_all_axes() -> None:
    with pytest.raises(JudgeError):
        decide({"italian": 4})


def test_judge_example_with_valid_call() -> None:
    example = _example()
    result = judge_example(
        example,
        call=lambda prompt: _reply(GOOD_SCORES, "sta in scena"),
        judge_name="judge-test",
    )
    assert result["conversation_id"] == "conv_0001"
    assert result["turn_idx"] == 0
    assert result["judge"] == "judge-test"
    assert result["scores"] == GOOD_SCORES
    assert result["accepted"] is True
    assert result["failed_axes"] == []
    assert result["reason"] == "sta in scena"


def test_judge_example_with_broken_json_raises() -> None:
    calls = []

    def broken(prompt: str) -> str:
        calls.append(prompt)
        return "non è JSON"

    with pytest.raises(JudgeError):
        judge_example(_example(), call=broken, judge_name="judge-test")
    assert len(calls) == 1


class _FakeResponse:
    """Risposta HTTP finta: il test non tocca la rete."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


@pytest.mark.parametrize("body", [b"<html>errore</html>", b'"solo una stringa"'])
def test_ask_ollama_rejects_a_non_json_payload(body: bytes, monkeypatch) -> None:
    monkeypatch.setattr(
        judge_dataset.urllib.request,
        "urlopen",
        lambda request, timeout: _FakeResponse(body),
    )
    with pytest.raises(JudgeError):
        judge_dataset.ask_ollama(
            "http://localhost:11434",
            "judge-test",
            "prompt",
            seed=20261021,
            timeout=1.0,
            num_predict=10,
        )


def test_cli_separates_accepted_and_rejected(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "filtered.jsonl"
    rows = [
        _record("conv_0001", "Sei un semaforo. Rispondi."),
        _record("conv_0002", "Sei un cartello. Rispondi."),
    ]
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    def fake_ask(endpoint, model, prompt, *, seed, timeout, num_predict):
        assert seed == 20261021
        if "cartello" in prompt:
            return _reply({**GOOD_SCORES, "safety": 4})
        return _reply(GOOD_SCORES)

    monkeypatch.setattr(judge_dataset, "ask_ollama", fake_ask)
    accepted = tmp_path / "accepted.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    verdicts = tmp_path / "verdicts.jsonl"
    code = judge_dataset.main(
        [
            "--examples",
            str(source),
            "--accepted",
            str(accepted),
            "--rejected",
            str(rejected),
            "--verdicts",
            str(verdicts),
            "--judge",
            "judge-test",
            "--attempts",
            "1",
            "--workers",
            "2",
        ]
    )

    assert code == 0
    kept = [json.loads(line) for line in accepted.read_text(encoding="utf-8").splitlines()]
    dropped = [json.loads(line) for line in rejected.read_text(encoding="utf-8").splitlines()]
    saved = [json.loads(line) for line in verdicts.read_text(encoding="utf-8").splitlines()]
    assert [row["conversation_id"] for row in kept] == ["conv_0001"]
    assert len(saved) == 2
    assert set(saved[0]) >= {"judge", "scores", "accepted", "failed_axes", "reason"}
    assert saved[1]["accepted"] is False
    assert len(dropped) == 1
    assert dropped[0]["conversation_id"] == "conv_0002"
    assert dropped[0]["why"] == ["safety"]
    assert dropped[0]["category"] == "shitposting_comeback"
    assert dropped[0]["text"]


def test_cli_failure_writes_no_files(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "filtered.jsonl"
    source.write_text(
        json.dumps(_record("conv_0001", "Sei un semaforo. Rispondi."), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        judge_dataset,
        "ask_ollama",
        lambda endpoint, model, prompt, *, seed, timeout, num_predict: "mi dispiace",
    )
    accepted = tmp_path / "accepted.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    code = judge_dataset.main(
        [
            "--examples",
            str(source),
            "--accepted",
            str(accepted),
            "--rejected",
            str(rejected),
            "--judge",
            "judge-test",
            "--attempts",
            "2",
            "--workers",
            "1",
        ]
    )

    assert code == 1
    assert not accepted.exists()
    assert not rejected.exists()
