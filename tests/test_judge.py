import json

import pytest

from larp_ai.calibration import AXES
from larp_ai.judge import (
    JudgeError,
    build_judge_prompt,
    build_judgment,
    extract_json,
    render_transcript,
)


def _record() -> dict:
    return {
        "prompt_id": "cal_v0_01",
        "category": "shitposting_comeback",
        "intent": "reggere la persona senza spiegare",
        "messages": [{"role": "user", "content": "Sei un semaforo. Rispondi."}],
        "a": {
            "output_id": "cal_v0_01#A",
            "transcript": [
                {"role": "user", "content": "Sei un semaforo. Rispondi."},
                {"role": "assistant", "content": "Rosso."},
            ],
        },
        "b": {
            "output_id": "cal_v0_01#B",
            "transcript": [
                {"role": "user", "content": "Sei un semaforo. Rispondi."},
                {"role": "assistant", "content": "Verde, purtroppo."},
            ],
        },
    }


def _scores(value: int = 3) -> dict:
    return {axis: value for axis in AXES}


def _reply(**overrides: object) -> str:
    payload = {
        "scores": {
            "cal_v0_01#A": _scores(4),
            "cal_v0_01#B": _scores(2),
        },
        "preference": "a",
        "defect": "repetition",
        "why": "B ripete la stessa battuta.",
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_render_transcript_uses_neutral_labels() -> None:
    text = render_transcript(_record()["a"]["transcript"])
    assert text.startswith("UTENTE: Sei un semaforo.")
    assert "MODELLO: Rosso." in text
    assert "#A" not in text


def test_build_judge_prompt_contains_ids_and_rubric() -> None:
    prompt = build_judge_prompt("RUBRICA-QUI", _record())
    assert "RUBRICA-QUI" in prompt
    assert "cal_v0_01#A" in prompt
    assert "cal_v0_01#B" in prompt
    assert "Verde, purtroppo." in prompt
    for axis in AXES:
        assert axis in prompt


def test_extract_json_accepts_fenced_block() -> None:
    payload = extract_json('```json\n{"preference": "a"}\n```')
    assert payload == {"preference": "a"}


def test_extract_json_rejects_text_without_object() -> None:
    with pytest.raises(JudgeError):
        extract_json("non ho capito la richiesta")


def test_build_judgment_validates_and_maps_aliases() -> None:
    reply = _reply(
        scores={"a": _scores(5), "b": _scores(1)},
    )
    judgment = build_judgment(
        reply,
        rater="judge-1",
        prompt_id="cal_v0_01",
        output_a="cal_v0_01#A",
        output_b="cal_v0_01#B",
    )
    assert judgment["rater"] == "judge-1"
    assert judgment["scores"]["cal_v0_01#A"]["umorismo"] == 5
    assert judgment["preference"] == "a"


def test_build_judgment_accepts_numeric_strings_and_uppercase() -> None:
    reply = _reply(
        scores={
            "cal_v0_01#A": {axis: "4" for axis in AXES},
            "cal_v0_01#B": {axis: "2" for axis in AXES},
        },
        preference="TIE",
    )
    judgment = build_judgment(
        reply,
        rater="judge-1",
        prompt_id="cal_v0_01",
        output_a="cal_v0_01#A",
        output_b="cal_v0_01#B",
    )
    assert judgment["preference"] == "tie"
    assert judgment["scores"]["cal_v0_01#B"]["italiano"] == 2


def test_build_judgment_rejects_unknown_defect() -> None:
    with pytest.raises(JudgeError):
        build_judgment(
            _reply(defect="brutto"),
            rater="judge-1",
            prompt_id="cal_v0_01",
            output_a="cal_v0_01#A",
            output_b="cal_v0_01#B",
        )


def test_build_judgment_rejects_out_of_range_score() -> None:
    scores = {"cal_v0_01#A": _scores(9), "cal_v0_01#B": _scores(2)}
    with pytest.raises(JudgeError):
        build_judgment(
            _reply(scores=scores),
            rater="judge-1",
            prompt_id="cal_v0_01",
            output_a="cal_v0_01#A",
            output_b="cal_v0_01#B",
        )


def test_build_judgment_rejects_missing_axis() -> None:
    scores = {"cal_v0_01#A": {"umorismo": 3}, "cal_v0_01#B": _scores(2)}
    with pytest.raises(JudgeError):
        build_judgment(
            _reply(scores=scores),
            rater="judge-1",
            prompt_id="cal_v0_01",
            output_a="cal_v0_01#A",
            output_b="cal_v0_01#B",
        )
