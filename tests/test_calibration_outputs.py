import json
from pathlib import Path

import pytest

from larp_ai.calibration_outputs import build
from larp_ai.eval.prompts import promptset_fingerprint

CATEGORIES = (
    "shitposting_comeback",
    "absurd_lore",
    "roleplay_multiturn",
    "pseudo_academic",
    "contradiction",
    "register_shift",
)


def _prompt(case_id: str, index: int) -> dict:
    messages = [{"role": "user", "content": f"Domanda numero {index}."}]
    if index % 10 == 0:
        # Due slot: il prompt finisce su una seconda domanda.
        messages += [
            {"role": "assistant", "content": ""},
            {"role": "user", "content": f"E poi? Numero {index}."},
        ]
    return {
        "id": case_id,
        "messages": messages,
        "category": CATEGORIES[index % len(CATEGORIES)],
        "intent": f"intento {index}",
        "difficulty": "medium",
        "held_out": False,
        "author": "test",
        "license": "CC0-1.0",
        "created": "2026-10-21",
    }


def _write_prompts(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    records = [_prompt(f"cal_v0_{index:02d}", index) for index in range(1, 21)]
    (directory / "public.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return directory


def _write_run(directory: Path, name: str, fingerprint: str, prefix: str) -> Path:
    directory.mkdir(parents=True)
    prompts = [
        json.loads(line)
        for line in (directory.parent / "prompts" / "public.jsonl").read_text().splitlines()
    ]
    rows = []
    for record in prompts:
        slots = sum(1 for message in record["messages"] if message["role"] == "assistant")
        if record["messages"][-1]["role"] == "user":
            slots += 1
        for turn in range(slots):
            rows.append(
                {
                    "run_id": name,
                    "prompt_id": record["id"],
                    "sample_idx": 0,
                    "turn_idx": turn,
                    "text": f"{prefix} {record['id']} turno {turn}",
                    "finish_reason": "stop",
                    "error": None,
                }
            )
    (directory / "generations.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (directory / "config.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "model_ref": f"org/{name}",
                "promptset": {"sha256": fingerprint},
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    prompts = _write_prompts(tmp_path / "prompts")
    fingerprint = promptset_fingerprint(prompts)["sha256"]
    first = _write_run(tmp_path / "run-one", "run-one", fingerprint, "primomodello")
    second = _write_run(tmp_path / "run-two", "run-two", fingerprint, "secondomodello")
    return {"prompts": prompts, "first": first, "second": second, "root": tmp_path}


def _build(workspace: dict[str, Path], **overrides):
    out = workspace["root"] / "out.jsonl"
    markdown = workspace["root"] / "sheet.md"
    key = workspace["root"] / "key.json"
    records = build(
        [workspace["first"], workspace["second"]],
        prompts_dir=workspace["prompts"],
        out=out,
        markdown=markdown,
        key_path=key,
        **overrides,
    )
    return records, out, markdown, key


def test_assigns_every_prompt_and_keeps_the_key_outside_the_outputs(workspace):
    records, out, _, key = _build(workspace, seed=7)
    assert len(records) == 20
    assert len(out.read_text(encoding="utf-8").splitlines()) == 20

    payload = json.loads(key.read_text(encoding="utf-8"))
    assert payload["assignment"].keys() == {record["prompt_id"] for record in records}
    for record in records:
        assert record["a"]["output_id"] == f"{record['prompt_id']}#A"
        assert record["b"]["output_id"] == f"{record['prompt_id']}#B"
        assert record["a"]["turns"] != record["b"]["turns"]
        assert {
            payload["assignment"][record["prompt_id"]]["a"],
            payload["assignment"][record["prompt_id"]]["b"],
        } == {"run-one", "run-two"}
        prefixes = {"run-one": "primomodello", "run-two": "secondomodello"}
        for side in ("a", "b"):
            run = payload["assignment"][record["prompt_id"]][side]
            assert record[side]["turns"][0].startswith(prefixes[run])


def test_multi_turn_transcript_contains_every_generated_turn(workspace):
    records, _, _, _ = _build(workspace, seed=7)
    multi = next(record for record in records if len(record["a"]["turns"]) == 2)
    for side in ("a", "b"):
        roles = [message["role"] for message in multi[side]["transcript"]]
        assert roles == ["user", "assistant", "user", "assistant"]
        assert multi[side]["transcript"][1]["content"] == multi[side]["turns"][0]
        assert multi[side]["transcript"][3]["content"] == multi[side]["turns"][1]


def test_same_seed_is_deterministic_and_different_seed_changes_something(workspace):
    _, first, _, _ = _build(workspace, seed=7)
    first_bytes = first.read_bytes()
    _, second, _, _ = _build(workspace, seed=7)
    assert second.read_bytes() == first_bytes
    _, third, _, _ = _build(workspace, seed=8)
    assert third.read_bytes() != first_bytes


def test_markdown_has_both_outputs_for_every_prompt(workspace):
    records, _, markdown, _ = _build(workspace, seed=7)
    text = markdown.read_text(encoding="utf-8")
    for record in records:
        assert record["a"]["output_id"] in text
        assert record["b"]["output_id"] in text


def test_rejects_a_run_from_a_different_prompt_set(workspace):
    (workspace["second"] / "config.json").write_text(
        json.dumps(
            {
                "run_id": "run-two",
                "model_ref": "org/run-two",
                "promptset": {"sha256": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt set diverso"):
        _build(workspace)


def test_rejects_a_failed_generation(workspace):
    path = workspace["first"] / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["finish_reason"] = "error"
    rows[0]["error"] = "BackendError"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="generazione fallita"):
        _build(workspace)


def test_rejects_missing_prompt_rows(workspace):
    path = workspace["first"] / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if "cal_v0_20" not in line]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="manca il prompt cal_v0_20"):
        _build(workspace)
