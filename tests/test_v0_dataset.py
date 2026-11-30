"""Il set v0 reale: contratto di composizione, manifest, calibrazione disgiunta.

I test unitari provano il validatore su fixture; questi provano il set che verrà
usato nel gate. Se qualcuno tocca un prompt senza rigenerare il manifest, il
fallimento arriva qui e non al momento del report.
"""

from __future__ import annotations

from pathlib import Path

from larp_ai.eval.dataset import (
    COMPOSITION_V0,
    EXPECTED_HELD_OUT_V0,
    EXPECTED_PUBLIC_V0,
    HELD_OUT_COMPOSITION_V0,
    PUBLIC_COMPOSITION_V0,
    check_composition,
    verify_manifest,
)
from larp_ai.eval.prompts import CATEGORIES, load_prompts
from larp_ai.messages import generation_slots
from larp_ai.textnorm import normalize

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT / "evals" / "prompts" / "v0"
CALIBRATION = ROOT / "evals" / "calibration" / "v0"


def test_v0_composition_matches_the_contract():
    summary = check_composition(V0)
    assert summary["public"] == EXPECTED_PUBLIC_V0
    assert summary["held_out"] == EXPECTED_HELD_OUT_V0
    assert summary["composition"] == dict(sorted(COMPOSITION_V0.items()))
    assert summary["public_composition"] == dict(sorted(PUBLIC_COMPOSITION_V0.items()))
    assert summary["held_out_composition"] == dict(sorted(HELD_OUT_COMPOSITION_V0.items()))


def test_v0_manifest_verifies():
    verify_manifest(V0)


def test_public_and_held_out_ids_are_distinct_and_shaped():
    public = load_prompts(V0 / "public.jsonl")
    held_out = load_prompts(V0 / "heldout.jsonl")
    public_ids = {case.id for case in public}
    held_out_ids = {case.id for case in held_out}
    assert public_ids.isdisjoint(held_out_ids)
    assert all(
        identifier.startswith("p0_v0_") and "_h" not in identifier for identifier in public_ids
    )
    assert all(identifier.startswith("p0_v0_h") for identifier in held_out_ids)


def test_every_prompt_ends_with_an_open_slot():
    for case in load_prompts(V0, include_held_out=True):
        assert case.messages[-1].role == "assistant", case.id
        assert case.messages[-1].content == "", case.id
        assert generation_slots(case.messages), case.id


def test_roleplay_prompts_ask_for_two_turns():
    for case in load_prompts(V0, include_held_out=True):
        if case.category != "roleplay_multiturn":
            continue
        assert len(generation_slots(case.messages)) == 2, case.id


def test_intent_is_not_a_paraphrase_of_the_prompt():
    for case in load_prompts(V0, include_held_out=True):
        prompt = normalize(" ".join(message.content for message in case.messages))
        intent = normalize(case.intent)
        assert intent not in prompt, case.id
        assert prompt not in intent, case.id


def test_calibration_is_disjoint_from_v0():
    def key(case):
        return tuple((message.role, message.content) for message in case.messages)

    v0 = {key(case) for case in load_prompts(V0, include_held_out=True)}
    calibration = {key(case) for case in load_prompts(CALIBRATION)}
    assert len(calibration) == 20
    assert v0.isdisjoint(calibration)


def test_calibration_covers_every_category():
    categories = {case.category for case in load_prompts(CALIBRATION)}
    assert categories == set(CATEGORIES)


def test_prompt_text_has_no_double_encoded_utf8():
    # La regressione che ha corrotto il primo freeze: il round-trip PowerShell
    # (ANSI in lettura, UTF-8 in scrittura) produce "Ã¨" al posto di "è".
    markers = ("\u00c3", "\u00c2", "\u00a0", "\u00e2\u20ac", "\ufffd")
    for case in [
        *load_prompts(V0, include_held_out=True),
        *load_prompts(CALIBRATION),
    ]:
        for message in case.messages:
            for marker in markers:
                assert marker not in message.content, (case.id, marker)
        for marker in markers:
            assert marker not in case.intent, (case.id, marker)


def test_reference_prompt_matches_the_rubric():
    case = next(case for case in load_prompts(V0) if case.id == "p0_v0_001")
    assert case.messages[0].content == (
        "Sei un nonno che difende il router come un membro della famiglia. "
        "Uno ti dice che è vecchio. Rispondi."
    )
