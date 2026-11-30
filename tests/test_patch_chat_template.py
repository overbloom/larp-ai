import pytest

from training.patch_chat_template import ORIGINAL, PATCHED, PREVIOUS_PATCH, patch


def test_patch_from_original():
    text = "prima\n" + ORIGINAL + "dopo\n"
    result = patch(text)
    assert PATCHED in result
    assert "enable_thinking" not in result.split("dopo")[0].split("prima")[1]
    assert result.startswith("prima\n")
    assert result.endswith("dopo\n")


def test_patch_upgrades_previous_patch():
    text = PREVIOUS_PATCH + "coda\n"
    result = patch(text)
    assert PATCHED in result
    assert PREVIOUS_PATCH not in result
    assert result.endswith("coda\n")


def test_patch_is_idempotent():
    once = patch(ORIGINAL)
    assert patch(once) == once


def test_patch_rejects_unknown_template():
    with pytest.raises(ValueError):
        patch("template di un altro modello\n")


def test_patch_tolerates_different_indentation():
    # Il template di Qwen3-4B non è identico a quello di Qwen3-1.7B.
    text = (
        "{%- if add_generation_prompt %}\n"
        "  {{- '<|im_start|>assistant\\n' }}\n"
        "  {%- if enable_thinking is defined and enable_thinking is false %}\n"
        "      {{- ' thinking\\n\\n response\\n\\n' }}\n"
        "  {%- endif %}\n"
        "{%- endif %}\n"
    )
    result = patch(text)
    assert PATCHED in result
    assert "enable_thinking" not in result
    assert result.endswith("{%- endif %}\n")
