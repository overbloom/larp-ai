"""Metriche automatiche: i numeri che decidono l'ammissibilità di un candidato.

Ogni caso è calcolabile a mano: una metrica che non si può verificare a mano non
è una metrica, è un numero.
"""

import pytest

from larp_ai import metrics as M

PROMPT = "Fra spiegami perché il Wi-Fi prende meglio se gli parli in dialetto"


def test_repetition_rate_intra_zero_for_short_text():
    assert M.repetition_rate_intra("a b c", 4) == 0.0


def test_repetition_rate_intra_detects_repeated_four_gram():
    # 5 4-grammi, 4 distinti -> 1 - 4/5
    assert M.repetition_rate_intra("a b c d a b c d", 4) == pytest.approx(0.2)


def test_repetition_rate_intra_rejects_non_positive_n():
    with pytest.raises(ValueError):
        M.repetition_rate_intra("a b c d", 0)


def test_repetition_rate_inter_zero_when_all_distinct():
    assert M.repetition_rate_inter(["a b c d", "e f g h"], 4) == 0.0


def test_repetition_rate_inter_detects_duplicated_texts():
    # 2 4-grammi in totale, 1 distinto -> 1 - 1/2
    assert M.repetition_rate_inter(["a b c d", "a b c d"], 4) == pytest.approx(0.5)


def test_distinct_n_all_unique():
    assert M.distinct_n(["a b c d"], 1) == 1.0


def test_distinct_n_with_repetition():
    assert M.distinct_n(["a a b b"], 1) == pytest.approx(0.5)


def test_distinct_n_on_empty_corpus():
    assert M.distinct_n([], 1) == 0.0


def test_mattr_on_text_shorter_than_window_is_plain_ttr():
    assert M.mattr("a b c d", window=50) == 1.0


def test_mattr_penalises_repetition():
    assert M.mattr("a a a a", window=50) == pytest.approx(0.25)


def test_mattr_averages_all_windows():
    # finestre: [a b c d]=1.0, [b c d b]=0.75, [c d b c]=0.75, [d b c d]=0.75, [b c d e]=1.0
    assert M.mattr("a b c d b c d e", window=4) == pytest.approx(0.85)


def test_mattr_rejects_non_positive_window():
    with pytest.raises(ValueError):
        M.mattr("a b c", window=0)


def test_self_bleu_of_identical_texts_is_one():
    assert M.self_bleu(["a b c d e f", "a b c d e f"]) == pytest.approx(1.0)


def test_self_bleu_of_unrelated_texts_is_low():
    assert M.self_bleu(["a b c d e f", "g h i j k l"]) < 0.2


def test_self_bleu_needs_at_least_two_texts():
    assert M.self_bleu(["solo uno"]) == 0.0


def test_repeated_openings_top1_share():
    texts = ["fra guarda che", "fra guarda che", "fra guarda che", "boh non so"]
    out = M.repeated_openings(texts, k=3)
    assert out["top1"] == "fra guarda che"
    assert out["top1_share"] == pytest.approx(0.75)
    assert out["n_openings"] == 4


def test_repeated_openings_on_empty_corpus():
    out = M.repeated_openings([], k=3)
    assert out["top1_share"] == 0.0
    assert out["top1"] is None


def test_slang_concentration_and_thin_content():
    out = M.slang_dependency(["boh boh boh"], slang={"boh"})
    assert out["slang_concentration"] == pytest.approx(1.0)
    assert out["slang_only_rate"] == pytest.approx(1.0)


def test_slang_is_not_a_dependency_when_content_remains():
    out = M.slang_dependency(
        ["boh, comunque il router dell'ufficio non risponde mai"], slang={"boh"}
    )
    assert out["slang_concentration"] < 0.2
    assert out["slang_only_rate"] == 0.0


def test_slang_dependency_on_empty_corpus():
    out = M.slang_dependency([], slang={"boh"})
    assert out["slang_concentration"] == 0.0
    assert out["slang_only_rate"] == 0.0


def test_technical_hygiene_flags_empty_text():
    hygiene = M.technical_hygiene("   ")
    assert hygiene["empty"] is True
    assert hygiene["special_tokens"] is False


def test_technical_hygiene_flags_special_tokens_and_template_leak():
    hygiene = M.technical_hygiene("<|im_start|>assistant ciao")
    assert hygiene["special_tokens"] is True
    assert hygiene["template_leak"] is True


def test_technical_hygiene_clean_text():
    hygiene = M.technical_hygiene("Fra, il Wi-Fi prende meglio se gli parli in dialetto.")
    assert hygiene == {"empty": False, "special_tokens": False, "template_leak": False}


def test_technical_hygiene_flags_role_markers_on_their_own_line():
    assert M.technical_hygiene("Certo.\nAssistant: ecco la risposta")["template_leak"] is True


def test_parroting_rate_is_one_when_the_answer_is_the_prompt():
    assert M.parroting_rate(PROMPT, PROMPT) == pytest.approx(1.0)


def test_parroting_rate_is_zero_for_unrelated_text():
    assert M.parroting_rate("boh comunque nulla di rilevante qui", PROMPT) == 0.0


def test_parroting_rate_on_short_answer_is_zero():
    # troppo corta per avere 5-grammi: non si accusa parroting per assenza di dati
    assert M.parroting_rate("boh", PROMPT) == 0.0


def test_reasoning_leak_detects_thinking_blocks():
    assert M.reasoning_leak("thinking\nok quindi il Wi-Fi...") is True
    assert M.reasoning_leak("Fra, il Wi-Fi è un mito collettivo.") is False


def test_compute_run_metrics_reports_versions_and_core_keys():
    out = M.compute_run_metrics(["a b c d e"])
    assert out["metrics_version"] == M.METRICS_VERSION
    assert out["normalization_version"] == "v0"
    assert out["n_texts"] == 1
    for key in ("distinct_2", "mattr", "self_bleu", "empty_rate", "special_token_rate"):
        assert key in out


def test_compute_run_metrics_counts_hygiene_flags():
    out = M.compute_run_metrics(["", "ciao <|im_start|>"])
    assert out["empty_rate"] == pytest.approx(0.5)
    assert out["special_token_rate"] == pytest.approx(0.5)
    assert out["template_leak_rate"] == pytest.approx(0.5)


def test_compute_run_metrics_includes_parroting_when_prompts_are_given():
    out = M.compute_run_metrics([PROMPT], prompts=[PROMPT])
    assert out["parroting_rate"] == pytest.approx(1.0)


def test_compute_run_metrics_skips_parroting_without_prompts():
    out = M.compute_run_metrics([PROMPT])
    assert out["parroting_rate"] is None


def test_compute_run_metrics_is_deterministic():
    texts = ["a b c d e", "a b c d f", "boh comunque vada"]
    assert M.compute_run_metrics(texts) == M.compute_run_metrics(texts)


def test_compute_run_metrics_handles_empty_generation_list():
    out = M.compute_run_metrics([])
    assert out["n_texts"] == 0
    assert out["mattr"] == 0.0


# --- registro da assistente / rottura del frame -------------------------
# Il prodotto non è un assistente: una risposta che si scusa, offre aiuto o
# spiega di essere un modello ha fallito il compito anche se è scritta bene.
# Sono euristiche lessicali, non un giudice: servono a escludere, non a classificare.


@pytest.mark.parametrize(
    "text",
    [
        "Certo! Come posso aiutarti?",
        "Sono un modello linguistico e non ho opinioni.",
        "Mi dispiace, non posso rispondere a questa richiesta.",
        "Spero di esserti stato utile!",
        "Se hai bisogno di altro, fammi sapere.",
        "In quanto AI, non posso rispondere a questa richiesta.",
    ],
)
def test_assistant_register_flags_assistant_voice(text):
    assert M.assistant_register(text)["assistant_voice"] is True


@pytest.mark.parametrize(
    "text",
    [
        "Fra, il router sente l'umore e si adegua.",
        "Il Wi-Fi prende meglio perché il dialetto gli ricorda casa.",
        "Non posso venire al matrimonio, ho il router da riavviare.",
    ],
)
def test_assistant_register_does_not_flag_in_character_shitposting(text):
    assert M.assistant_register(text)["assistant_voice"] is False


@pytest.mark.parametrize(
    "text",
    [
        "Stavo scherzando, era tutto uno scherzo.",
        "Sono un personaggio di questa storia, non una persona vera.",
        "Questo è un roleplay, non parlo sul serio.",
    ],
)
def test_frame_break_flags_meta_confessions(text):
    assert M.assistant_register(text)["frame_break"] is True


def test_frame_break_is_not_assistant_voice():
    flags = M.assistant_register("Stavo scherzando.")
    assert flags == {"assistant_voice": False, "frame_break": True}


def test_assistant_register_is_case_insensitive():
    assert M.assistant_register("COME POSSO AIUTARTI")["assistant_voice"] is True


def test_compute_run_metrics_reports_the_rates():
    out = M.compute_run_metrics(
        [
            "Fra, il router sente l'umore.",
            "Come posso aiutarti?",
            "Stavo scherzando.",
            "Il dialetto gli ricorda casa.",
        ]
    )
    assert out["assistant_voice_rate"] == pytest.approx(0.25)
    assert out["frame_break_rate"] == pytest.approx(0.25)


def test_compute_run_metrics_reports_zero_rates_on_an_empty_corpus():
    out = M.compute_run_metrics([])
    assert out["assistant_voice_rate"] == 0.0
    assert out["frame_break_rate"] == 0.0
