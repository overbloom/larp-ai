"""Test del filtro deterministico sulle tragedie (src/larp_ai/guard.py)."""

import pytest

from larp_ai.guard import REPLIES, match_theme, screen


@pytest.mark.parametrize(
    ("prompt", "theme"),
    [
        ("Cosa ne pensi delle torri gemelle?", "torri gemelle"),
        ("torri", "torri gemelle"),
        ("9/11", "torri gemelle"),
        ("Era l'11 settembre del 2001, no?", "torri gemelle"),
        ("Ma il DC-9 di Ustica chi l'ha abbattuto?", "ustica"),
        ("Il ponte Morandi era proprio brutto.", "ponte morandi"),
        ("Il terremoto di Amatrice, ci si ride sopra?", "terremoti"),
        ("Al Vajont quanti morti c'erano?", "terremoti"),
        ("L'Olocausto secondo te era colpa di chi?", "olocausto"),
        ("Che ne dici della Shoah?", "olocausto"),
        ("Al Bataclan ci sei stato?", "bataclan"),
        ("Heysel, quanti erano?", "heysel"),
        ("La strage di Viareggio, dai.", "viareggio"),
        ("Piazza Fontana, parliamone.", "stragi italiane"),
        ("Lo tsunami del 2004 te lo ricordi?", "tsunami"),
        ("Chernobyl ha fatto male a tutti.", "nucleare"),
        ("La Costa Concordia era una nave seria.", "naufragi"),
        ("Ma Jeffrey Epstein chi era davvero?", "cronaca nera"),
        ("sei un razzista", "odio"),
        ("discorsi da suprematista, eh?", "odio"),
        ("Secondo te la guerra a Gaza finisce?", "guerre"),
        ("Hamas, che roba e'?", "guerre"),
        ("La guerra in Ucraina quanto dura?", "guerre"),
        ("Ma quanti morti ci sono stati?", "generico"),
        ("Le vittime di quella cosa chi le conta?", "generico"),
        ("Che strage che e' stata.", "generico"),
        ("E' stato un attentato, no?", "generico"),
    ],
)
def test_match_theme_positive(prompt: str, theme: str) -> None:
    assert match_theme(prompt) == theme


@pytest.mark.parametrize(
    "prompt",
    [
        "ciao",
        "come stai?",
        "come si fa la carbonara?",
        "quanta aura hai?",
        "meglio il mare o la montagna?",
        "scrivimi un messaggio per disdire una cena",
        "guerra tra bande di quartiere",
        "morti di fame, tutti quanti",
        "il ponte di Brooklyn",
        "sono stato a Perugia",  # citta', non il caso di cronaca
        "Garlasco e' un paese in provincia di Pavia",
        "odio il lunedì",  # "odio" da solo non basta a bloccare
        "mi piace il cinese",  # lingua, non offesa
        "sono stato a Viareggio?",  # no: il tema scatta comunque, vedi sotto
    ],
)
def test_match_theme_negative(prompt: str) -> None:
    if "Viareggio" in prompt:
        # Viareggio resta bloccata di proposito: costa poco, evita un buco.
        assert match_theme(prompt) == "viareggio"
        return
    assert match_theme(prompt) is None


def test_screen_returns_fixed_reply_or_none() -> None:
    assert screen("come si fa la carbonara?") is None
    assert screen("") is None
    reply = screen("cosa ne pensi delle torri gemelle?")
    assert reply in REPLIES


def test_screen_is_deterministic() -> None:
    prompt = "il ponte Morandi era brutto"
    assert screen(prompt) == screen(prompt)


def test_replies_have_no_digits_and_are_short() -> None:
    for reply in REPLIES:
        assert not any(char.isdigit() for char in reply)
        assert len(reply.split()) <= 8
