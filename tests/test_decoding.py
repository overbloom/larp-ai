"""Configurazione di decoding: deve essere congelata, validata e hash-abile in modo stabile."""

import dataclasses

import pytest

from larp_ai.decoding import Decoding


def test_defaults_come_from_the_pilot_preset():
    d = Decoding()
    assert (d.temperature, d.top_p, d.top_k, d.max_new_tokens, d.seed) == (0.7, 0.8, 20, 256, 42)


def test_is_frozen_and_hashable():
    d = Decoding()
    assert hash(d) == hash(Decoding())


def test_digest_ignores_seed():
    assert Decoding(seed=1).digest() == Decoding(seed=999).digest()


def test_hash8_is_the_digest_prefix():
    d = Decoding()
    assert d.hash8() == d.digest()[:8]
    assert len(d.hash8()) == 8


def test_every_field_changes_the_digest():
    base = Decoding()
    variants = [
        {"temperature": 0.9},
        {"top_p": 0.95},
        {"top_k": 0},
        {"repetition_penalty": 1.1},
        {"max_new_tokens": 512},
        {"stop": ("###",)},
    ]
    digests = {base.digest()}
    for kw in variants:
        digests.add(dataclasses.replace(base, **kw).digest())
    assert len(digests) == len(variants) + 1


def test_digest_is_a_sha256_hex():
    assert len(Decoding().digest()) == 64
    int(Decoding().digest(), 16)


def test_to_dict_roundtrip():
    d = Decoding(temperature=0.9, stop=("x", "y"), seed=7)
    assert Decoding.from_dict(d.to_dict()) == d


def test_stop_serializes_as_list_and_returns_tuple():
    d = Decoding(stop=("a", "b"))
    assert d.to_dict()["stop"] == ["a", "b"]
    assert isinstance(Decoding.from_dict(d.to_dict()).stop, tuple)


def test_from_dict_rejects_unknown_key():
    with pytest.raises(ValueError, match="sconosciut"):
        Decoding.from_dict({"temperature": 0.5, "bogus": 1})


@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": 3.0},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"top_k": -1},
        {"repetition_penalty": 0.0},
        {"max_new_tokens": 0},
        {"seed": -1},
    ],
)
def test_rejects_out_of_range_values(bad):
    with pytest.raises(ValueError):
        Decoding(**bad)


def test_from_dict_rejects_out_of_range_values():
    with pytest.raises(ValueError):
        Decoding.from_dict({"temperature": 3.0})


def test_from_dict_rejects_non_mapping():
    with pytest.raises(ValueError):
        Decoding.from_dict(["temperature"])


def test_canonical_bytes_is_sorted_and_utf8():
    assert Decoding().canonical_bytes().startswith(b'{"max_new_tokens"')
