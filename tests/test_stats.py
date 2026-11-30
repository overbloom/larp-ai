"""Statistica del protocollo: win-rate, bootstrap a cluster, accordo, ranking.

I numeri di riferimento sono calcolati a mano dalla definizione (intervallo di
Wilson, α di Krippendorff) o da proprietà invarianti (bootstrap deterministico,
prior che tiene finito un modello che vince sempre).
"""

from __future__ import annotations

import math

import pytest

from larp_ai.stats import (
    Comparison,
    bootstrap_bradley_terry,
    clustered_bootstrap_win_rate,
    fit_bradley_terry_davidson,
    krippendorff_alpha,
    wilson_interval,
)


def test_wilson_is_symmetric_around_half():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_never_goes_below_zero():
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)


def test_wilson_never_goes_above_one():
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-4)
    assert high == pytest.approx(1.0, abs=1e-12)


def test_wilson_rejects_empty_sample():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_wilson_rejects_impossible_counts():
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_clustered_bootstrap_estimate_is_the_overall_mean():
    result = clustered_bootstrap_win_rate({"p1": [1.0, 0.0], "p2": [1.0, 1.0]})
    assert result["estimate"] == pytest.approx(0.75)
    assert result["n_clusters"] == 2
    assert result["n_judgments"] == 4


def test_clustered_bootstrap_is_deterministic_for_a_seed():
    outcomes = {"p1": [1.0, 0.0, 1.0], "p2": [0.5, 1.0], "p3": [0.0, 1.0]}
    first = clustered_bootstrap_win_rate(outcomes, seed=7)
    second = clustered_bootstrap_win_rate(outcomes, seed=7)
    assert first == second


def test_clustered_bootstrap_collapses_when_every_judgment_agrees():
    outcomes = {f"p{n}": [1.0, 1.0] for n in range(5)}
    result = clustered_bootstrap_win_rate(outcomes)
    assert result["low"] == pytest.approx(1.0)
    assert result["high"] == pytest.approx(1.0)


def test_clustered_bootstrap_uses_prompts_not_judgments_as_units():
    """Un prompt con 9 giudizi non deve pesare quanto 9 prompt.

    Con due soli cluster (uno quasi tutto vittorie, uno sconfitta) il bootstrap
    a cluster ha una variabilità enorme; un bootstrap iid sui giudizi darebbe un
    intervallo strettissimo attorno a 0,9.
    """
    outcomes = {"grande": [1.0] * 9, "piccolo": [0.0]}
    result = clustered_bootstrap_win_rate(outcomes, n_boot=2000, seed=42)
    assert result["estimate"] == pytest.approx(0.9)
    assert result["high"] - result["low"] > 0.8


def test_clustered_bootstrap_rejects_empty_input():
    with pytest.raises(ValueError):
        clustered_bootstrap_win_rate({})


def test_alpha_is_one_for_perfect_agreement():
    assert krippendorff_alpha([(1, 1), (2, 2), (3, 3)]) == pytest.approx(1.0)


def test_alpha_matches_the_hand_computed_nominal_case():
    # Unità (1,1), (1,2), (2,2): una sola coppia discordante su tre.
    # o = [[2,1],[1,2]], marginali 3 e 3, n = 6.
    # Do = 2/6 = 1/3; De = (3*3*2)/(6*5) = 0,6; α = 1 - (1/3)/0,6 = 4/9.
    assert krippendorff_alpha([(1, 1), (1, 2), (2, 2)], level="nominal") == pytest.approx(4 / 9)


def test_alpha_skips_units_with_a_single_rating():
    assert krippendorff_alpha([(1, None), (1, 1), (2, 2)]) == pytest.approx(1.0)


def test_alpha_returns_one_when_every_rating_is_identical():
    # Con un solo valore osservato De = 0: l'accordo è perfetto per definizione.
    assert krippendorff_alpha([(1, 1), (1, 1)]) == pytest.approx(1.0)


def test_alpha_accepts_nominal_labels():
    assert krippendorff_alpha([("a", "a"), ("b", "b")]) == pytest.approx(1.0)


def test_alpha_rejects_unknown_level():
    with pytest.raises(ValueError):
        krippendorff_alpha([(1, 1)], level="interval")


def test_alpha_rejects_data_without_any_pair():
    with pytest.raises(ValueError):
        krippendorff_alpha([(1, None), (None, 1)])


def test_alpha_ordinal_matches_the_hand_computed_case():
    # Unità (1,2), (2,3), (1,1), (3,3): marginali 3, 2, 3; n = 8.
    # Do ordinale = 25/8; De ordinale = 600/56; α = 1 - (25/8)/(600/56) = 17/24.
    value = krippendorff_alpha([(1, 2), (2, 3), (1, 1), (3, 3)], level="ordinal")
    assert value == pytest.approx(17 / 24)


def test_bt_ranks_stronger_players_first():
    comparisons = (
        [Comparison("a", "b", "a", "p1") for _ in range(30)]
        + [Comparison("b", "c", "b", "p2") for _ in range(25)]
        + [Comparison("a", "c", "a", "p3") for _ in range(35)]
        + [Comparison("b", "a", "b", "p4") for _ in range(10)]
    )
    fit = fit_bradley_terry_davidson(comparisons)
    strengths = fit["strengths"]
    assert strengths["a"] > strengths["b"] > strengths["c"]


def test_bt_keeps_an_undefeated_player_finite():
    comparisons = [Comparison("a", "b", "a", f"p{n}") for n in range(20)]
    fit = fit_bradley_terry_davidson(comparisons)
    assert math.isfinite(fit["log_strengths"]["a"])
    assert fit["log_strengths"]["a"] > fit["log_strengths"]["b"]


def test_bt_models_ties_instead_of_dropping_them():
    comparisons = [Comparison("a", "b", "tie", f"p{n}") for n in range(20)]
    fit = fit_bradley_terry_davidson(comparisons)
    assert math.isfinite(fit["log_tie"])
    # Con soli pareggi il parametro tie deve salire sopra il caso (tie=1).
    assert fit["tie"] > 1.0
    assert fit["strengths"]["a"] == pytest.approx(fit["strengths"]["b"], abs=1e-3)


@pytest.mark.parametrize(
    "overrides",
    [
        {"iterations": 0},
        {"iterations": 2.5},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
    ],
)
def test_bt_rejects_invalid_optimizer_settings(overrides):
    comparisons = [Comparison("a", "b", "a", "p1")]
    with pytest.raises(ValueError):
        fit_bradley_terry_davidson(comparisons, **overrides)


def test_bt_divergence_is_an_error_not_a_clamped_result():
    comparisons = [Comparison("a", "b", "tie", f"p{n}") for n in range(20)]
    with pytest.raises(ValueError, match="converge"):
        fit_bradley_terry_davidson(comparisons, learning_rate=50.0)


@pytest.mark.parametrize("overrides", [{"n_boot": 0}, {"n_boot": 1.5}, {"level": 1.0}])
def test_bt_bootstrap_rejects_invalid_settings(overrides):
    comparisons = [Comparison("a", "b", "a", "p1")]
    with pytest.raises(ValueError):
        bootstrap_bradley_terry(comparisons, **overrides)


def test_bt_rejects_unknown_outcome():
    with pytest.raises(ValueError):
        fit_bradley_terry_davidson([Comparison("a", "b", "boh", "p1")])


def test_bt_bootstrap_is_deterministic_and_reports_intervals():
    comparisons = (
        [Comparison("a", "b", "a", f"p{n}") for n in range(10)]
        + [Comparison("b", "c", "b", f"q{n}") for n in range(10)]
        + [Comparison("a", "c", "a", f"r{n}") for n in range(10)]
    )
    first = bootstrap_bradley_terry(comparisons, n_boot=50, seed=3)
    second = bootstrap_bradley_terry(comparisons, n_boot=50, seed=3)
    assert first == second
    assert set(first) == {"a", "b", "c"}
    for interval in first.values():
        assert interval["low"] <= interval["high"]
