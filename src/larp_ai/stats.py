"""Statistica del protocollo di valutazione.

Nessuna dipendenza esterna: l'α di Krippendorff è implementato in casa perché la
libreria di riferimento è GPL, e il bootstrap è a cluster sui prompt perché i
giudizi sullo stesso prompt non sono osservazioni indipendenti.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, *, z: float = Z_95) -> tuple[float, float]:
    """Intervallo di Wilson per una proporzione.

    Diagnostica, non gate: con 120 cluster è troppo stretto. Il gate usa il
    bootstrap a cluster.
    """
    if n <= 0:
        raise ValueError("n deve essere > 0")
    if successes < 0 or successes > n:
        raise ValueError(f"successi fuori intervallo: {successes}/{n}")
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Percentile con interpolazione lineare (la stessa dei pacchetti standard)."""
    if not sorted_values:
        raise ValueError("percentile di una sequenza vuota")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def clustered_bootstrap_win_rate(
    outcomes: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> dict:
    """Win-rate con intervallo bootstrap a cluster sui prompt.

    ``outcomes`` associa a ogni prompt i suoi esiti (1.0 vittoria, 0.0
    sconfitta, 0.5 pareggio). Il ricampionamento è sui prompt, non sui singoli
    giudizi: due rater sullo stesso prompt non sono osservazioni indipendenti.
    """
    if not outcomes:
        raise ValueError("nessun esito da analizzare")
    if not 0.0 < level < 1.0:
        raise ValueError(f"livello fuori intervallo: {level}")

    clusters = [list(values) for values in outcomes.values()]
    if any(not cluster for cluster in clusters):
        raise ValueError("ogni prompt deve avere almeno un esito")
    for cluster in clusters:
        for value in cluster:
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"esito fuori intervallo: {value}")

    all_values = [float(value) for cluster in clusters for value in cluster]
    estimate = sum(all_values) / len(all_values)

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
        values = [float(value) for cluster in sample for value in cluster]
        means.append(sum(values) / len(values))
    means.sort()

    tail = (1.0 - level) / 2.0
    return {
        "estimate": estimate,
        "low": _percentile(means, tail),
        "high": _percentile(means, 1.0 - tail),
        "n_clusters": len(clusters),
        "n_judgments": len(all_values),
        "n_boot": n_boot,
        "seed": seed,
        "level": level,
    }


def krippendorff_alpha(
    units: Sequence[Sequence[object | None]],
    *,
    level: str = "nominal",
) -> float:
    """α di Krippendorff su unità con valori mancanti (``None``).

    Implementato dalla definizione con la matrice delle coincidenze: la
    libreria ``krippendorff`` è GPL e non entra nelle dipendenze.
    """
    if level not in ("nominal", "ordinal"):
        raise ValueError(f"livello non ammesso: {level!r} (attesi nominal, ordinal)")

    coincidence: dict[tuple[object, object], float] = {}
    observed_values: set[object] = set()
    for unit in units:
        present = [value for value in unit if value is not None]
        if len(present) < 2:
            continue
        weight = 1.0 / (len(present) - 1)
        for i, first in enumerate(present):
            observed_values.add(first)
            for j, second in enumerate(present):
                if i == j:
                    continue
                coincidence[(first, second)] = coincidence.get((first, second), 0.0) + weight

    if not coincidence:
        raise ValueError("nessuna unità con almeno due giudizi: α non calcolabile")

    marginals: dict[object, float] = {}
    for (first, _), count in coincidence.items():
        marginals[first] = marginals.get(first, 0.0) + count
    total = sum(marginals.values())

    if level == "ordinal":
        try:
            ordered = sorted(observed_values)
        except TypeError as exc:
            raise ValueError("il livello ordinale richiede valori ordinabili") from exc
        positions = {value: index for index, value in enumerate(ordered)}

        def delta_squared(first: object, second: object) -> float:
            low = positions[first]
            high = positions[second]
            if low > high:
                low, high = high, low
            between = sum(marginals.get(ordered[i], 0.0) for i in range(low, high + 1))
            return (between - (marginals[first] + marginals[second]) / 2.0) ** 2

    else:

        def delta_squared(first: object, second: object) -> float:
            return 0.0 if first == second else 1.0

    observed_disagreement = (
        sum(count * delta_squared(first, second) for (first, second), count in coincidence.items())
        / total
    )
    expected_disagreement = sum(
        marginals[first] * marginals[second] * delta_squared(first, second)
        for first in observed_values
        for second in observed_values
    ) / (total * (total - 1))
    if expected_disagreement == 0.0:
        return 1.0
    return 1.0 - observed_disagreement / expected_disagreement


@dataclass(frozen=True, slots=True)
class Comparison:
    """Un confronto a coppie giudicato da un rater.

    ``winner`` è il nome del giocatore che ha vinto, oppure ``"tie"``. Non è
    "a"/"b" posizionale: con i giocatori chiamati per nome, un esito posizionale
    si confonde con il nome del giocatore.
    """

    a: str
    b: str
    winner: str
    cluster: str  # prompt: unità del bootstrap


def _validate_comparisons(comparisons: Sequence[Comparison]) -> None:
    if not comparisons:
        raise ValueError("nessun confronto da modellare")
    for comparison in comparisons:
        if comparison.winner not in (comparison.a, comparison.b, "tie"):
            raise ValueError(
                f"vincitore non ammesso: {comparison.winner!r} "
                f"(attesi {comparison.a!r}, {comparison.b!r} o 'tie')"
            )
        if not comparison.a or not comparison.b or comparison.a == comparison.b:
            raise ValueError(f"confronto non valido: {comparison.a!r} vs {comparison.b!r}")


def fit_bradley_terry_davidson(
    comparisons: Sequence[Comparison],
    *,
    prior_sd: float = 1.0,
    tie_prior_sd: float = 1.0,
    iterations: int = 3000,
    learning_rate: float = 1.0,
) -> dict:
    """Modello Bradley-Terry-Davidson con prior MAP gaussiano.

    I pareggi sono modellati (parametro ``tie``), non scartati. Il prior tiene
    finito un giocatore che vince sempre: senza, la verosimiglianza spinge la
    forza all'infinito.
    """
    _validate_comparisons(comparisons)
    if not math.isfinite(prior_sd) or not math.isfinite(tie_prior_sd):
        raise ValueError("le deviazioni standard del prior devono essere finite")
    if prior_sd <= 0 or tie_prior_sd <= 0:
        raise ValueError("le deviazioni standard del prior devono essere positive")
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations <= 0:
        raise ValueError("iterations deve essere un intero positivo")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate deve essere un numero finito e positivo")

    players = sorted({name for comparison in comparisons for name in (comparison.a, comparison.b)})
    log_strength = {player: 0.0 for player in players}
    log_tie = 0.0
    count = float(len(comparisons))
    step = learning_rate / count
    diverged = False

    for _ in range(iterations):
        gradients = {player: 0.0 for player in players}
        tie_gradient = 0.0
        for comparison in comparisons:
            a, b = comparison.a, comparison.b
            exp_a = math.exp(log_strength[a])
            exp_b = math.exp(log_strength[b])
            tie_term = math.exp(log_tie + (log_strength[a] + log_strength[b]) / 2.0)
            denominator = exp_a + exp_b + tie_term

            share_a = (exp_a + 0.5 * tie_term) / denominator
            share_b = (exp_b + 0.5 * tie_term) / denominator
            share_tie = tie_term / denominator

            if comparison.winner == a:
                gradients[a] += 1.0 - share_a
                gradients[b] -= share_b
                tie_gradient -= share_tie
            elif comparison.winner == b:
                gradients[a] -= share_a
                gradients[b] += 1.0 - share_b
                tie_gradient -= share_tie
            else:
                gradients[a] += 0.5 - share_a
                gradients[b] += 0.5 - share_b
                tie_gradient += 1.0 - share_tie

        for player in players:
            gradients[player] -= log_strength[player] / (prior_sd * prior_sd)
            candidate = log_strength[player] + step * gradients[player]
            if not -60.0 <= candidate <= 60.0:
                diverged = True
            log_strength[player] = _clamp(candidate)
        tie_gradient -= log_tie / (tie_prior_sd * tie_prior_sd)
        candidate = log_tie + step * tie_gradient
        if not -60.0 <= candidate <= 60.0:
            diverged = True
        log_tie = _clamp(candidate)

    if diverged:
        raise ValueError(
            "il fit non converge con iterations/learning_rate dati: riduci learning_rate"
        )

    mean = sum(log_strength.values()) / len(players)
    log_strength = {player: value - mean for player, value in log_strength.items()}
    log_posterior = _bt_log_posterior(
        comparisons, log_strength, log_tie, prior_sd=prior_sd, tie_prior_sd=tie_prior_sd
    )
    return {
        "log_strengths": dict(log_strength),
        "strengths": {player: math.exp(value) for player, value in log_strength.items()},
        "log_tie": log_tie,
        "tie": math.exp(log_tie),
        "log_posterior": log_posterior,
        "n_comparisons": len(comparisons),
    }


def _clamp(value: float, limit: float = 60.0) -> float:
    """Tiene finito il logaritmo: un learning rate enorme non deve produrre inf."""
    return max(-limit, min(limit, value))


def _bt_log_posterior(
    comparisons: Sequence[Comparison],
    log_strength: Mapping[str, float],
    log_tie: float,
    *,
    prior_sd: float,
    tie_prior_sd: float,
) -> float:
    total = 0.0
    for comparison in comparisons:
        a, b = comparison.a, comparison.b
        exp_a = math.exp(log_strength[a])
        exp_b = math.exp(log_strength[b])
        tie_term = math.exp(log_tie + (log_strength[a] + log_strength[b]) / 2.0)
        denominator = exp_a + exp_b + tie_term
        if comparison.winner == a:
            total += log_strength[a] - math.log(denominator)
        elif comparison.winner == b:
            total += log_strength[b] - math.log(denominator)
        else:
            total += log_tie + (log_strength[a] + log_strength[b]) / 2.0 - math.log(denominator)
    total -= sum(value * value for value in log_strength.values()) / (2.0 * prior_sd * prior_sd)
    total -= log_tie * log_tie / (2.0 * tie_prior_sd * tie_prior_sd)
    return total


def bootstrap_bradley_terry(
    comparisons: Sequence[Comparison],
    *,
    n_boot: int = 200,
    seed: int = 42,
    level: float = 0.95,
    **fit_kwargs,
) -> dict[str, dict[str, float]]:
    """Intervalli di confidenza sui log-strength, ricampionando i prompt."""
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot <= 0:
        raise ValueError("n_boot deve essere un intero positivo")
    if not 0.0 < level < 1.0:
        raise ValueError("level deve stare fra 0 e 1 (esclusi)")
    fit = fit_bradley_terry_davidson(comparisons, **fit_kwargs)
    clusters: dict[str, list[Comparison]] = {}
    for comparison in comparisons:
        clusters.setdefault(comparison.cluster, []).append(comparison)
    if not clusters:
        raise ValueError("nessun cluster da ricampionare")

    keys = list(clusters)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {player: [] for player in fit["log_strengths"]}
    for _ in range(n_boot):
        drawn = [clusters[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
        resampled = [comparison for cluster in drawn for comparison in cluster]
        try:
            resampled_fit = fit_bradley_terry_davidson(resampled, **fit_kwargs)
        except ValueError:
            continue
        for player, value in resampled_fit["log_strengths"].items():
            samples[player].append(value)

    tail = (1.0 - level) / 2.0
    intervals: dict[str, dict[str, float]] = {}
    for player, estimate in fit["log_strengths"].items():
        values = sorted(samples[player])
        if not values:
            intervals[player] = {"estimate": estimate, "low": estimate, "high": estimate}
            continue
        intervals[player] = {
            "estimate": estimate,
            "low": _percentile(values, tail),
            "high": _percentile(values, 1.0 - tail),
        }
    return intervals
