"""Calibrazione dei rater: validazione dei giudizi e accordo.

I giudizi sono il punto in cui un errore di formato produce un α sbagliato senza
dare errore: ogni campo è obbligatorio e chiuso. L'α usa l'implementazione in
``larp_ai.stats``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from larp_ai.stats import krippendorff_alpha

RUBRIC_VERSION = "v0"
CALIBRATION_PROMPTS = 20
AXES = (
    "umorismo",
    "coerenza_lore",
    "italiano",
    "tenuta_personaggio",
    "risposta_prompt",
    "originalita",
    "registro",
    "igiene_tecnica",
)
PREFERENCES = ("a", "b", "tie")
DEFECTS = (
    "repetition",
    "italian_broken",
    "template_leak",
    "reasoning_leak",
    "off_character",
    "prompt_parroting",
    "generic_meme",
    "collapse",
    "too_short",
    "other",
)
THRESHOLDS = {"proceed": 0.80, "declare": 0.667}


class JudgmentError(ValueError):
    """Giudizio malformato: l'accordo non sarebbe calcolabile."""


@dataclass(frozen=True, slots=True)
class Judgment:
    rater: str
    prompt_id: str
    preference: str
    outputs: dict[str, str]
    scores: dict[str, dict[str, int]]
    defect: str
    why: str


def _require(record: dict, field: str) -> object:
    if field not in record:
        raise JudgmentError(f"campo mancante: {field}")
    return record[field]


def parse_judgment(record: dict) -> Judgment:
    if not isinstance(record, dict):
        raise JudgmentError(f"giudizio atteso come oggetto, ricevuto {type(record).__name__}")

    rater = _require(record, "rater")
    prompt_id = _require(record, "prompt_id")
    preference = _require(record, "preference")
    outputs = _require(record, "outputs")
    scores = _require(record, "scores")
    defect = _require(record, "defect")
    why = _require(record, "why")

    for name, value in (
        ("rater", rater),
        ("prompt_id", prompt_id),
        ("why", why),
    ):
        if not isinstance(value, str) or not value.strip():
            raise JudgmentError(f"{name} deve essere una stringa non vuota")
    if preference not in PREFERENCES:
        raise JudgmentError(f"preferenza non ammessa: {preference!r} (attese {PREFERENCES})")
    if defect not in DEFECTS:
        raise JudgmentError(f"difetto non ammesso: {defect!r} (attesi {DEFECTS})")

    if not isinstance(outputs, dict) or set(outputs) != {"a", "b"}:
        raise JudgmentError("outputs deve avere esattamente le chiavi 'a' e 'b'")
    if not all(isinstance(value, str) and value.strip() for value in outputs.values()):
        raise JudgmentError("gli output devono avere identificatori non vuoti")
    if outputs["a"] == outputs["b"]:
        raise JudgmentError("gli output a e b non possono coincidere")

    if not isinstance(scores, dict) or set(scores) != set(outputs.values()):
        raise JudgmentError("scores deve avere una voce per ogni output")

    normalized_scores: dict[str, dict[str, int]] = {}
    for output_id, values in scores.items():
        if not isinstance(values, dict) or set(values) != set(AXES):
            raise JudgmentError(f"l'output {output_id} deve avere tutti e 8 gli assi")
        for axis, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
                raise JudgmentError(
                    f"punteggio non ammesso per {output_id}/{axis}: {value!r} (1-5)"
                )
        normalized_scores[output_id] = dict(values)

    return Judgment(
        rater=rater,
        prompt_id=prompt_id,
        preference=preference,
        outputs=dict(outputs),
        scores=normalized_scores,
        defect=defect,
        why=why,
    )


def load_judgments(path: str | Path) -> list[Judgment]:
    path = Path(path)
    judgments: list[Judgment] = []
    seen: set[tuple[str, str]] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise JudgmentError(f"file dei giudizi illeggibile: {path}") from exc

    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JudgmentError(f"riga {number}: JSON non valido: {exc}") from exc
        judgment = parse_judgment(record)
        key = (judgment.rater, judgment.prompt_id)
        if key in seen:
            raise JudgmentError(
                f"riga {number}: giudizio duplicato per rater {judgment.rater} "
                f"e prompt {judgment.prompt_id}"
            )
        seen.add(key)
        judgments.append(judgment)

    if not judgments:
        raise JudgmentError(f"nessun giudizio in {path}")
    return judgments


def preference_alpha(judgments: list[Judgment]) -> float | None:
    _validate_shared_outputs(judgments)
    units: dict[str, list[str]] = {}
    for judgment in judgments:
        # Lo slot "a"/"b" è un alias e può cambiare fra rater. Il valore
        # comparabile è il lato canonico della coppia (output con id minore o
        # maggiore), non l'id completo: `cal_v0_01#A` e `cal_v0_02#A` sono due
        # categorie diverse e renderebbero l'accordo impossibile per costruzione.
        units.setdefault(judgment.prompt_id, []).append(_preference_side(judgment))
    try:
        return krippendorff_alpha(list(units.values()), level="nominal")
    except ValueError:
        # Nessun prompt giudicato da due rater: α non esiste, non è zero.
        return None


def _validate_shared_outputs(judgments: list[Judgment]) -> None:
    """La stessa coppia di output deve essere giudicata da tutti i rater.

    Con alias per-rater il "lato" della coppia sarebbe arbitrario e due rater
    che scelgono il primo output del proprio elenco risulterebbero d'accordo
    senza aver visto gli stessi testi.
    """
    pairs: dict[str, frozenset[str]] = {}
    for judgment in judgments:
        current = frozenset(judgment.outputs.values())
        expected = pairs.setdefault(judgment.prompt_id, current)
        if current != expected:
            raise JudgmentError(
                f"prompt {judgment.prompt_id}: il rater {judgment.rater} ha giudicato "
                f"output diversi ({sorted(current)} invece di {sorted(expected)})"
            )


def _preference_side(judgment: Judgment) -> str:
    if judgment.preference == "tie":
        return "tie"
    chosen = judgment.outputs[judgment.preference]
    first, second = sorted(judgment.outputs.values())
    return "first" if chosen == first else "second"


def axes_alpha(judgments: list[Judgment]) -> dict[str, float | None]:
    _validate_shared_outputs(judgments)
    # L'unità è (prompt, output): due prompt possono usare gli stessi id
    # ("sysA"/"sysB") senza che i loro giudizi formino un'unica unità.
    keys = sorted(
        {(judgment.prompt_id, output_id) for judgment in judgments for output_id in judgment.scores}
    )
    result: dict[str, float | None] = {}
    for axis in AXES:
        units = []
        for prompt_id, output_id in keys:
            values = [
                judgment.scores[output_id][axis]
                for judgment in judgments
                if judgment.prompt_id == prompt_id and output_id in judgment.scores
            ]
            if len(values) >= 2:
                units.append(values)
        # None = asse non calcolabile con i giudizi disponibili. Uno 0.0 finto
        # direbbe "disaccordo totale" invece di "dati mancanti".
        result[axis] = krippendorff_alpha(units, level="ordinal") if units else None
    return result


def verdict_for(worst: float) -> str:
    if worst >= THRESHOLDS["proceed"]:
        return "proceed"
    if worst >= THRESHOLDS["declare"]:
        return "proceed_declared"
    return "rewrite"


def _coverage(judgments: list[Judgment]) -> tuple[int, dict[str, list[str]]]:
    """Quanti prompt e quali rater mancano su ciascuno."""
    by_prompt: dict[str, set[str]] = {}
    for judgment in judgments:
        by_prompt.setdefault(judgment.prompt_id, set()).add(judgment.rater)
    raters = set().union(*by_prompt.values())
    missing = {
        prompt: sorted(raters - seen)
        for prompt, seen in sorted(by_prompt.items())
        if seen != raters
    }
    return len(by_prompt), missing


def agreement_report(
    judgments: list[Judgment],
    *,
    rubric_version: str = RUBRIC_VERSION,
    rubric_sha256: str | None = None,
    expected_prompts: int | None = None,
) -> dict:
    axes = axes_alpha(judgments)
    preference = preference_alpha(judgments)
    n_prompts, missing = _coverage(judgments)
    usable = {axis: value for axis, value in axes.items() if value is not None}
    not_computable = set(axes) - set(usable)
    if preference is None:
        not_computable.add("preference")
    # Un α calcolato su un solo prompt condiviso vale 1 per costruzione: non è
    # evidenza. Il gate richiede la copertura completa del set di calibrazione.
    if missing or (expected_prompts is not None and n_prompts < expected_prompts):
        not_computable.add("coverage")
    not_computable = sorted(not_computable)
    available = [*([preference] if preference is not None else []), *usable.values()]
    worst = min(available) if available else None
    # Un componente già sotto soglia squalifica la rubrica anche se altri dati
    # mancano: "incomplete" non deve nascondere un α cattivo ma calcolabile.
    if worst is not None and worst < THRESHOLDS["declare"]:
        verdict = "rewrite"
    elif worst is None or not_computable:
        verdict = "incomplete"
    else:
        verdict = verdict_for(worst)
    report = {
        "rubric_version": rubric_version,
        "n_judgments": len(judgments),
        "n_prompts": n_prompts,
        "raters": sorted({judgment.rater for judgment in judgments}),
        "coverage": {
            "prompts": n_prompts,
            "expected_prompts": expected_prompts,
            "missing_raters": missing,
        },
        "preference_alpha": preference,
        "axes_alpha": axes,
        "not_computable": not_computable,
        "weakest_axis": min(usable, key=usable.get) if usable else None,
        "worst_alpha": worst,
        "verdict": verdict,
        "thresholds": dict(THRESHOLDS),
    }
    if rubric_sha256 is not None:
        report["rubric_sha256"] = rubric_sha256
    return report


def write_agreement(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
