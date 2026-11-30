"""Report: derivato da ``generations.jsonl``, rigenerabile, che rifiuta confronti invalidi.

Il report non produce mai la conclusione del pilot: produce i numeri automatici,
la completezza e le versioni. Il giudizio (win-rate, Bradley-Terry) arriva dai
rater e vive altrove. Un report che pretendesse di dire "il modello A è meglio"
sarebbe un report che mente.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from larp_ai import metrics as metrics_lib
from larp_ai.eval.prompts import PromptSetError, load_prompts, promptset_fingerprint
from larp_ai.messages import generation_slots
from larp_ai.runid import CONFIG_SCHEMA_VERSION, sha256_file

REPORT_SCHEMA_VERSION = 1
CONFIG_FILENAME = "config.json"
GENERATIONS_FILENAME = "generations.jsonl"
FAILED_FILENAME = "failed.jsonl"
REPORT_FILENAME = "report.json"

ROW_FIELDS = (
    "run_id",
    "prompt_id",
    "category",
    "intent",
    "difficulty",
    "held_out",
    "sample_idx",
    "turn_idx",
    "text",
    "finish_reason",
    "n_prompt_tokens",
    "n_new_tokens",
    "error",
)
CONFIG_FIELDS = (
    "schema_version",
    "run_id",
    "created_at",
    "model_ref",
    "model_slug",
    "revision",
    "quantization",
    "backend",
    "backend_metadata",
    "decoding",
    "decoding_hash",
    "seed",
    "samples",
    "promptset",
    "template",
    "metrics_version",
    "normalization_version",
    "code",
    "env",
)
FINISH_REASONS = ("stop", "length", "error")

# Campi che devono coincidere perché due run siano confrontabili.
# ``template_sha256`` c'è perché un template diverso significa un prompt reso
# diverso: "stessi prompt" sarebbe falso. ``quantization`` perché è un modello
# diverso a tutti gli effetti. ``samples`` perché cambia la distribuzione delle
# metriche (un campione non è tre campioni).
COMPARABLE_FIELDS = (
    ("promptset_sha256", "promptset"),
    ("decoding_hash", "decoding"),
    ("template_sha256", "template"),
    ("quantization", "quantization"),
    ("samples", "samples"),
    ("metrics_version", "metrics"),
    ("normalization_version", "normalization"),
)


class ReportError(ValueError):
    """Report non producibile: run incompleto, incoerente o non confrontabile."""


def read_config(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / CONFIG_FILENAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReportError(f"config.json non leggibile in {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ReportError(f"config.json non è JSON valido in {path}: {exc}") from exc


def read_generations(run_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / GENERATIONS_FILENAME
    if not path.exists():
        raise ReportError(f"generations.jsonl assente in {run_dir}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ReportError(f"riga {number} di {path} non è JSON valido: {exc}") from exc
    return rows


def count_failures(run_dir: str | Path) -> int:
    path = Path(run_dir) / FAILED_FILENAME
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def load_lexicon(path: str | Path) -> tuple[str, ...]:
    """Lessico di parole: una voce per riga, ``#`` apre un commento."""
    entries: list[str] = []
    seen: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        word = line.split("#", 1)[0].strip().lower()
        if word and word not in seen:
            seen.add(word)
            entries.append(word)
    if not entries:
        raise ReportError(f"lessico vuoto: {path}")
    return tuple(entries)


def validate_config(config: Mapping[str, Any]) -> list[str]:
    """Problemi del ``config.json``, come lista di stringhe leggibili."""
    problems: list[str] = []
    for field in CONFIG_FIELDS:
        if field not in config:
            problems.append(f"config: campo mancante {field!r}")
    if config.get("schema_version") != CONFIG_SCHEMA_VERSION:
        problems.append(
            f"config: schema_version {config.get('schema_version')!r} "
            f"diverso da {CONFIG_SCHEMA_VERSION}"
        )
    promptset = config.get("promptset")
    if not isinstance(promptset, Mapping) or "sha256" not in promptset:
        problems.append("config: promptset assente o senza impronta sha256")
    template = config.get("template")
    if not isinstance(template, Mapping) or "sha256" not in template:
        problems.append("config: template assente o senza impronta sha256")
    if not config.get("backend_metadata"):
        problems.append("config: backend_metadata vuoto (nessuna tracciabilità del backend)")
    return problems


def validate_generations(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> list[str]:
    """Problemi di ``generations.jsonl`` rispetto allo schema e al config."""
    problems: list[str] = []
    run_id = config.get("run_id")
    seen: set[tuple[Any, Any, Any]] = set()
    for index, row in enumerate(rows):
        for field in ROW_FIELDS:
            if field not in row:
                problems.append(f"riga {index}: campo mancante {field!r}")
        if row.get("run_id") != run_id:
            problems.append(
                f"riga {index}: run_id {row.get('run_id')!r} diverso dal config {run_id!r}"
            )
        if row.get("finish_reason") not in FINISH_REASONS:
            problems.append(
                f"riga {index}: finish_reason non ammesso: {row.get('finish_reason')!r}"
            )
        if not isinstance(row.get("prompt_id"), str) or not row.get("prompt_id"):
            problems.append(f"riga {index}: prompt_id mancante o vuoto")
        if not isinstance(row.get("text"), str):
            problems.append(f"riga {index}: text non è una stringa")
        for field in ("sample_idx", "turn_idx", "n_prompt_tokens", "n_new_tokens"):
            value = row.get(field)
            if not isinstance(value, int) or isinstance(value, bool):
                problems.append(f"riga {index}: {field} non è un intero: {value!r}")
        key = (row.get("prompt_id"), row.get("sample_idx"), row.get("turn_idx"))
        if key in seen:
            problems.append(f"riga {index}: chiave duplicata {key!r}")
        seen.add(key)
    return problems


def _recorded_promptset(
    config: Mapping[str, Any],
) -> tuple[list[Any] | None, str | None]:
    """Prompt set citato nel config, **verificato** contro l'impronta registrata.

    Restituisce ``(casi, problema)``: i casi sono ``None`` se il set non è
    raggiungibile o se il file non è più quello del run. Citare un'impronta senza
    ricontrollarla non rende il run verificabile: la rende solo documentata.
    """
    promptset = config.get("promptset") or {}
    path = promptset.get("path")
    if not path:
        return None, "il config non cita il prompt set"
    include_held_out = bool(promptset.get("include_held_out"))
    try:
        cases = load_prompts(path, include_held_out=include_held_out)
        recorded = promptset.get("sha256")
        if recorded:
            current = promptset_fingerprint(path, include_held_out=include_held_out)["sha256"]
            if current != recorded:
                return None, (
                    f"prompt set modificato: impronta {current[:12]} diversa da quella "
                    f"registrata {recorded[:12]}"
                )
    except PromptSetError as exc:
        return None, f"prompt set non utilizzabile ({exc})"
    return cases, None


def completeness(run_dir: str | Path) -> dict[str, Any]:
    """Cosa manca e cosa avanza rispetto a quanto il config promette."""
    run_dir = Path(run_dir)
    config = read_config(run_dir)
    rows = read_generations(run_dir)
    present = {(row["prompt_id"], int(row["sample_idx"]), int(row["turn_idx"])) for row in rows}

    cases, problem = _recorded_promptset(config)
    if cases is None:
        return {
            "expected": None,
            "present": len(present),
            "missing": None,
            "unexpected": None,
            "complete": False,
            "note": f"completezza non verificabile: {problem}",
        }

    samples = int(config.get("samples", 1))
    expected = {
        (case.id, sample_idx, turn_idx)
        for case in cases
        for sample_idx in range(samples)
        for turn_idx in range(len(generation_slots(case.messages)))
    }
    missing = sorted(expected - present)
    unexpected = sorted(present - expected)
    return {
        "expected": len(expected),
        "present": len(present),
        "missing": missing,
        "unexpected": unexpected,
        "complete": not missing and not unexpected and len(rows) == len(expected),
    }


def _versions(config: Mapping[str, Any]) -> dict[str, Any]:
    promptset = config.get("promptset") or {}
    template = config.get("template") or {}
    return {
        "promptset_sha256": promptset.get("sha256"),
        "template_sha256": template.get("sha256"),
        "decoding_hash": config.get("decoding_hash"),
        "quantization": config.get("quantization"),
        "metrics_version": config.get("metrics_version"),
        "normalization_version": config.get("normalization_version"),
        "samples": config.get("samples", 1),
    }


def _prompt_texts(config: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str] | None:
    """Testo del prompt per ogni riga, per la metrica di parroting.

    ``None`` se il prompt set non è raggiungibile, non combacia con le righe o
    non è più quello registrato nel config.
    """
    cases, _ = _recorded_promptset(config)
    if cases is None:
        return None
    by_id = {case.id: case for case in cases}
    texts: list[str] = []
    for row in rows:
        case = by_id.get(row["prompt_id"])
        if case is None:
            return None
        positions = generation_slots(case.messages)
        turn_idx = int(row["turn_idx"])
        if turn_idx >= len(positions):
            return None
        prefix = case.messages[: positions[turn_idx]]
        texts.append("\n".join(message.content for message in prefix))
    return texts


def _metrics(
    texts: Sequence[str],
    prompts: Sequence[str] | None,
    slang: Iterable[str],
    window: int,
) -> dict[str, Any]:
    return metrics_lib.compute_run_metrics(
        list(texts), prompts=None if prompts is None else list(prompts), slang=slang, window=window
    )


def build_report(
    run_dir: str | Path,
    *,
    slang: Iterable[str] = (),
    slang_path: str | Path | None = None,
    window: int = metrics_lib.DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Costruisce il report di un run. Rigenerabile: dipende solo dai file del run."""
    run_dir = Path(run_dir)
    config = read_config(run_dir)
    rows = read_generations(run_dir)

    texts = [row["text"] for row in rows]
    prompt_texts = _prompt_texts(config, rows)
    all_metrics = _metrics(texts, prompt_texts, slang, window)

    by_category: dict[str, Any] = {}
    for category in sorted({row["category"] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row["category"] == category]
        by_category[category] = _metrics(
            [texts[index] for index in indices],
            None if prompt_texts is None else [prompt_texts[index] for index in indices],
            slang,
            window,
        )

    by_sample: dict[str, Any] = {}
    sample_indices = sorted({int(row["sample_idx"]) for row in rows})
    for sample_idx in sample_indices:
        indices = [index for index, row in enumerate(rows) if int(row["sample_idx"]) == sample_idx]
        by_sample[str(sample_idx)] = _metrics(
            [texts[index] for index in indices],
            None if prompt_texts is None else [prompt_texts[index] for index in indices],
            slang,
            window,
        )

    n_failed = count_failures(run_dir)
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run_id": config.get("run_id"),
        "model_ref": config.get("model_ref"),
        "model_slug": config.get("model_slug"),
        "backend": config.get("backend"),
        "revision": config.get("revision"),
        "quantization": config.get("quantization"),
        "status": "partial" if n_failed else "complete",
        "n_failed": n_failed,
        "versions": _versions(config),
        "completeness": completeness(run_dir),
        "problems": [*validate_config(config), *validate_generations(rows, config)],
        "slang_lexicon": _lexicon_payload(slang_path, slang),
        "metrics": all_metrics,
        "by_category": by_category,
        "by_sample": by_sample,
    }


def _lexicon_payload(slang_path: str | Path | None, slang: Iterable[str]) -> dict[str, Any] | None:
    if slang_path is None:
        return None
    return {
        "path": str(slang_path),
        "sha256": sha256_file(slang_path),
        "count": len(tuple(slang)),
    }


def write_report(run_dir: str | Path, report: Mapping[str, Any] | None = None) -> Path:
    """Scrive ``report.json`` in modo deterministico."""
    run_dir = Path(run_dir)
    payload = build_report(run_dir) if report is None else report
    path = run_dir / REPORT_FILENAME
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def aggregate_reports(
    reports: Sequence[Mapping[str, Any]], *, allow_partial: bool = False
) -> dict[str, Any]:
    """Unisce report **già costruiti**, e solo se confrontabili. Altrimenti solleva."""
    indexed: dict[str, dict[str, Any]] = {}
    for report in reports:
        if report["status"] != "complete" and not allow_partial:
            raise ReportError(
                f"run partial: {report['run_id']} ha {report['n_failed']} generazioni fallite; "
                "un run incompleto non si aggrega (usa allow_partial per forzare)"
            )
        if not report["completeness"]["complete"]:
            raise ReportError(
                f"run incompleto: {report['run_id']} non copre tutte le chiavi attese "
                f"({report['completeness']})"
            )
        indexed[str(report["run_id"])] = dict(report)

    for field, label in COMPARABLE_FIELDS:
        values = {report["versions"].get(field) for report in indexed.values()}
        if len(values) > 1:
            detail = ", ".join(
                f"{key}={report['versions'].get(field)!r}" for key, report in indexed.items()
            )
            raise ReportError(f"run non confrontabili: {label} diverso fra i run ({detail})")

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "runs": indexed,
        "shared": {
            "promptset_sha256": _shared(indexed, "promptset_sha256"),
            "decoding_hash": _shared(indexed, "decoding_hash"),
            "metrics_version": _shared(indexed, "metrics_version"),
            "normalization_version": _shared(indexed, "normalization_version"),
            "samples": _shared(indexed, "samples"),
        },
    }


def aggregate(
    run_dirs: Sequence[str | Path],
    *,
    slang: Iterable[str] = (),
    slang_path: str | Path | None = None,
    allow_partial: bool = False,
    window: int = metrics_lib.DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Comodità: costruisce i report dalle cartelle e li aggrega."""
    reports = [
        build_report(run_dir, slang=slang, slang_path=slang_path, window=window)
        for run_dir in run_dirs
    ]
    return aggregate_reports(reports, allow_partial=allow_partial)


def _shared(reports: Mapping[str, Mapping[str, Any]], field: str) -> Any:
    values = [report["versions"].get(field) for report in reports.values()]
    return values[0] if values else None


def render_markdown(aggregate_report: Mapping[str, Any]) -> str:
    """Tabella leggibile. Dichiara in fondo cosa il report **non** afferma."""
    runs = aggregate_report.get("runs", {})
    lines = [
        "# Report dei run (metriche automatiche)",
        "",
        "| run | modello | backend | n | mattr | distinct_2 | self_bleu | rip. intra | vuote |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run_id in sorted(runs):
        report = runs[run_id]
        m = report["metrics"]
        lines.append(
            f"| `{run_id}` | {report['model_ref']} | {report['backend']} "
            f"| {m['n_texts']} | {m['mattr']:.3f} | {m['distinct_2']:.3f} "
            f"| {m['self_bleu']:.3f} | {m['repetition_rate_intra']:.3f} | {m['empty_rate']:.3f} |"
        )
    shared = aggregate_report.get("shared", {})
    lines += [
        "",
        "## Protocollo condiviso",
        "",
        f"- prompt set: `{shared.get('promptset_sha256')}`",
        f"- decoding: `{shared.get('decoding_hash')}`",
        f"- metriche: `{shared.get('metrics_version')}`, normalizzazione: "
        f"`{shared.get('normalization_version')}`",
        f"- campioni per prompt: {shared.get('samples')}",
        "",
        "## Cosa questo report non afferma",
        "",
        "- **Nessun giudizio di qualità e nessun win-rate**: questi numeri misurano difetti",
        "  meccanici (ripetizioni, povertà lessicale, auto-imitazione), non se una risposta è",
        "  divertente, coerente o in carattere.",
        "- **Nessuna decisione sulla base**: la scelta passa dal confronto pairwise **umano**",
        "  con intervallo di confidenza, non da questi valori.",
        "- I numeri valgono solo entro il prompt set e il decoding condivisi qui sopra.",
        "",
    ]
    return "\n".join(lines)
