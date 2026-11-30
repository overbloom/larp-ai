"""Da un foglio CSV compilato ai giudizi JSONL della calibrazione.

I rater non devono scrivere JSON a mano: compilano un CSV (uno per rater) con
una riga per prompt e gli 8 assi per ciascun output. Questo modulo converte il
foglio nel formato chiuso di ``larp_ai.calibration``, validando tutto prima di
scrivere: un punteggio fuori scala o un prompt mancante non producono un α
sbagliato, producono un errore.

Il CSV ha queste colonne (intestazioni esatte)::

    rater, prompt_id, preference, defect, why,
    umorismo_a, coerenza_lore_a, italiano_a, tenuta_personaggio_a,
    risposta_prompt_a, originalita_a, registro_a, igiene_tecnica_a,
    umorismo_b, coerenza_lore_b, italiano_b, tenuta_personaggio_b,
    risposta_prompt_b, originalita_b, registro_b, igiene_tecnica_b

``preference`` è ``a``, ``b`` o ``tie``; i punteggi sono interi 1-5. I suffissi
``a``/``b`` sono gli output ``#A``/``#B`` di ``outputs.jsonl``.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

from larp_ai.calibration import AXES, DEFECTS, PREFERENCES, JudgmentError, parse_judgment

BASE_COLUMNS = ("rater", "prompt_id", "preference", "defect", "why")
SCORE_COLUMNS = tuple(f"{axis}_{side}" for side in ("a", "b") for axis in AXES)
COLUMNS = (*BASE_COLUMNS, *SCORE_COLUMNS)


def read_outputs(path: str | Path) -> dict[str, dict[str, str]]:
    """``prompt_id -> {"a": output_id, "b": output_id}`` da ``outputs.jsonl``."""
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise JudgmentError(f"output non leggibili: {path}") from exc
    outputs: dict[str, dict[str, str]] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JudgmentError(f"{path}: riga {number} non è JSON valido") from exc
        prompt_id = record.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise JudgmentError(f"{path}: riga {number} senza prompt_id")
        sides = {}
        for side in ("a", "b"):
            output = record.get(side)
            output_id = output.get("output_id") if isinstance(output, dict) else None
            if not isinstance(output_id, str) or not output_id:
                raise JudgmentError(f"{path}: {prompt_id} senza output {side}")
            sides[side] = output_id
        if sides["a"] == sides["b"]:
            raise JudgmentError(f"{path}: {prompt_id} ha due output uguali")
        if prompt_id in outputs:
            raise JudgmentError(f"{path}: prompt duplicato {prompt_id}")
        outputs[prompt_id] = sides
    if not outputs:
        raise JudgmentError(f"{path}: nessun output")
    return outputs


def _decode(raw: bytes, path: Path) -> str:
    """UTF-8 (con o senza BOM), altrimenti cp1252 come salva Excel italiano."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise JudgmentError(
                f"{path}: codifica non riconosciuta; salva il CSV come UTF-8"
            ) from exc
        print(f"avviso: {path} letto come cp1252; meglio salvarlo in UTF-8", file=sys.stderr)
        return text


def _delimiter(first_line: str) -> str:
    counts = {";": first_line.count(";"), ",": first_line.count(","), "\t": first_line.count("\t")}
    return max(counts, key=counts.get) if max(counts.values()) else ","


def _score(raw: str | None, where: str) -> int:
    text = "" if raw is None else raw.strip()
    if not text:
        raise JudgmentError(f"{where}: punteggio mancante")
    try:
        value = float(text.replace(",", "."))
    except ValueError as exc:
        raise JudgmentError(f"{where}: punteggio non numerico {text!r}") from exc
    if not value.is_integer():
        raise JudgmentError(f"{where}: punteggio non intero {text!r}")
    number = int(value)
    if not 1 <= number <= 5:
        raise JudgmentError(f"{where}: punteggio {number} fuori scala 1-5")
    return number


def _clean(value: str | None) -> str:
    return "" if value is None else value.strip()


def read_csv(path: str | Path, outputs: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """Legge un foglio compilato e restituisce i record dei giudizi."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise JudgmentError(f"CSV illeggibile: {path}") from exc
    text = _decode(raw, path)
    first_line = text.splitlines()[0] if text.splitlines() else ""
    reader = csv.DictReader(io.StringIO(text), delimiter=_delimiter(first_line))
    if reader.fieldnames is None:
        raise JudgmentError(f"{path}: CSV vuoto")
    reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
    missing = [column for column in COLUMNS if column not in reader.fieldnames]
    extra = [column for column in reader.fieldnames if column not in COLUMNS]
    if missing or extra:
        raise JudgmentError(f"{path}: colonne mancanti {missing} o non ammesse {extra}")

    records: list[dict[str, Any]] = []
    for row in reader:
        where = f"{path.name}:{reader.line_num}"
        if None in row:
            raise JudgmentError(f"{where}: più valori che colonne")
        rater = _clean(row["rater"])
        prompt_id = _clean(row["prompt_id"])
        if not rater or not prompt_id:
            raise JudgmentError(f"{where}: rater e prompt_id sono obbligatori")
        if prompt_id not in outputs:
            raise JudgmentError(f"{where}: prompt sconosciuto {prompt_id!r}")
        preference = _clean(row["preference"]).lower()
        if preference not in PREFERENCES:
            raise JudgmentError(f"{where}: preferenza {preference!r}, attese {PREFERENCES}")
        defect = _clean(row["defect"]).lower()
        if defect not in DEFECTS:
            raise JudgmentError(f"{where}: difetto {defect!r}, attesi {DEFECTS}")
        why = _clean(row["why"])
        if not why:
            raise JudgmentError(f"{where}: 'why' è obbligatorio")

        scores = {}
        for side, output_id in outputs[prompt_id].items():
            scores[output_id] = {
                axis: _score(row[f"{axis}_{side}"], f"{where}:{axis}_{side}") for axis in AXES
            }
        record = {
            "rater": rater,
            "prompt_id": prompt_id,
            "preference": preference,
            "outputs": dict(outputs[prompt_id]),
            "scores": scores,
            "defect": defect,
            "why": why,
        }
        parse_judgment(record)  # stessa validazione del caricatore JSONL
        records.append(record)

    if not records:
        raise JudgmentError(f"{path}: nessuna riga compilata")
    return records


def convert(
    csv_paths: list[str | Path],
    *,
    outputs_path: str | Path,
    out_path: str | Path,
    min_raters: int = 2,
) -> list[dict[str, Any]]:
    """Converte uno o più CSV in ``judgments.jsonl``, con copertura completa."""
    outputs = read_outputs(outputs_path)
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for csv_path in csv_paths:
        for record in read_csv(csv_path, outputs):
            key = (record["rater"], record["prompt_id"])
            if key in seen:
                raise JudgmentError(f"giudizio duplicato per rater {key[0]} e prompt {key[1]}")
            seen.add(key)
            records.append(record)

    raters = sorted({record["rater"] for record in records})
    if len(raters) < min_raters:
        raise JudgmentError(f"servono almeno {min_raters} rater, trovati {raters}")
    expected = set(outputs)
    for rater in raters:
        rated = {record["prompt_id"] for record in records if record["rater"] == rater}
        missing = sorted(expected - rated)
        if missing:
            raise JudgmentError(f"il rater {rater} non ha giudicato: {missing}")

    records.sort(key=lambda record: (record["rater"], record["prompt_id"]))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
        ),
        encoding="utf-8",
        newline="\n",
    )
    return records


def write_templates(
    directory: str | Path,
    *,
    outputs_path: str | Path,
    raters: tuple[str, ...] = ("r1", "r2"),
    force: bool = False,
) -> list[Path]:
    """Scrive un CSV vuoto per rater, con prompt e colonne già pronte."""
    outputs = read_outputs(outputs_path)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for rater in raters:
        path = directory / f"judgments-{rater}.csv"
        if path.exists() and not force:
            raise JudgmentError(f"{path} esiste già (usa --force per sovrascriverlo)")
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(COLUMNS)
            for prompt_id in sorted(outputs):
                row = {column: "" for column in COLUMNS}
                row["rater"] = rater
                row["prompt_id"] = prompt_id
                writer.writerow([row[column] for column in COLUMNS])
        paths.append(path)
    return paths
