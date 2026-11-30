"""Output anonimi A/B per la calibrazione della rubrica.

La calibrazione confronta due sistemi sugli stessi prompt. Il rater non deve
sapere quale modello ha prodotto quale testo: per ogni prompt l'assegnazione
A/B è estratta con un seed fisso e la chiave resta fuori dal repository.

I transcript multi-turno contengono *tutti* i turni generati, non solo l'ultimo:
la rubrica giudica la scena, non l'ultima battuta.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from larp_ai.eval.prompts import load_prompts, promptset_fingerprint

DEFAULT_SEED = 20261021
SIDES = ("a", "b")
EXPECTED_PROMPTS = 20


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"{path}: non leggibile ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: JSON non valido ({exc})") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: atteso un oggetto JSON")
    return payload


def _load_generations(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Righe di un run, raggruppate per prompt e ordinate per turno."""
    path = run_dir / "generations.jsonl"
    if not path.exists():
        raise ValueError(f"{run_dir}: generations.jsonl assente")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: riga {number} non è JSON valido") from exc
        if int(row.get("sample_idx", 0)) != 0:
            raise ValueError(f"{path}: riga {number} ha sample_idx != 0")
        if row.get("finish_reason") == "error" or row.get("error"):
            raise ValueError(
                f"{path}: riga {number} è una generazione fallita "
                f"({row.get('error') or row.get('finish_reason')})"
            )
        grouped.setdefault(str(row.get("prompt_id")), []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["turn_idx"]))
    return grouped


def _run_label(run_dir: Path, config: dict[str, Any]) -> dict[str, str]:
    run_id = config.get("run_id")
    model_ref = config.get("model_ref")
    if not isinstance(run_id, str) or not isinstance(model_ref, str):
        raise ValueError(f"{run_dir}/config.json: run_id o model_ref mancante")
    return {"run_id": run_id, "model_ref": model_ref}


def _turns_for(
    case_id: str,
    rows: dict[str, list[dict[str, Any]]],
    expected_slots: int,
    run_dir: Path,
) -> list[str]:
    prompt_rows = rows.get(case_id)
    if prompt_rows is None:
        raise ValueError(f"{run_dir}: manca il prompt {case_id}")
    indices = [int(row["turn_idx"]) for row in prompt_rows]
    if indices != list(range(expected_slots)):
        raise ValueError(
            f"{run_dir}: {case_id} ha turni {indices}, attesi {list(range(expected_slots))}"
        )
    return [str(row.get("text", "")) for row in prompt_rows]


def _scene(case: Any) -> list[dict[str, Any]]:
    """Messaggi del prompt; i turni assistant da generare hanno ``content: null``."""
    return [
        {"role": message.role, "content": None if message.role == "assistant" else message.content}
        for message in case.messages
    ]


def _transcript(scene: list[dict[str, Any]], turns: list[str]) -> list[dict[str, str]]:
    """Interlaccia i turni generati nella scena, nell'ordine dei segnaposto."""
    transcript: list[dict[str, str]] = []
    index = 0
    for message in scene:
        if message["content"] is None:
            if index >= len(turns):
                raise ValueError("numero di turni generati inferiore ai segnaposto")
            transcript.append({"role": "assistant", "content": turns[index]})
            index += 1
        else:
            transcript.append({"role": message["role"], "content": message["content"]})
    if index != len(turns):
        raise ValueError("numero di turni generati superiore ai segnaposto")
    return transcript


def build(
    run_dirs: list[Path],
    *,
    prompts_dir: Path,
    out: Path,
    markdown: Path,
    key_path: Path,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    if len(run_dirs) != 2:
        raise ValueError("servono esattamente due run")
    if run_dirs[0].resolve() == run_dirs[1].resolve():
        raise ValueError("i due run devono essere diversi")

    cases = load_prompts(prompts_dir)
    if len(cases) != EXPECTED_PROMPTS:
        raise ValueError(f"attesi {EXPECTED_PROMPTS} prompt di calibrazione, trovati {len(cases)}")
    fingerprint = promptset_fingerprint(prompts_dir, include_held_out=False)["sha256"]

    labels: list[dict[str, str]] = []
    generations: list[dict[str, list[dict[str, Any]]]] = []
    for run_dir in run_dirs:
        config = _read_json(run_dir / "config.json")
        recorded = (config.get("promptset") or {}).get("sha256")
        if recorded != fingerprint:
            raise ValueError(
                f"{run_dir}: prompt set diverso da quello atteso "
                f"({str(recorded)[:12]} != {fingerprint[:12]})"
            )
        labels.append(_run_label(run_dir, config))
        generations.append(_load_generations(run_dir))

    rng = random.Random(seed)
    assignment: dict[str, dict[str, str]] = {}
    records: list[dict[str, Any]] = []
    for case in cases:
        slots = sum(1 for message in case.messages if message.role == "assistant")
        turns = [
            _turns_for(case.id, rows, slots, run_dir)
            for rows, run_dir in zip(generations, run_dirs, strict=True)
        ]
        first_is_a = rng.random() < 0.5
        order = (0, 1) if first_is_a else (1, 0)
        scene = _scene(case)
        record: dict[str, Any] = {
            "prompt_id": case.id,
            "category": case.category,
            "intent": case.intent,
            "messages": scene,
        }
        for index, side in zip(order, SIDES, strict=True):
            record[side] = {
                "output_id": f"{case.id}#{side.upper()}",
                "turns": turns[index],
                "transcript": _transcript(scene, turns[index]),
            }
            assignment.setdefault(case.id, {})[side] = labels[index]["run_id"]
        records.append(record)

    payload = {
        "schema_version": 1,
        "seed": seed,
        "promptset_sha256": fingerprint,
        "runs": {str(index): label for index, label in enumerate(labels)},
        "assignment": assignment,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
        ),
        encoding="utf-8",
        newline="\n",
    )
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_markdown(records), encoding="utf-8", newline="\n")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return records


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def render_markdown(records: list[dict[str, Any]]) -> str:
    lines = [
        "# Calibrazione rubrica v0 — output anonimi",
        "",
        "Giudica i due output con gli 8 assi della rubrica (`evals/rubric/v0.md`).",
        "I nomi dei modelli non sono indicati: non cercarli, non importa saperli.",
        "",
        "Per ogni prompt compila una riga di `judgments.jsonl` con `outputs`",
        '`{"a": "<id A>", "b": "<id B>"}`, i punteggi per output e la preferenza.',
        "",
    ]
    for record in records:
        lines += [
            f"## {record['prompt_id']} — {record['category']}",
            "",
            f"**Intento**: {record['intent']}",
            "",
        ]
        for side in SIDES:
            output = record[side]
            lines += [f"### Output {side.upper()} (`{output['output_id']}`)", ""]
            for message in output["transcript"]:
                speaker = "Utente" if message["role"] == "user" else "Modello"
                lines += [f"**{speaker}**", "", _quote(message["content"]), ""]
        lines += ["---", ""]
    return "\n".join(lines)
