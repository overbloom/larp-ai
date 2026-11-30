"""Il runner: esegue un prompt set su un backend e scrive ``generations.jsonl``.

Tre proprietà non negoziabili, perché tutte le decisioni a valle si appoggiano a
questi file:

1. **una riga per slot generato**, con abbastanza contesto (categoria, intent,
   difficoltà, sample) da poter essere ricomposta in un transcript;
2. **riproducibilità byte per byte**: nessun timestamp, nessun tempo di
   latenza, chiavi ordinate, righe ordinate. Due run identici producono file
   identici anche con ``PYTHONHASHSEED`` diverso;
3. **ripartibilità**: un run interrotto riprende da dove era, e il file finale è
   identico a quello di un run pulito.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from larp_ai.backends import get_backend
from larp_ai.backends.base import Backend, GenerationResult
from larp_ai.decoding import Decoding
from larp_ai.eval.prompts import PromptCase, load_prompts, promptset_fingerprint
from larp_ai.messages import Message, generation_slots
from larp_ai.runid import (
    CONFIG_FILENAME,
    RunDirConflict,
    assert_run_dir_compatible,
    build_config,
    canonical_json,
    config_identity,
    make_run_id,
    read_existing_config,
    write_config,
)

GENERATIONS_FILENAME = "generations.jsonl"
FAILED_FILENAME = "failed.jsonl"
TIMING_FILENAME = "timing.jsonl"
# Ogni artefatto *derivato* va elencato qui: dopo uno svuotamento non deve
# sopravvivere nulla che descriva la configurazione precedente. Il nome del
# report è duplicato da ``eval/report.py`` e un test verifica che combacino.
DERIVED_FILENAMES = (GENERATIONS_FILENAME, FAILED_FILENAME, TIMING_FILENAME, "report.json")
RUNNER_VERSION = "v0"


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Tutto ciò che determina un run. Non c'è stato implicito da nessuna parte."""

    model_ref: str
    backend: str
    prompts_dir: Path
    out_dir: Path
    decoding: Decoding
    seed: int = 42
    revision: str | None = None
    quantization: str | None = None
    samples: int = 1
    include_held_out: bool = False
    force: bool = False
    backend_kwargs: Mapping[str, Any] = field(default_factory=dict)
    system_prompt: str | None = None


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_id: str
    run_dir: Path
    status: str
    n_generations: int  # righe scritte in questa invocazione
    n_total: int  # righe in generations.jsonl alla fine
    n_failed: int  # righe in failed.jsonl alla fine
    resumed: int  # righe già presenti, saltate


def _rows_by_key(path: Path) -> dict[tuple[str, int, int], dict[str, Any]]:
    """Righe già scritte, indicizzate per chiave. Righe illeggibili ignorate."""
    rows: dict[tuple[str, int, int], dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows[(row["prompt_id"], int(row["sample_idx"]), int(row["turn_idx"]))] = row
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return rows


def completed_keys(path: str | Path) -> set[tuple[str, int, int]]:
    """Chiavi ``(prompt_id, sample_idx, turn_idx)`` già presenti nel file."""
    return set(_rows_by_key(Path(path)))


def run(request: RunRequest) -> RunSummary:
    """Esegue il run e restituisce il riepilogo. Idempotente a parità di richiesta."""
    if request.samples < 1:
        raise ValueError(f"samples deve essere >= 1, ricevuto {request.samples}")

    cases = [
        _with_system_prompt(case, request.system_prompt)
        for case in load_prompts(request.prompts_dir, include_held_out=request.include_held_out)
    ]
    fingerprint = promptset_fingerprint(
        request.prompts_dir, include_held_out=request.include_held_out
    )
    run_id = make_run_id(
        model_ref=request.model_ref,
        backend=request.backend,
        decoding=request.decoding,
        seed=request.seed,
        quant=request.quantization,
    )
    run_dir = Path(request.out_dir) / run_id

    backend = get_backend(request.backend, **dict(request.backend_kwargs))
    backend.load(request.model_ref, revision=request.revision)

    config = build_config(
        run_id=run_id,
        model_ref=request.model_ref,
        backend=request.backend,
        decoding=request.decoding,
        seed=request.seed,
        metadata=backend.metadata(),
        promptset=fingerprint,
        template=_template_payload(backend, request.system_prompt),
        revision=request.revision,
        quantization=request.quantization,
        samples=request.samples,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    if _has_conflict(run_dir, config):
        if not request.force:
            # solleva con il dettaglio dei campi divergenti
            assert_run_dir_compatible(run_dir, config)
        # --force sovrascrive: le righe di un'altra configurazione non si mescolano
        _reset_outputs(run_dir)
    write_config(run_dir, config)

    generations_path = run_dir / GENERATIONS_FILENAME
    failed_path = run_dir / FAILED_FILENAME
    timing_path = run_dir / TIMING_FILENAME
    failed_path.touch(exist_ok=True)
    timing_path.touch(exist_ok=True)
    done = _rows_by_key(generations_path)

    written = resumed = 0
    with (
        generations_path.open("a", encoding="utf-8", newline="\n") as generations,
        failed_path.open("a", encoding="utf-8", newline="\n") as failures,
        timing_path.open("a", encoding="utf-8", newline="\n") as timings,
    ):
        for case in cases:
            positions = generation_slots(case.messages)
            for sample_idx in range(request.samples):
                decoding = replace(request.decoding, seed=request.seed + sample_idx)
                history = list(case.messages)
                for turn_idx, position in enumerate(positions):
                    key = (case.id, sample_idx, turn_idx)
                    if key in done:
                        # il turno va reinserito nel contesto, altrimenti il turno
                        # successivo ripartirebbe da una conversazione vuota
                        history[position] = Message(
                            role="assistant", content=str(done[key].get("text", ""))
                        )
                        resumed += 1
                        continue
                    prefix = tuple(history[:position])
                    started = time.perf_counter()
                    result, failure = _generate(backend, prefix, decoding)
                    elapsed = time.perf_counter() - started
                    _append(generations, _row(run_id, case, sample_idx, turn_idx, result))
                    _append(
                        timings,
                        _timing_row(run_id, case.id, sample_idx, turn_idx, result, elapsed),
                    )
                    written += 1
                    if failure is not None:
                        _append(
                            failures,
                            {
                                **failure,
                                "run_id": run_id,
                                "prompt_id": case.id,
                                "sample_idx": sample_idx,
                                "turn_idx": turn_idx,
                                "at": datetime.now(UTC).isoformat(),
                            },
                        )
                    history[position] = Message(role="assistant", content=result.text)

    _sort_rows(generations_path)
    n_failed = _count_lines(failed_path)
    return RunSummary(
        run_id=run_id,
        run_dir=run_dir,
        status="partial" if n_failed else "complete",
        n_generations=written,
        n_total=len(completed_keys(generations_path)),
        n_failed=n_failed,
        resumed=resumed,
    )


def _generate(
    backend: Backend, prefix: tuple[Message, ...], decoding: Decoding
) -> tuple[GenerationResult, dict[str, Any] | None]:
    """Genera un turno; qualsiasi errore diventa una riga, non un crash."""
    try:
        return backend.generate(prefix, decoding), None
    except Exception as exc:  # noqa: BLE001 — il runner non deve morire su un prompt
        empty = GenerationResult(
            text="",
            finish_reason="error",
            prompt_text="",
            n_prompt_tokens=0,
            n_new_tokens=0,
            # Solo la classe: il messaggio completo sta in failed.jsonl, così le
            # generazioni restano identificabili senza duplicare testo libero.
            error=type(exc).__name__,
        )
        failure = {
            "stage": "generate",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        return empty, failure


def _row(
    run_id: str,
    case: PromptCase,
    sample_idx: int,
    turn_idx: int,
    result: GenerationResult,
) -> dict[str, Any]:
    """Le sole cose che il report e i rater devono sapere di una generazione."""
    return {
        "run_id": run_id,
        "prompt_id": case.id,
        "category": case.category,
        "intent": case.intent,
        "difficulty": case.difficulty,
        "held_out": case.held_out,
        "sample_idx": sample_idx,
        "turn_idx": turn_idx,
        "text": result.text,
        "finish_reason": result.finish_reason,
        "n_prompt_tokens": result.n_prompt_tokens,
        "n_new_tokens": result.n_new_tokens,
        "error": result.error,
    }


def _template_payload(backend: Backend, system_prompt: str | None = None) -> dict[str, Any]:
    """Impronta di tutto ciò che decide *come* il modello vede il prompt.

    Template, kwarg e system prompt cambiano la resa a parità di messaggi: se
    non entrano qui, due run diversi finiscono nello stesso ``run_id``.
    """
    template = backend.chat_template()
    payload: dict[str, Any] = {
        "chat_template": template,
        "chat_template_sha256": hashlib.sha256((template or "").encode("utf-8")).hexdigest(),
        "kwargs": dict(backend.template_kwargs()),
        "system_prompt": system_prompt,
    }
    payload["sha256"] = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return payload


def _with_system_prompt(case: PromptCase, system_prompt: str | None) -> PromptCase:
    """Aggiunge il system prompt solo se il prompt non ne dichiara già uno.

    Gli indici degli slot sono calcolati *dopo* l'inserimento, quindi un turno
    assistant da generare resta al suo posto.
    """
    if not system_prompt:
        return case
    if case.messages and case.messages[0].role == "system":
        return case
    return replace(
        case,
        messages=(Message(role="system", content=system_prompt), *case.messages),
    )


def _timing_row(
    run_id: str,
    prompt_id: str,
    sample_idx: int,
    turn_idx: int,
    result: GenerationResult,
    seconds: float,
) -> dict[str, Any]:
    """Tempi di un singolo turno, in un file che nessun report legge.

    ``generations.jsonl`` deve restare byte-identico tra due run uguali: un
    timestamp o una latenza lì dentro renderebbe impossibile la verifica.
    """
    tokens_per_second = (
        round(result.n_new_tokens / seconds, 3) if seconds > 0 and result.n_new_tokens else None
    )
    return {
        "run_id": run_id,
        "prompt_id": prompt_id,
        "sample_idx": sample_idx,
        "turn_idx": turn_idx,
        "seconds": round(seconds, 4),
        "n_prompt_tokens": result.n_prompt_tokens,
        "n_new_tokens": result.n_new_tokens,
        "tokens_per_second": tokens_per_second,
        "finish_reason": result.finish_reason,
        "at": datetime.now(UTC).isoformat(),
    }


def _has_conflict(run_dir: Path, config: Mapping[str, Any]) -> bool:
    """La directory contiene già un run di configurazione diversa?

    Un ``config.json`` illeggibile conta come conflitto: non si può dimostrare
    che le righe presenti appartengano a questa configurazione, e mescolarle
    silenziosamente è il danno che questo controllo esiste per evitare.
    """
    if not (run_dir / CONFIG_FILENAME).exists():
        return False
    try:
        existing = read_existing_config(run_dir)
    except RunDirConflict:
        return True
    if existing is None:
        return False
    return config_identity(existing) != config_identity(config)


def _reset_outputs(run_dir: Path) -> None:
    """Cancella ogni artefatto derivato: si riparte da zero, non si integra."""
    for name in DERIVED_FILENAMES:
        path = run_dir / name
        if path.exists():
            path.unlink()


def _append(handle: Any, row: Mapping[str, Any]) -> None:
    """Scrive una riga e la rende durevole: un crash non tronca il file."""
    handle.write(canonical_json(row) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _sort_rows(path: Path) -> None:
    """Riordina il file per chiave.

    Serve a una cosa sola: dopo una ripartenza le righe nuove finiscono in coda,
    e senza questo passaggio il file di un run ripreso non sarebbe identico a
    quello di un run pulito.

    Le righe illeggibili (una coda scritta a metà prima di un crash) vengono
    **scartate** invece di far fallire il run: la loro chiave non è in
    ``_rows_by_key``, quindi il ciclo le ha già rigenerate.
    """
    if not path.exists():
        return
    rows: list[dict[str, Any]] = []
    unreadable = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            unreadable += 1
    ordered = sorted(rows, key=lambda row: (row["prompt_id"], row["sample_idx"], row["turn_idx"]))
    if not unreadable and rows == ordered:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(canonical_json(row) + "\n" for row in ordered), encoding="utf-8", newline="\n"
    )
    os.replace(temporary, path)


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
