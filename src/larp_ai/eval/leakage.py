"""Rilevatore anti-leakage a 8-gram.

Confronta i prompt del set di valutazione con i testi usati per addestrare il
modello studente. In P0 il corpus di training non esiste ancora: il controllo
serve a testare il rilevatore, e a P1 diventa un requisito sui testi veri.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from larp_ai.eval.prompts import load_prompts
from larp_ai.textnorm import normalized_ngrams

LEAK_NGRAM = 8


@dataclass(frozen=True, slots=True)
class Leak:
    """Una sovrapposizione fra un prompt e un documento del corpus."""

    prompt_id: str
    corpus_index: int
    gram: str


def detect_leaks(
    prompts: Mapping[str, str],
    corpus: Sequence[str],
    *,
    n: int = LEAK_NGRAM,
) -> list[Leak]:
    """Restituisce una segnalazione per ogni coppia (prompt, documento).

    Un testo copiato produce molti 8-gram sovrapposti: riportarli tutti
    gonfierebbe il conteggio senza aggiungere informazione. La prima
    sovrapposizione per documento è sufficiente a dire "questo prompt viene da
    quel documento".
    """
    corpus_grams: dict[tuple[str, ...], list[int]] = {}
    for index, document in enumerate(corpus):
        for gram in normalized_ngrams(document, n):
            indices = corpus_grams.setdefault(gram, [])
            if index not in indices:
                indices.append(index)

    leaks: list[Leak] = []
    for prompt_id, text in prompts.items():
        seen_documents: set[int] = set()
        for gram in normalized_ngrams(text, n):
            for index in corpus_grams.get(gram, ()):
                if index in seen_documents:
                    continue
                seen_documents.add(index)
                leaks.append(Leak(prompt_id=prompt_id, corpus_index=index, gram=" ".join(gram)))
    return leaks


def _read_corpus(path: Path) -> list[str]:
    """Legge il corpus: un documento per riga JSONL o per paragrafo ``.txt``.

    Nei ``.txt`` i documenti si separano con una riga vuota, non con un a capo:
    un paragrafo mandato a capo resterebbe un solo documento e gli 8-gram
    sopravviverebbero alla piegatura. Un file senza righe vuote è un documento
    unico, quindi gli indici del report non distinguono testi diversi: per il
    corpus di training usare JSONL.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"corpus illeggibile: {path}") from exc

    if path.suffix.lower() == ".jsonl":
        documents: list[str] = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"corpus riga {number}: JSON non valido: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"corpus riga {number}: atteso un oggetto JSON")
            value = record.get("text") or record.get("content")
            if not isinstance(value, str):
                raise ValueError(f"corpus riga {number}: manca il campo 'text'")
            documents.append(value)
        return documents

    # Un .txt è testo, non una lista di righe: un paragrafo mandato a capo
    # spezzerebbe gli 8-gram e nasconderebbe la copia. I paragrafi si separano
    # con una riga vuota.
    return [chunk.strip() for chunk in re.split(r"\n\s*\n", text) if chunk.strip()]


def check_leakage(
    prompts_path: str | Path,
    corpus_path: str | Path | None,
    *,
    n: int = LEAK_NGRAM,
) -> dict:
    """Controllo completo: prompt del set contro corpus di training.

    Se il corpus non esiste il risultato è ``skipped`` con un motivo esplicito:
    un controllo che non può girare non deve sembrare pulito.
    """
    cases = load_prompts(prompts_path, include_held_out=True)
    prompts = {case.id: " ".join(message.content for message in case.messages) for case in cases}

    if corpus_path is None:
        return {"status": "skipped", "reason": "corpus non fornito", "leaks": []}
    corpus_path = Path(corpus_path)
    if not corpus_path.exists():
        return {"status": "skipped", "reason": f"corpus assente: {corpus_path}", "leaks": []}

    documents = _read_corpus(corpus_path)
    if not documents:
        return {
            "status": "skipped",
            "reason": f"corpus vuoto: {corpus_path}",
            "leaks": [],
        }
    leaks = detect_leaks(prompts, documents, n=n)
    return {
        "status": "leak" if leaks else "ok",
        "n": n,
        "corpus_documents": len(documents),
        "leaks": [asdict(leak) for leak in leaks],
    }
