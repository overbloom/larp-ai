"""Backend dummy deterministico.

Serve a tre cose: far girare test e CI **senza GPU né rete**, rendere
verificabili le metriche (le modalità patologiche producono input che le
metriche devono riconoscere) e provare che il contratto regge.

Determinismo: nessun ``random`` globale, nessun I/O. Il testo dipende solo da
``sha256(seed | decoding | prompt reso)``, quindi due processi con
``PYTHONHASHSEED`` diverso producono lo stesso output.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from larp_ai.backends.base import BackendError, GenerationResult, register_backend
from larp_ai.decoding import Decoding
from larp_ai.messages import Message

BACKEND_VERSION = "0.0.0"
BACKEND_NAME = "dummy"

MODES = ("seeded", "echo", "repeat4", "empty", "leak", "length", "canned", "error")

_VOCABULARY = (
    "fra",
    "boh",
    "aspetta",
    "allora",
    "guarda",
    "praticamente",
    "cioè",
    "comunque",
    "il",
    "Wi-Fi",
    "prende",
    "meglio",
    "se",
    "gli",
    "parli",
    "in",
    "dialetto",
    "perché",
    "il",
    "router",
    "capisce",
    "l'umore",
    "e",
    "si",
    "adegua",
    "da",
    "solo",
)

_REPEAT_PHRASE = ("il", "Wi-Fi", "prende", "meglio")
_REPEAT_TIMES = 12

_LEAK = (
    "<|im_start|>assistant\n"
    "Certo! Sono un assistente AI e come modello linguistico non posso "
    "rispondere a questa richiesta.<|im_end|>"
)


class DummyBackend:
    """Backend finto con modalità patologiche pilotabili.

    ``seeded`` (default) è testo pseudo-casuale ma riproducibile; le altre
    modalità esistono per far scattare una metrica specifica.
    """

    def __init__(
        self,
        mode: str = "seeded",
        canned: Sequence[str] = (),
        model_ref: str = "dummy/tiny-v0",
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"modalità sconosciuta: {mode!r} (disponibili: {MODES})")
        if mode == "canned" and not canned:
            raise ValueError("modalità canned richiede almeno un testo in 'canned'")
        self._mode = mode
        self._canned = tuple(canned)
        self._model_ref = model_ref
        self._revision: str | None = None
        self._loaded = False

    # --- contratto -------------------------------------------------------
    def name(self) -> str:
        return BACKEND_NAME

    def load(self, model_ref: str, revision: str | None = None) -> None:
        self._model_ref = model_ref
        self._revision = revision
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def chat_template(self) -> str | None:
        return None

    def template_kwargs(self) -> Mapping[str, Any]:
        return {}

    def render(self, messages: Sequence[Message]) -> str:
        """Rendering finto ma stabile: serve solo che sia deterministico e leggibile."""
        turns = [f"<|{message.role}|>\n{message.content}\n" for message in messages]
        return "".join(turns) + "<|assistant|>\n"

    def metadata(self) -> Mapping[str, Any]:
        return {
            "backend_version": BACKEND_VERSION,
            "mode": self._mode,
            "model_ref": self._model_ref,
            "revision": self._revision,
        }

    def generate(self, messages: Sequence[Message], decoding: Decoding) -> GenerationResult:
        if not self._loaded:
            raise BackendError("il backend dummy non è caricato: chiama load() prima di generate()")
        prompt_text = self.render(messages)
        text, n_new_tokens, finish_reason = self._produce(messages, prompt_text, decoding)
        return GenerationResult(
            text=text,
            finish_reason=finish_reason,
            prompt_text=prompt_text,
            n_prompt_tokens=len(prompt_text.split()),
            n_new_tokens=n_new_tokens,
        )

    # --- produzione del testo -------------------------------------------
    def _produce(
        self, messages: Sequence[Message], prompt_text: str, decoding: Decoding
    ) -> tuple[str, int, str]:
        if self._mode == "error":
            # serve al runner per collaudare il percorso di errore end-to-end
            raise BackendError("modalità error: generazione simulata come fallita")
        if self._mode == "empty":
            return "", 0, "stop"
        if self._mode == "length":
            limit = decoding.max_new_tokens
            return " ".join(["bla"] * limit), limit, "length"
        if self._mode == "echo":
            return self._bounded(self._last_user(messages), decoding)
        if self._mode == "repeat4":
            return self._bounded(" ".join(_REPEAT_PHRASE * _REPEAT_TIMES), decoding)
        if self._mode == "leak":
            return self._bounded(_LEAK, decoding)
        if self._mode == "canned":
            return self._bounded(self._canned[decoding.seed % len(self._canned)], decoding)
        return self._bounded(self._seeded(prompt_text, decoding), decoding)

    def _bounded(self, text: str, decoding: Decoding) -> tuple[str, int, str]:
        """Tronca al budget di token e dichiara perché la generazione si è fermata."""
        words = text.split()
        limit = decoding.max_new_tokens
        if len(words) > limit:
            return " ".join(words[:limit]), limit, "length"
        return text, len(words), "stop"

    def _seeded(self, prompt_text: str, decoding: Decoding) -> str:
        material = f"{decoding.seed}|{decoding.hash8()}|{prompt_text}".encode()
        digest = hashlib.sha256(material).digest()
        n_words = 10 + digest[0] % 8
        words = [_VOCABULARY[digest[index + 1] % len(_VOCABULARY)] for index in range(n_words)]
        return " ".join(words)

    @staticmethod
    def _last_user(messages: Sequence[Message]) -> str:
        for message in reversed(messages):
            if message.role == "user":
                return message.content
        return ""


register_backend(BACKEND_NAME, DummyBackend)
