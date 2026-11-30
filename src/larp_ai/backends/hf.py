"""Backend ``transformers`` (CUDA).

Due regole non negoziabili:

1. **Nessun import di torch a livello di modulo.** La CI installa solo le
   dipendenze core: importare ``torch`` qui renderebbe il pacchetto
   inutilizzabile senza GPU.
2. **Nessun fallback silenzioso sul template.** Se un kwarg dichiarato (per
   esempio ``enable_thinking``) non esiste nel template del modello, il backend
   fallisce: un template di default renderizzato di nascosto misura un'altra
   cosa rispetto a quella dichiarata nel ``config.json``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from larp_ai.backends.base import BackendError, GenerationResult, register_backend
from larp_ai.decoding import Decoding
from larp_ai.messages import Message

BACKEND_NAME = "hf"
BACKEND_VERSION = "0.1.0"

DTYPES = ("bfloat16", "float16", "float32")

# Nomi di mese fissi: ``strftime`` dipende dal locale e il run deve essere
# riproducibile su una macchina qualsiasi.
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_FROZEN_DATE_FORMAT = "%d %B %Y"


class HfBackend:
    """Carica un modello Hugging Face e genera un turno alla volta (batch 1)."""

    def __init__(
        self,
        *,
        model_class: str = "AutoModelForCausalLM",
        template_kwargs: Mapping[str, Any] | None = None,
        dtype: str = "bfloat16",
        device: str = "cuda",
        load_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        if not isinstance(model_class, str) or not model_class.isidentifier():
            raise ValueError(f"model_class non valida: {model_class!r}")
        if dtype not in DTYPES:
            raise ValueError(f"dtype non supportato: {dtype!r} (attesi {DTYPES})")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device deve essere una stringa non vuota")
        if load_retries < 1:
            raise ValueError(f"load_retries deve essere >= 1, ricevuto {load_retries}")
        if retry_delay < 0:
            raise ValueError(f"retry_delay non può essere negativo: {retry_delay}")

        self._model_class = model_class
        self._template_kwargs = dict(template_kwargs or {})
        self._dtype = dtype
        self._device = device
        self._load_retries = load_retries
        self._retry_delay = retry_delay

        self._torch: Any = None
        self._transformers: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._chat_template: str | None = None
        self._revision: str | None = None
        self._resolved_revision: str | None = None
        self._loaded = False

    # --- contratto -------------------------------------------------------
    def name(self) -> str:
        return BACKEND_NAME

    def load(self, model_ref: str, revision: str | None = None) -> None:
        """Carica tokenizer e modello a una revisione esplicita.

        Il retry copre i download HF instabili; un errore di configurazione
        fallisce comunque dopo il numero di tentativi dichiarato, mai in
        silenzio.
        """
        if revision is None:
            raise BackendError(
                f"revision obbligatoria per il backend hf ({model_ref}): "
                "'main' non identifica un run riproducibile"
            )

        torch = _import_torch()
        transformers = _import_transformers()
        try:
            model_class = getattr(transformers, self._model_class)
        except AttributeError:
            raise BackendError(
                f"transformers {transformers.__version__} non espone {self._model_class!r}"
            ) from None

        torch_dtype = getattr(torch, self._dtype, None)
        if torch_dtype is None:
            raise BackendError(f"torch {torch.__version__} non espone il dtype {self._dtype!r}")

        tokenizer = model = None
        last_error: Exception | None = None
        for attempt in range(1, self._load_retries + 1):
            try:
                tokenizer = transformers.AutoTokenizer.from_pretrained(model_ref, revision=revision)
                model = model_class.from_pretrained(model_ref, revision=revision, dtype=torch_dtype)
                break
            except Exception as exc:  # noqa: BLE001 — il retry deve coprire gli errori HF
                last_error = exc
                if attempt == self._load_retries:
                    break
                time.sleep(self._retry_delay * attempt)

        if tokenizer is None or model is None:
            raise BackendError(
                f"caricamento di {model_ref}@{revision} fallito dopo "
                f"{self._load_retries} tentativi: "
                f"{type(last_error).__name__}: {last_error}"
            ) from last_error

        model.to(self._device)
        model.eval()

        chat_template = getattr(tokenizer, "chat_template", None)
        if not chat_template:
            raise BackendError(
                f"{model_ref} non dichiara un chat template: il rendering non è ricostruibile"
            )
        _assert_template_supports(chat_template, self._template_kwargs)

        self._torch = torch
        self._transformers = transformers
        self._tokenizer = tokenizer
        self._model = model
        self._chat_template = chat_template
        self._revision = revision
        self._resolved_revision = getattr(model.config, "_commit_hash", None) or revision
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def chat_template(self) -> str | None:
        self._require_loaded()
        return self._chat_template

    def template_kwargs(self) -> Mapping[str, Any]:
        # ``strftime_now`` resta la data ISO dichiarata: la callable nasce solo
        # al momento del render, ma l'identità del run deve registrare il valore.
        return dict(self._template_kwargs)

    def render(self, messages: Sequence[Message]) -> str:
        self._require_loaded()
        payload = [{"role": message.role, "content": message.content} for message in messages]
        return self._tokenizer.apply_chat_template(
            payload,
            tokenize=False,
            add_generation_prompt=True,
            **_materialize_template_kwargs(self._template_kwargs),
        )

    def generate(self, messages: Sequence[Message], decoding: Decoding) -> GenerationResult:
        self._require_loaded()
        torch = self._torch

        prompt_text = self.render(messages)
        encoded = self._tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.to(self._device) for key, value in encoded.items()}

        torch.manual_seed(decoding.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(decoding.seed)

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": decoding.max_new_tokens,
            "do_sample": decoding.temperature > 0,
            "temperature": decoding.temperature,
            "top_p": decoding.top_p,
            "top_k": decoding.top_k,
            "repetition_penalty": decoding.repetition_penalty,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if decoding.stop:
            generate_kwargs["stop_strings"] = list(decoding.stop)
            generate_kwargs["tokenizer"] = self._tokenizer

        with torch.inference_mode():
            output = self._model.generate(**inputs, **generate_kwargs)

        prompt_tokens = int(inputs["input_ids"].shape[-1])
        new_ids = output[0][prompt_tokens:]
        n_new_tokens = int(new_ids.shape[-1])
        text = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        finish_reason = self._finish_reason(new_ids, decoding)

        return GenerationResult(
            text=text,
            finish_reason=finish_reason,
            prompt_text=prompt_text,
            n_prompt_tokens=prompt_tokens,
            n_new_tokens=n_new_tokens,
        )

    def metadata(self) -> Mapping[str, Any]:
        self._require_loaded()
        torch = self._torch
        metadata: dict[str, Any] = {
            "backend_version": BACKEND_VERSION,
            "model_class": self._model_class,
            "torch": torch.__version__,
            "transformers": self._transformers.__version__,
            "dtype": self._dtype,
            "device": self._device,
            "revision": self._revision,
            "revision_resolved": self._resolved_revision,
        }
        if str(self._device).startswith("cuda") and torch.cuda.is_available():
            metadata["cuda"] = torch.version.cuda
            metadata["device_name"] = torch.cuda.get_device_name(self._device)
            metadata["capability"] = list(torch.cuda.get_device_capability(self._device))
        return metadata

    # --- interni ---------------------------------------------------------
    def _finish_reason(self, new_ids: Any, decoding: Decoding) -> str:
        if int(new_ids.shape[-1]) < decoding.max_new_tokens:
            return "stop"
        eos = self._tokenizer.eos_token_id
        if eos is not None and int(new_ids[-1].item()) == int(eos):
            return "stop"
        return "length"

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise BackendError("il backend hf non è caricato: chiama load() prima di usarlo")


def _assert_template_supports(template: str, kwargs: Mapping[str, Any]) -> None:
    """Ogni kwarg dichiarato deve comparire nel sorgente del template.

    Jinja ignora le variabili che non usa: senza questo controllo un
    ``enable_thinking=False`` su un template che non lo conosce verrebbe
    registrato nel config e non applicato.
    """
    if not kwargs:
        return
    missing = [key for key in kwargs if not _mentions(template, key)]
    if missing:
        raise BackendError(
            f"il chat template non usa i kwarg dichiarati {missing}: "
            "il modello non li applicherebbe, quindi il run misurerebbe un'altra cosa"
        )


def _mentions(template: str, name: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", template) is not None


def _materialize_template_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Trasforma la data ISO di ``strftime_now`` nella callable che Jinja chiama."""
    materialized = dict(kwargs)
    frozen = materialized.get("strftime_now")
    if isinstance(frozen, str):
        materialized["strftime_now"] = _frozen_now(frozen)
    return materialized


def _frozen_now(iso_date: str) -> Any:
    """Data congelata e indipendente dal locale (la usa il template di SmolLM3)."""
    try:
        day = date.fromisoformat(iso_date)
    except ValueError as exc:
        raise BackendError(f"data congelata non valida: {iso_date!r}") from exc

    def now(fmt: str) -> str:
        if fmt != _FROZEN_DATE_FORMAT:
            raise BackendError(
                f"formato data non supportato: {fmt!r} "
                f"(il backend hf gestisce solo {_FROZEN_DATE_FORMAT!r})"
            )
        return f"{day.day:02d} {_MONTHS[day.month - 1]} {day.year}"

    return now


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - dipende dall'ambiente
        raise BackendError("il backend hf richiede l'extra gpu: uv sync --extra gpu") from exc
    return torch


def _import_transformers() -> Any:
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - dipende dall'ambiente
        raise BackendError("il backend hf richiede l'extra gpu: uv sync --extra gpu") from exc
    return transformers


register_backend(BACKEND_NAME, HfBackend)
