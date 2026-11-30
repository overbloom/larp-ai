"""Backend disponibili.

Importare questo pacchetto registra tutti i backend noti: ``base`` fornisce il
contratto e il registro, i moduli dei singoli backend si registrano da soli.
"""

from __future__ import annotations

from larp_ai.backends.base import (
    Backend,
    BackendError,
    GenerationResult,
    available_backends,
    get_backend,
    register_backend,
)
from larp_ai.backends.dummy import DummyBackend
from larp_ai.backends.hf import HfBackend

__all__ = [
    "Backend",
    "BackendError",
    "DummyBackend",
    "GenerationResult",
    "HfBackend",
    "available_backends",
    "get_backend",
    "register_backend",
]
