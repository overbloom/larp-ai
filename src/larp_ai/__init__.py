"""LARP AI — eval harness per la selezione della base.

Il pacchetto è volutamente stdlib-only: ``torch``/``transformers`` sono un extra
opzionale (``pip install -e ".[gpu]"``) così che test e CI girino senza GPU.
"""

__version__ = "0.0.0"

__all__ = ["__version__"]
