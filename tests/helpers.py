"""Helper condivisi dai test.

Non contiene funzioni ``test_``: non è un modulo di test, è il posto dove sta la
richiesta di run standard, così che i test del runner e quelli del report
esercitino lo stesso scenario.
"""

from pathlib import Path

from larp_ai.decoding import Decoding
from larp_ai.eval.runner import RunRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE = REPO_ROOT / "evals" / "prompts" / "smoke"


def make_request(tmp_path: Path, **overrides) -> RunRequest:
    """Richiesta dummy standard: soli prompt pubblici, un campione per prompt."""
    kwargs = {
        "model_ref": "dummy/tiny-v0",
        "backend": "dummy",
        "prompts_dir": SMOKE,
        "out_dir": tmp_path / "out",
        "decoding": Decoding(),
        "seed": 42,
        "samples": 1,
    }
    kwargs.update(overrides)
    return RunRequest(**kwargs)
