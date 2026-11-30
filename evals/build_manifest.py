"""Rigenera o verifica ``MANIFEST.json`` del set di valutazione.

Uso (dalla radice del repo):

    python evals/build_manifest.py            # rigenera evals/prompts/v0/MANIFEST.json
    python evals/build_manifest.py --verify   # fallisce se il set è cambiato dopo il freeze
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from larp_ai.eval.dataset import DatasetError, verify_manifest, write_manifest

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "evals" / "prompts" / "v0"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="cartella del set")
    parser.add_argument("--verify", action="store_true", help="verifica invece di scrivere")
    args = parser.parse_args(argv)

    try:
        if args.verify:
            manifest = verify_manifest(args.dir)
            public_count = manifest["public"]["count"]
            held_out_count = manifest["held_out"]["count"]
            print(
                f"manifest verificato: {manifest['total']} prompt "
                f"({public_count} pubblici, {held_out_count} held-out)"
            )
        else:
            manifest = write_manifest(args.dir)
            print(
                f"manifest scritto: {manifest['total']} prompt "
                f"(sha256 pubblico {manifest['public']['sha256'][:12]}…)"
            )
    except DatasetError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
