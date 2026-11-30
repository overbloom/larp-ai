"""Entry point: `python -m larp_ai chat` e `python -m larp_ai guard "testo"`."""

from __future__ import annotations

import sys

from larp_ai.chat import main as chat_main
from larp_ai.guard import match_theme, screen

USAGE = 'uso: python -m larp_ai chat [--model ...]\n     python -m larp_ai guard "testo"'


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        return 0

    command, rest = argv[0], argv[1:]
    if command == "chat":
        return chat_main(rest)
    if command == "guard":
        text = " ".join(rest)
        print(match_theme(text) or "nessun tema")
        print(screen(text) or "")
        return 0

    print(f"comando sconosciuto: {command}\n{USAGE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
