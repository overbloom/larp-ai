"""Calibrazione del judge P1: accordo fra due giudici sugli stessi esempi (§4.2).

Legge due file di verdetti prodotti da ``evals/judge_dataset.py --verdicts`` e
calcola:

- α di Krippendorff ordinale per ciascuno dei 5 assi;
- α nominale sulla decisione binaria accetta/scarta;
- il verdetto con la soglia della spec: α < 0,60 → rubrica del judge da
  riscrivere.

Lo script non giudica niente e non tocca i giudizi: se un esempio manca in uno
dei due file, la copertura è incompleta e il verdetto lo dichiara.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from larp_ai.dataset_judge import JUDGE_AXES
from larp_ai.stats import krippendorff_alpha

ALPHA_THRESHOLD = 0.60


def load_verdicts(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    verdicts: dict[tuple[str, int], dict[str, Any]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["conversation_id"], row["turn_idx"])
        if key in verdicts:
            raise ValueError(f"{path}:{number}: verdetto duplicato per {key}")
        verdicts[key] = row
    return verdicts


def agreement(
    left: dict[tuple[str, int], dict[str, Any]],
    right: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    if not left or not right:
        raise ValueError("uno dei file dei verdetti è vuoto")
    judges = sorted({row["judge"] for row in (*left.values(), *right.values())})
    if len(judges) != 2:
        raise ValueError(f"servono due giudici distinti, trovati: {judges}")
    left_judge = left[sorted(left)[0]]["judge"]
    right_judge = right[sorted(right)[0]]["judge"]

    shared = sorted(set(left) & set(right))
    axes: dict[str, float | None] = {}
    for axis in JUDGE_AXES:
        units = [[left[key]["scores"][axis], right[key]["scores"][axis]] for key in shared]
        axes[axis] = krippendorff_alpha(units, level="ordinal") if units else None

    decisions = [
        [1 if left[key]["accepted"] else 0, 1 if right[key]["accepted"] else 0] for key in shared
    ]
    decision_alpha = krippendorff_alpha(decisions, level="nominal") if decisions else None

    usable = {axis: value for axis, value in axes.items() if value is not None}
    worst_axis = min(usable, key=usable.__getitem__) if usable else None
    worst = usable[worst_axis] if worst_axis else None

    verdict = "incomplete"
    missing = {
        left_judge: sorted(set(right) - set(left)),
        right_judge: sorted(set(left) - set(right)),
    }
    if worst is not None and not any(missing.values()):
        verdict = "proceed" if worst >= ALPHA_THRESHOLD else "rewrite"

    return {
        "judges": judges,
        "examples": len(shared),
        "missing": missing,
        "axes_alpha": axes,
        "decision_alpha": decision_alpha,
        "worst_axis": worst_axis,
        "worst_alpha": worst,
        "threshold": ALPHA_THRESHOLD,
        "verdict": verdict,
    }


def _fmt(value: float | None) -> str:
    return "n/d" if value is None else f"{value:.3f}"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        report = agreement(load_verdicts(args.left), load_verdicts(args.right))
    except (OSError, ValueError, KeyError) as exc:
        print(f"calibrazione non calcolabile: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"giudici: {', '.join(report['judges'])}")
    print(f"esempi condivisi: {report['examples']}")
    for axis in JUDGE_AXES:
        print(f"  {axis}: {_fmt(report['axes_alpha'][axis])}")
    print(f"decisione (nominale): {_fmt(report['decision_alpha'])}")
    print(f"asse peggiore: {report['worst_axis']} ({_fmt(report['worst_alpha'])})")
    print(f"esito: {report['verdict']} (soglia {report['threshold']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
