"""Controlla che un merged non abbia tensori azzerati o non finiti."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    args = parser.parse_args()
    merged = Path(args.model_dir)
    paths = sorted(merged.glob("*.safetensors"))
    if not paths:
        raise SystemExit(f"nessun safetensors in {merged}")
    total = 0
    zeroed: list[str] = []
    bad: list[str] = []
    for path in paths:
        with safe_open(str(path), framework="pt") as handle:
            for key in sorted(handle.keys()):
                tensor = handle.get_tensor(key)
                total += 1
                if not tensor.is_floating_point():
                    continue
                if float(tensor.abs().max()) == 0:
                    zeroed.append(key)
                if not torch.isfinite(tensor).all():
                    bad.append(key)
    print(f"shard: {len(paths)}, tensori: {total}, azzerati: {len(zeroed)}, non finiti: {len(bad)}")
    if zeroed:
        print("esempi azzerati:", zeroed[:3])
        raise SystemExit(1)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
