"""Upgrade A: train the proprioceptive touch classifier and write its confusion matrix.

Usage: python scripts/train_touch.py [--index data/v2/index.json] [--out checkpoints/v2/touch.pt]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.perception.touch import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/v2/index.json")
    ap.add_argument("--out", default="checkpoints/v2/touch.pt")
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    index = json.loads(Path(a.index).read_text())
    res = train(index, a.out, a.epochs)
    Path("results/v2").mkdir(parents=True, exist_ok=True)
    Path("results/v2/touch_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "test"}, indent=1))


if __name__ == "__main__":
    main()
