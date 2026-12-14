"""Upgrade B: train the value head on the world-model data index. python scripts/train_value.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.models.value_head import train_value  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    P = paths(cfg)
    vh = train_value(json.load(open(P["data"] / "index.json")))
    vh.save(P["checkpoints"] / "value.pt")
    (P["results"] / "value_head_eval.json").write_text(json.dumps(vh.info, indent=1))
    print(vh.info)
