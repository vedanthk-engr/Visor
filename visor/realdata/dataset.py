"""Real-episode dataset folder: episodes, labels, operator confirmations, splits and the dataset card.

    data/real/<camera_mode>/ep_0000.npz ...      (Mock rehearsal: data/real_mock/<camera_mode>/)
    data/real/<camera_mode>/dataset.json         index: one entry per episode + summary

Split policy: by scene configuration. Every episode is one scene configuration (layout seed + condition + base pose);
configurations are ranked by a hash of their id and every 20 consecutive ranks give 14 train / 3 validation / 3 test,
so even 20 episodes fill all three splits and an episode never straddles two. Discarded episodes keep their entry
(``discarded: true``) and are never used.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def split_of_config(config_id: str) -> str:
    h = int(hashlib.sha1(config_id.encode()).hexdigest(), 16)
    r = h % 20
    return "test" if r < 3 else "val" if r < 6 else "train"


class RealDataset:
    def __init__(self, root: str | Path, camera_mode: str = "", backend: str = "real"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "dataset.json"
        if self.index_path.exists():
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        else:
            self.index = dict(camera_mode=camera_mode, backend=backend, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                              split_policy="by scene configuration, 14/3/3 per 20 (hash rank)", episodes=[], summary={})

    # ------------------------------------------------------------------ episodes
    def next_index(self) -> int:
        return len(self.index["episodes"])

    def add(self, arr: dict, meta: dict, labels: dict) -> dict:
        k = self.next_index()
        f = self.root / f"ep_{k:04d}.npz"
        meta = dict(meta, labels=labels, split=split_of_config(meta["scene_config_id"]), confirmed=False, discarded=False,
                    file=f.name, recorded=time.strftime("%Y-%m-%d %H:%M:%S"))
        tmp = self.root / f"ep_{k:04d}.tmp.npz"
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arr)
        os.replace(tmp, f)
        self.index["episodes"].append(meta)
        self.save()
        return meta

    def confirm(self, k: int, n_sorted: int | None = None, discard: bool = False, corrections: dict | None = None,
                by: str = "operator", seconds: float | None = None) -> dict:
        e = self.index["episodes"][k]
        if n_sorted is not None and n_sorted != e["labels"]["n_sorted"]:
            e.setdefault("corrections", []).append(dict(field="n_sorted", auto=e["labels"]["n_sorted"], operator=n_sorted))
            e["labels"]["n_sorted"], e["labels"]["success"] = int(n_sorted), int(n_sorted) == 3
        for key, v in (corrections or {}).items():
            e.setdefault("corrections", []).append(dict(field=key, auto=e["labels"]["counts"].get(key), operator=v))
            e["labels"]["counts"][key] = v
        e["confirmed"], e["discarded"], e["confirmed_by"] = True, bool(discard), by
        if seconds is not None:
            e["confirm_seconds"] = round(float(seconds), 2)
        self.save()
        return e

    def usable(self, split: str | None = None) -> list[dict]:
        return [e for e in self.index["episodes"] if not e.get("discarded") and (split is None or e["split"] == split)]

    def files(self, split: str) -> list[Path]:
        return [self.root / e["file"] for e in self.usable(split)]

    # ------------------------------------------------------------------ summary + card
    def summarize(self) -> dict:
        E = self.usable()
        c = lambda k: sum(int(e["labels"]["counts"].get(k, 0)) for e in E)
        conds: dict = {}
        for e in E:
            conds[e.get("condition", "standard")] = conds.get(e.get("condition", "standard"), 0) + 1
        s = dict(episodes=len(E), confirmed=sum(e["confirmed"] for e in E), discarded=sum(bool(e.get("discarded")) for e in self.index["episodes"]),
                 train=len(self.usable("train")), val=len(self.usable("val")), test=len(self.usable("test")),
                 grasp_ok=c("grasp_ok"), grasp_fail=c("grasp_fail"), place_ok=c("place_ok"), place_fail=c("place_fail"),
                 recovery=c("recovery"), contact=c("contact_steps"), success=sum(bool(e["labels"]["success"]) for e in E),
                 injected=sum(int(sum((e.get("injected") or {}).values())) for e in E), conditions=conds,
                 corrected=sum(bool(e.get("corrections")) for e in E),
                 confirm_seconds_mean=round(float(np.mean([e["confirm_seconds"] for e in E if "confirm_seconds" in e])), 2)
                 if any("confirm_seconds" in e for e in E) else None)
        self.index["summary"] = s
        return s

    def save(self) -> None:
        self.summarize()
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.index, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.index_path)
        try:                                       # keep the dataset card current (never fail a collection over it)
            import sys
            root = Path(__file__).resolve().parents[2]
            sys.path.insert(0, str(root / "scripts"))
            from make_cards import write_dataset_card
            write_dataset_card()
        except Exception:
            pass
