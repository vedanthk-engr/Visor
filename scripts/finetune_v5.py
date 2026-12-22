"""Stage 9: fine-tuning experiments of the v5 world model, chosen by closed-loop success (never by prediction error).

    .venv_gpu/Scripts/python scripts/finetune_v5.py --train [--only NAME ...]     # GPU, candidates -> checkpoints/v5/cand/
    .venv/Scripts/python     scripts/finetune_v5.py --validate [--only NAME ...]  # validation scenes only, both modes

Every candidate starts from the deployed model (6806a361, trained in v3) unless noted, and differs in one thing:
  low_lr       learning rate 3e-4 on v4 on-policy branching data of both modes + the v3 data
  decision     low_lr + decision-focused loss: samples of close decisions count 3x, and the scorer's own quantities
               (cube-to-bin distance of the cubes that move, held, events) get an extra loss term
  ranking      low_lr + ranking loss: within one state, predicted progress must order the actions like the true outcome
  refresh      only the ensemble member with the worst validation loss is trained again from scratch, 4 members stay
  per_mode     low_lr, but one model per camera mode, trained on that mode's perceived states only
  shared_drop  one 57-input model for both modes; wrist inputs are blanked for half of the samples (modality dropout);
               starts from v4's 57-input candidate r0w because the deployed model has no wrist inputs

Selection, per mode, against the deployed model on the same scenes: official + dist + wrist + hard (134 episodes).
More scenes sorted completely, and no category more than one scene worse. Equal scenes: less contact, not over 3 % slower.
A winner must win again on fresh confirmation scenes before it is taken over. Table: results/v5/finetune.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
CAND, MODES = ROOT / "checkpoints/v5/cand", ("overhead_wrist", "overhead_only")
BASE = ROOT / "checkpoints/frozen/v4/overhead_only/visor_wm.pt"
R0 = {m: f"data/v4/{m}/r0" for m in MODES}
NAMES = ["low_lr", "decision", "ranking", "refresh", "per_mode", "shared_drop"]
CSV = ROOT / "results/v5/finetune.csv"
SETS = ["official", "dist", "wrist", "hard"]


# ---------------------------------------------------------------------- training (GPU environment)
def t_progress(S, uns):
    """visor.planning.scorer.progress in torch; ``uns`` (N,3) = cubes unsorted now."""
    import torch
    from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM
    from visor.planning import scorer as sc
    N = len(S)
    c = S[:, ROBOT_DIM:ROBOT_DIM + 21].view(N, 3, CUBE_DIM)
    b = S[:, ROBOT_DIM + 21:STATE_DIM].view(N, 3, 2)
    h, k = c[..., 3].clamp(0, 1), c[..., 4].clamp(0, 1)
    D = (c[..., :2] - b).norm(dim=-1)
    k = k * ((sc.BIN_GATE[1] - D) / (sc.BIN_GATE[1] - sc.BIN_GATE[0])).clamp(0, 1)
    p = (sc.SORT * k - sc.DIST * (1 - k) * D + sc.HOLD * h * (1 - k)).sum(1)
    dg = (c[..., :3] - S[:, None, 6:9]).norm(dim=-1).masked_fill(~uns, 1e3).min(1).values
    return p - torch.where(uns.any(1), sc.REACH * (1 - h.max(1).values) * dg, torch.zeros_like(p))


def fine_tune(D: dict, mcfg: dict, init, style: str = "", minutes: float = 0.8, lr: float = 3e-4, drop: float = 0.0, seed: int = 0):
    import torch
    from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM, extra_feats
    from visor.models.ensemble import WorldModelEnsemble, build_model
    from visor.train.train_v3 import _val, loss_fn, noisy_truth, targets
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, st = D["train"], {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=dev) for k, v in init.norm.stats.items()}
    T = lambda d: {k: torch.as_tensor(d[k], dtype=torch.float32, device=dev) for k in ("X", "Xg", "A", "Y8", "Y16", "E")}
    Tr, Va = T(tr), T(D["val"])
    perc = extra_feats(mcfg)
    dim, N, bs, ew = STATE_DIM + 3 * perc, len(tr["X"]), 2048, 0.5
    pw = list(init.info["event_pos_weight"])            # unchanged: the loaded model undoes exactly this weighting
    pos_w = torch.as_tensor(pw, dtype=torch.float32, device=dev)
    cu = lambda S: S[:, ROBOT_DIM:ROBOT_DIM + 21].view(len(S), 3, CUBE_DIM)
    uns = cu(Tr["Xg"])[..., 4] < 0.5
    true_p = t_progress(Tr["Y16"], uns)
    # samples sorted by decision, so a batch of whole decisions is a set of index ranges
    order = np.argsort(tr["g"], kind="stable")
    cut = np.flatnonzero(np.diff(tr["g"][order])) + 1
    start, stop = np.r_[0, cut], np.r_[cut, N]
    tp = true_p.cpu().numpy()[order]
    srt = [np.sort(tp[a:b])[::-1] for a, b in zip(start, stop)]
    spread = np.array([s[0] - s[-1] if len(s) > 1 else 0.0 for s in srt])
    gap = np.array([s[0] - s[1] if len(s) > 1 else 9.0 for s in srt])
    w = np.ones(N, np.float32)
    if style == "decision":
        close = (spread > 0.05) & (gap < 0.05)          # a real choice, and the two best actions are nearly equal
        for a, b in zip(start[close], stop[close]):
            w[order[a:b]] = 3.0
        w /= w.mean()
    W = torch.as_tensor(w, device=dev)
    groups = [torch.as_tensor(order[a:b], device=dev) for a, b, s in zip(start, stop, spread) if s > 0.05]
    nets, info, t_all = [], [], time.time()
    for k, m0 in enumerate(init.members):
        torch.manual_seed(seed + 100 * k)
        gen = torch.Generator(device=dev).manual_seed(seed + k)
        rng = np.random.default_rng(seed + k)
        net = build_model(init.kind, mcfg).to(dev)
        net.load_state_dict(m0.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        ema = {n: p.detach().clone() for n, p in net.state_dict().items()}
        best, t0, bad, ep, v0 = (_val(net, Va, st, pos_w, ew, dim), {n: p.cpu().clone() for n, p in ema.items()}, -1), time.time(), 0, 0, None
        v0 = best[0]
        while bad < 6 and time.time() - t0 < 60 * minutes:
            net.train()
            for q in opt.param_groups:
                q["lr"] = 1e-5 + lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - t0) / 60 / minutes)))
            perm = torch.randint(0, N, (N,), generator=gen, device=dev)
            for i in range(math.ceil(N / bs)):
                b = perm[i * bs:(i + 1) * bs]
                x = Tr["X"][b][:, :dim] if i % 2 else noisy_truth(Tr["Xg"][b], gen, 0.002, perc)
                if drop and dim > 42:
                    x = x.clone()
                    off = torch.rand(len(x), generator=gen, device=dev) < drop
                    x[off, 42:54], x[off, 54:57] = 0.0, 0.2       # what fit_dim fills in without a wrist camera
                f = lambda z, a: net(z, (z[:, :STATE_DIM] - st["s_mean"]) / st["s_std"], (a - st["a_mean"]) / st["a_std"])
                out = f(x, Tr["A"][b])
                loss = loss_fn(out, targets(x, Tr["Y8"][b], Tr["Y16"][b], st), Tr["E"][b], pos_w, ew, W[b] if style == "decision" else None)
                if style == "decision":
                    pc = cu(x)[..., :3] + out["cube_d16"] * st["d_cube_std"]
                    bins = Tr["Xg"][b][:, ROBOT_DIM + 21:STATE_DIM].view(-1, 3, 2)
                    d = lambda c: (c[..., :2] - bins).norm(dim=-1)
                    yc = cu(Tr["Y16"][b])
                    moved = (yc[..., :3] - cu(Tr["Xg"][b])[..., :3]).norm(dim=-1) > 0.005
                    held = torch.nn.functional.binary_cross_entropy_with_logits(out["held16"], yc[..., 3], reduction="none").mean(1)
                    loss = loss + ((10.0 * (d(pc) - d(yc)).abs() * moved).sum(1) * W[b]).mean() + 0.3 * (held * W[b]).mean()
                if style == "ranking" and i % 2:
                    pick = [groups[j] for j in rng.integers(0, len(groups), 64)]
                    j = torch.cat(pick)
                    gi = torch.repeat_interleave(torch.arange(64, device=dev), torch.tensor([len(p) for p in pick], device=dev))
                    xr = Tr["X"][j][:, :dim]
                    o = f(xr, Tr["A"][j])
                    S = xr[:, :STATE_DIM].clone()
                    c = S[:, ROBOT_DIM:ROBOT_DIM + 21].view(-1, 3, CUBE_DIM)
                    c2 = torch.cat([c[..., :3] + o["cube_d16"] * st["d_cube_std"], o["held16"].sigmoid()[..., None], o["corr16"].sigmoid()[..., None], c[..., 5:]], -1)
                    S = torch.cat([xr[:, :ROBOT_DIM] + o["robot_d16"] * st["d_robot_std"], c2.flatten(1), xr[:, ROBOT_DIM + 21:STATE_DIM]], 1)
                    pp, tt = t_progress(S, uns[j]), true_p[j]
                    same = gi[:, None] == gi[None]
                    dt = tt[:, None] - tt[None]
                    use = same & (dt > 0.03)
                    loss = loss + 0.3 * torch.nn.functional.softplus(-(pp[:, None] - pp[None])[use] / 0.05).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for n, p in net.state_dict().items():
                        ema[n].lerp_(p, 0.005) if p.dtype.is_floating_point else ema[n].copy_(p)
            live = {n: p.detach().clone() for n, p in net.state_dict().items()}
            net.load_state_dict(ema)
            v = _val(net, Va, st, pos_w, ew, dim)
            best, bad = ((v, {n: p.cpu().clone() for n, p in ema.items()}, ep), 0) if v < best[0] - 1e-4 else (best, bad + 1)
            net.load_state_dict(live)
            ep += 1
        net = build_model(init.kind, mcfg)
        net.load_state_dict(best[1])
        nets.append(net.eval())
        info.append(dict(val_before=v0, best_val=best[0], best_epoch=best[2], epochs=ep, seconds=time.time() - t0))
        print(f"   member {k}: val {v0:.4f} -> {best[0]:.4f} (epoch {best[2]}/{ep}, {time.time() - t0:.0f} s)", flush=True)
    return WorldModelEnsemble(init.kind, mcfg, init.norm, nets, dict(members=info, train_seconds=time.time() - t_all, n_train=N, style=style, event_pos_weight=pw))


def train_all(only: list[str]) -> None:
    from visor.models.ensemble import WorldModelEnsemble
    from visor.train.train_v3 import evaluate, load_branch, train
    CAND.mkdir(parents=True, exist_ok=True)
    base = WorldModelEnsemble.load(str(BASE))
    v3 = [f"data/v3/{d}" for d in ("branch_r0", "branch_r1")]

    def cat(*P):                                     # joins data sets; decision numbers stay unique
        out = {}
        for s in P[0]:
            off = np.cumsum([0] + [int(q[s]["g"].max()) + 1 for q in P[:-1]])
            out[s] = {k: np.concatenate([p[s][k] + o if k == "g" else p[s][k] for p, o in zip(P, off)]) for k in P[0][s]}
        return out
    d4 = {m: load_branch([R0[m]], dim=42) for m in MODES}
    old = load_branch(v3, dim=42)
    both = cat(d4["overhead_wrist"], d4["overhead_only"])
    withold = dict(both, train=cat(dict(train=both["train"]), dict(train=old["train"]))["train"])
    tests = {m: d4[m]["test"] for m in MODES}
    res = {}
    f = ROOT / "results/v5/finetune_offline.json"
    if f.exists():
        res = json.loads(f.read_text())

    def done(name, ens, modes=MODES, T=tests):
        ens.save(str(CAND / f"{name}.pt"))
        ens = WorldModelEnsemble.load(str(CAND / f"{name}.pt"))
        res[name] = dict(checkpoint=ens.checkpoint_id, seconds=round(ens.info.get("train_seconds", 0)), test={m: evaluate(ens, T[m], {}) for m in modes})
        for m in modes:
            r = res[name]["test"][m]
            print(f"[{name}] {m}: H16 {r['H16']['moving_mm']:.1f} mm, picks best {r['ranking']['picks_best']:.3f}, regret {r['ranking']['regret']:.4f}, "
                  f"collision auroc {r['auroc']['collision']:.3f}", flush=True)
        f.write_text(json.dumps(res, indent=1))
    if "deployed" not in res:
        res["deployed"] = dict(checkpoint=base.checkpoint_id, test={m: evaluate(base, tests[m], {}) for m in MODES})
    for n in only:
        print(f"== {n}", flush=True)
        if n in ("low_lr", "decision", "ranking"):
            done(n, fine_tune(withold, base.mcfg, base, "" if n == "low_lr" else n))
        elif n == "refresh":
            import torch
            from visor.data.dataset import STATE_DIM
            from visor.train.train_v3 import _val
            st = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in base.norm.stats.items()}
            V = {k: torch.as_tensor(both["val"][k], dtype=torch.float32) for k in ("X", "Xg", "A", "Y8", "Y16", "E")}
            vl = [_val(m, V, st, torch.ones(4), 0.5, 42) for m in base.members]
            k = int(np.argmax(vl))
            print("   member losses", np.round(vl, 4), "-> new member", k, flush=True)
            new = train(base.kind, base.mcfg, withold, 1, 4.0, init=None, seed0=77)
            # the ensemble has one normalizer: retrain with the deployed one by starting from it
            one = WorldModelEnsemble(base.kind, base.mcfg, base.norm, [new.members[0]], dict(event_pos_weight=base.info["event_pos_weight"]))
            tuned = fine_tune(withold, base.mcfg, one, "", 2.5, 1e-3, seed=78)
            done(n, WorldModelEnsemble(base.kind, base.mcfg, base.norm, [tuned.members[0] if i == k else m for i, m in enumerate(base.members)],
                                       dict(replaced=k, member_val=vl, event_pos_weight=base.info["event_pos_weight"], train_seconds=new.info["train_seconds"] + tuned.info["train_seconds"])))
        elif n == "per_mode":
            for m in MODES:
                D = dict(d4[m], train=cat(dict(train=d4[m]["train"]), dict(train=old["train"]))["train"])
                done(f"{n}_{m}", fine_tune(D, base.mcfg, base), (m,))
        elif n == "shared_drop":
            w57 = {m: load_branch([R0[m]], dim=57) for m in MODES}
            b0 = WorldModelEnsemble.load(str(ROOT / "checkpoints/v4/cand/overhead_wrist_r0w.pt"))
            done(n, fine_tune(cat(w57["overhead_wrist"], w57["overhead_only"]), b0.mcfg, b0, drop=0.5), T={m: w57[m]["test"] for m in MODES})


# ---------------------------------------------------------------------- closed-loop selection (MuJoCo environment)
def tally(R: list[dict]) -> dict:
    cats: dict = {}
    for r in R:
        k = r.get("disturb") or r["condition"]
        cats[f"{r['set']}:{k}"] = cats.get(f"{r['set']}:{k}", 0) + bool(r["success"])
    lat = [r["latency_mean_ms"] for r in R]
    return dict(n=len(R), success=sum(bool(r["success"]) for r in R), cubes=sum(int(r["cubes_correct"]) for r in R), collision_steps=sum(int(r["collision_steps"]) for r in R),
                time_s=round(float(np.mean([r["sim_time_s"] for r in R])), 2), latency_ms=round(float(np.mean(lat)), 1), cats=cats,
                sets={s: sum(bool(r["success"]) for r in R if r["set"] == s) for s in SETS})


def verdict(new: dict, old: dict) -> tuple[bool, str]:
    d = {k: new["cats"].get(k, 0) - v for k, v in old["cats"].items()}
    w = min(d, key=d.get)
    if d[w] < -1:
        return False, f"{w} lost {-d[w]} scenes"
    if new["success"] != old["success"]:
        return new["success"] > old["success"], f"{new['success']} vs {old['success']} scenes"
    ok = new["collision_steps"] < old["collision_steps"] and new["time_s"] <= 1.03 * old["time_s"]
    return ok, f"equal scenes; contact {new['collision_steps']} vs {old['collision_steps']}, {new['time_s']} vs {old['time_s']} s"


def closed_loop(tag: str, mode: str, pack: str, workers: int) -> dict:
    from validate_v5 import OUT, validate
    from visor.modes import apply_mode
    from visor.paths import load_config
    f = OUT / f"{tag}.json"
    for w in (workers, max(1, workers // 2), 1):           # a scene lost to missing memory is repeated, never counted
        if f.exists() and not any(re.search(r"Memory|memory|bad_alloc", str(r.get("error") or "")) for r in json.loads(f.read_text())["rows"]):
            break
        validate(tag, SETS, ["full"], apply_mode(load_config(ROOT / "config.yaml"), mode), pack, None, w)
    return tally([r for r in json.loads(f.read_text())["rows"] if r["arm"] == "full"])


def validate_all(only: list[str], workers: int) -> None:
    from visor.modes import load_pack, write_manifest
    offline = json.loads((ROOT / "results/v5/finetune_offline.json").read_text())
    rows = []
    for m in MODES:
        old = closed_loop(f"ft_deployed_{m}", m, "working", workers)
        rows.append(dict(mode=m, name="deployed", accepted="", reason="reference", **old, test_H16_mm=round(offline["deployed"]["test"][m]["H16"]["moving_mm"], 1),
                         test_picks_best=round(offline["deployed"]["test"][m]["ranking"]["picks_best"], 3)))
        for n in only:
            c = CAND / (f"{n}_{m}.pt" if n == "per_mode" else f"{n}.pt")
            trial = ROOT / "checkpoints/v5/trial" / n / m
            if not (trial / "manifest.json").exists():
                shutil.rmtree(trial, ignore_errors=True)
                shutil.copytree(ROOT / "checkpoints/v5" / m, trial)
                shutil.copyfile(c, trial / "visor_wm.pt")
                subprocess.run([sys.executable, "-W", "ignore", "scripts/calibrate_v4.py", "--ckpt", str(c), "--out", str(trial), "--dirs", R0[m]], check=True,
                               cwd=ROOT, stdout=subprocess.DEVNULL)
                write_manifest(trial, m, {}, f"Stage 9 candidate {n}")
            load_pack(trial, m)
            new = closed_loop(f"ft_{n}_{m}", m, str(trial), workers)
            ok, why = verdict(new, old)
            t = offline[c.stem]["test"][m]
            rows.append(dict(mode=m, name=n, accepted="to confirm" if ok else "no", reason=why, **new, test_H16_mm=round(t["H16"]["moving_mm"], 1),
                             test_picks_best=round(t["ranking"]["picks_best"], 3)))
            print(f"=== {m} {n}: {new['success']}/{new['n']} (deployed {old['success']}), contact {new['collision_steps']} ({old['collision_steps']}) -> {rows[-1]['accepted']}: {why}", flush=True)
    keys = ["mode", "name", "n", "success", "cubes", *SETS, "collision_steps", "time_s", "latency_ms", "test_H16_mm", "test_picks_best", "accepted", "reason"]
    with open(CSV, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, **r["sets"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--only", nargs="+", default=NAMES, choices=NAMES)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    if a.train:
        train_all(a.only)
    if a.validate:
        validate_all(a.only, a.workers)


if __name__ == "__main__":
    main()
