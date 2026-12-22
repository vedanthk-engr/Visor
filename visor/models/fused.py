"""Fused ensemble for fast inference (v3): the M members' weights are stacked and run as ONE batched network, including
normalisation, decoding to physical state, event-probability calibration and the ensemble mean / disagreement.

``FusedNet`` is a plain torch module (no python loop over members); ``FusedEnsemble`` exports it to ONNX Runtime
(single thread, dynamic batch) and is a drop-in replacement for ``WorldModelEnsemble.predict``. If ONNX is not
available the torch module is used. Parity with the member-by-member code is tested to 1e-4 (tests/test_v3_fast.py).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM, extra_feats
from visor.models.ensemble import fit_dim


class FusedNet(torch.nn.Module):
    def __init__(self, ens):
        super().__init__()
        self.kind, self.M = ens.kind, len(ens.members)
        sds = [m.state_dict() for m in ens.members]
        self.names = {}
        for k in sds[0]:
            n = k.replace(".", "__")
            self.register_buffer(n, torch.stack([s[k] for s in sds]).float())
        for k, v in ens.t.items():
            self.register_buffer("st_" + k, v.float())
        self.register_buffer("shift", ens.logit_shift.float())
        self.perc, self.dim = extra_feats(ens.mcfg), ens.dim
        self.heads, self.layers = ens.mcfg.get("oc_heads", 4), ens.mcfg.get("oc_layers", 2)

    # ---- member-batched layers; x: (M, N, d) or (M, N*T, d)
    def lin(self, name, x):
        return torch.baddbmm(getattr(self, name + "__bias")[:, None], x, getattr(self, name + "__weight").transpose(1, 2))

    def ln(self, name, x):
        mu = x.mean(-1, keepdim=True)
        var = ((x - mu) ** 2).mean(-1, keepdim=True)
        return (x - mu) / torch.sqrt(var + 1e-5) * getattr(self, name + "__weight")[:, None] \
            + getattr(self, name + "__bias")[:, None]

    def mlp(self, name, x):
        return self.lin(name + "__2", F.silu(self.lin(name + "__0", x)))

    def attn(self, name, x, T):
        M, d = self.M, x.shape[-1]
        hd = d // self.heads
        W, b = getattr(self, name + "__in_proj_weight"), getattr(self, name + "__in_proj_bias")
        qkv = torch.baddbmm(b[:, None], x, W.transpose(1, 2))                       # (M, N*T, 3d)
        qkv = qkv.reshape(M, -1, T, 3, self.heads, hd).permute(3, 0, 1, 4, 2, 5)     # (3, M, N, h, T, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = torch.softmax(q @ k.transpose(-1, -2) * (hd ** -0.5), -1)
        y = (a @ v).permute(0, 1, 3, 2, 4).reshape(M, -1, d)
        return self.lin(name + "__out_proj", y)

    def oc(self, s, s_n, a_n):
        M = self.M
        ex = lambda t: t[None].expand(M, *t.shape)
        g = s[:, 6:9]
        robot = s_n[:, :ROBOT_DIM]
        cubes_n = s_n[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
        bins_n = s_n[:, ROBOT_DIM + 21:STATE_DIM].reshape(-1, 3, 2)
        cr = s[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]
        br = s[:, ROBOT_DIM + 21:STATE_DIM].reshape(-1, 3, 2)
        rc, rb = (cr - g[:, None]) * 10.0, (br - g[:, None, :2]) * 10.0
        emb = self.type_emb                                                         # (M, 4, d)
        d = emb.shape[-1]
        tr = self.mlp("robot_enc", ex(robot)) + emb[:, 0:1]
        ta = self.mlp("action_enc", ex(torch.cat([a_n.flatten(1), robot], 1))) + emb[:, 1:2]
        cf = [cubes_n, rc] + ([s[:, STATE_DIM:STATE_DIM + 3 * self.perc].reshape(-1, self.perc, 3).transpose(1, 2)] if self.perc else [])
        tc = self.mlp("cube_enc", ex(torch.cat(cf, -1).reshape(-1, CUBE_DIM + 3 + self.perc))) + emb[:, 2:3]
        tb = self.mlp("bin_enc", ex(torch.cat([bins_n, rb], -1).reshape(-1, 4))) + emb[:, 3:4]
        x = torch.cat([tr.unsqueeze(2), ta.unsqueeze(2), tc.reshape(M, -1, 3, d), tb.reshape(M, -1, 3, d)], 2)
        x = x.reshape(M, -1, d)                                                     # 8 tokens per sample, flattened
        for k in range(self.layers):
            p = f"tf__layers__{k}"
            x = x + self.attn(p + "__self_attn", self.ln(p + "__norm1", x), 8)
            h = self.ln(p + "__norm2", x)
            x = x + self.lin(p + "__linear2", F.gelu(self.lin(p + "__linear1", h)))
        x = self.ln("norm", x).reshape(M, -1, 8, d)
        xr, xa, xc = x[:, :, 0], x[:, :, 1], x[:, :, 2:5]
        co = self.mlp("cube_dec", torch.cat([xc, xa.unsqueeze(2).expand(-1, -1, 3, -1)], -1).reshape(M, -1, 2 * d))
        ro = self.mlp("robot_dec", torch.cat([xr, xa], -1))
        ev = self.mlp("event_dec", torch.cat([xr, xa, xc.mean(2)], -1))
        return ro, co.reshape(M, -1, 3, 10), ev

    def flat(self, s, s_n, a_n):
        g = s[:, 6:9]
        cr = s[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]
        br = s[:, ROBOT_DIM + 21:STATE_DIM].reshape(-1, 3, 2)
        rel = torch.cat([((cr - g[:, None]) * 10.0).flatten(1), ((br - g[:, None, :2]) * 10.0).flatten(1)], 1)
        x = torch.cat([s_n, rel, a_n.flatten(1)] + ([s[:, STATE_DIM:STATE_DIM + 3 * self.perc]] if self.perc else []), 1)
        x = x[None].expand(self.M, *x.shape)
        for k in (0, 3, 6):
            x = F.silu(self.ln(f"body__{k + 1}", self.lin(f"body__{k}", x)))
        o = self.lin("head", x)
        return o[..., :18], o[..., 18:48].reshape(self.M, -1, 3, 10), o[..., 48:52]

    def forward(self, s, a):
        s_n = (s[:, :STATE_DIM] - self.st_s_mean) / self.st_s_std
        a_n = (a - self.st_a_mean) / self.st_a_std
        ro, co, ev = (self.flat if self.kind == "flat_mlp" else self.oc)(s, s_n, a_n)
        bins = s[:, ROBOT_DIM + 21:STATE_DIM].reshape(1, -1, 3, 2).expand(self.M, -1, -1, -1)
        cubes = s[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(1, -1, 3, CUBE_DIM)[..., :3]
        out = []
        for i in (0, 1):                                                           # +8, +16
            rob = s[None, :, :ROBOT_DIM] + ro[..., 9 * i:9 * i + 9] * self.st_d_robot_std
            pos = cubes + co[..., 3 * i:3 * i + 3] * self.st_d_cube_std
            fl = torch.sigmoid(torch.stack([co[..., 6 + i], co[..., 8 + i]], -1))
            c = torch.cat([pos, fl, bins - pos[..., :2]], -1)
            out.append(torch.cat([rob, c.flatten(2), bins.flatten(2)], -1))
        return out[0], out[1], torch.sigmoid(ev - self.shift)                       # each (M, N, .)


class FusedEnsemble:
    """Same interface as :class:`WorldModelEnsemble` (``predict``, ``checkpoint_id``, ``members``...), one fused forward."""

    def __init__(self, ens, backend: str = "onnx", threads: int = 1):
        self.ens, self.net = ens, FusedNet(ens).eval()
        self.backend, self.sess = "torch", None
        if backend == "onnx":
            try:
                self._init_onnx(threads)
            except Exception as e:                         # fallback required by the build plan: fused torch
                print(f"[fused] ONNX unavailable, using fused torch: {e!r}")

    def __getattr__(self, k):
        if k in ("ens", "net", "sess"):
            raise AttributeError(k)
        return getattr(self.ens, k)

    def _init_onnx(self, threads: int) -> None:
        import onnxruntime as ort
        h = hashlib.sha256()
        for b in self.net.buffers():
            h.update(b.numpy().tobytes())
        f = Path(tempfile.gettempdir()) / f"visor_wm_{self.kind}_{h.hexdigest()[:16]}.onnx"
        if not f.exists():
            tmp = f.with_suffix(f".{os.getpid()}.tmp")
            torch.onnx.export(self.net, (torch.zeros(4, self.dim), torch.zeros(4, 16, 6)), str(tmp), dynamo=False,
                              input_names=["s", "a"], output_names=["s8", "s16", "ev"], opset_version=17,
                              dynamic_axes={"s": {0: "n"}, "a": {0: "n"}, "s8": {1: "n"}, "s16": {1: "n"}, "ev": {1: "n"}})
            try:
                os.replace(tmp, f)
            except PermissionError:                       # Windows: a parallel worker created and opened it first
                tmp.unlink(missing_ok=True)
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for k in range(20):                               # another worker may still be moving the file into place
            try:
                self.sess = ort.InferenceSession(str(f), o, providers=["CPUExecutionProvider"])
                break
            except Exception:
                if k == 19:
                    raise
                time.sleep(0.25)
        self.backend = "onnx"

    def raw(self, states, actions):
        s, a = np.ascontiguousarray(fit_dim(states, self.ens.dim)), np.ascontiguousarray(actions, np.float32)
        if self.sess is not None:
            return self.sess.run(None, {"s": s, "a": a})
        with torch.inference_mode():
            return [x.numpy() for x in self.net(torch.from_numpy(s), torch.from_numpy(a))]

    def predict(self, states, actions, members=None) -> dict:
        s8, s16, ev = self.raw(states, actions)
        if members is not None:
            s8, s16, ev = s8[list(members)], s16[list(members)], ev[list(members)]
        M, N = s8.shape[:2]
        cube16 = s16[:, :, ROBOT_DIM:ROBOT_DIM + 21].reshape(M, N, 3, CUBE_DIM)[..., :3]
        if M > 1:                                          # unbiased std / var, as torch.std / torch.var in v2
            pos_std = np.linalg.norm(cube16.std(0, ddof=1), axis=-1).mean(-1)
            ev_var = ev.var(0, ddof=1).mean(-1)
        else:
            pos_std, ev_var = np.zeros(N, np.float32), np.zeros(N, np.float32)
        return dict(state8=s8.mean(0), state16=s16.mean(0), state16_all=s16, cube16_all=cube16, events=ev.mean(0),
                    events_all=ev, pos_std=pos_std, ev_var=ev_var, uncertainty=pos_std + 0.05 * ev_var)
