"""Object-centric world model.

Tokens: 1 robot token, 1 action token, 3 cube tokens (shared encoder), 3 bin tokens (shared encoder).
Self-attention across all tokens, then a shared per-cube decoder (deltas, held, in-correct-bin)
plus a robot decoder and global event heads. Cube tokens carry NO colour: colour only enters
through "where is my matching bin" (relative vector), so the same dynamics apply to every cube
and generalise across layouts and orderings.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM


def mlp(d_in: int, d_out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, d_out))


class ObjectCentricWM(nn.Module):
    kind = "object_centric"

    def __init__(self, dim: int = 96, heads: int = 4, layers: int = 2, H: int = 16, perc: int = 0):
        super().__init__()
        self.perc = int(perc)                               # extra features per cube: 2 (age, visibility), v4: + 5 from the wrist camera
        self.robot_enc = mlp(ROBOT_DIM, dim, dim)
        self.action_enc = mlp(H * 6 + ROBOT_DIM, dim, 2 * dim)
        self.cube_enc = mlp(CUBE_DIM + 3 + self.perc, dim, dim)     # cube feats + gripper-relative xyz
        self.bin_enc = mlp(2 + 2, dim, dim)              # bin xy + gripper-relative xy
        self.type_emb = nn.Parameter(torch.zeros(4, dim))
        nn.init.normal_(self.type_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.cube_dec = mlp(2 * dim, 10, dim)            # cube token + action token
        self.robot_dec = mlp(2 * dim, 18, dim)
        self.event_dec = mlp(3 * dim, 4, dim)

    def forward(self, s_raw: torch.Tensor, s_norm: torch.Tensor, a_norm: torch.Tensor) -> dict:
        B = s_raw.shape[0]
        g = s_raw[:, 6:9]
        robot_n = s_norm[:, :ROBOT_DIM]
        cubes_n = s_norm[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)
        bins_n = s_norm[:, ROBOT_DIM + 21:STATE_DIM].view(B, 3, 2)
        cubes_raw = s_raw[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)[:, :, :3]
        bins_raw = s_raw[:, ROBOT_DIM + 21:STATE_DIM].view(B, 3, 2)
        rc = (cubes_raw - g[:, None]) * 10.0
        rb = (bins_raw - g[:, None, :2]) * 10.0
        t_r = self.robot_enc(robot_n) + self.type_emb[0]
        t_a = self.action_enc(torch.cat([a_norm.flatten(1), robot_n], 1)) + self.type_emb[1]
        pf = [s_raw[:, STATE_DIM:STATE_DIM + 3 * self.perc].view(B, self.perc, 3).transpose(1, 2)] if self.perc else []
        t_c = self.cube_enc(torch.cat([cubes_n, rc] + pf, -1)) + self.type_emb[2]
        t_b = self.bin_enc(torch.cat([bins_n, rb], -1)) + self.type_emb[3]
        x = torch.cat([t_r[:, None], t_a[:, None], t_c, t_b], 1)  # (B, 8, dim)
        x = self.norm(self.tf(x))
        xr, xa, xc = x[:, 0], x[:, 1], x[:, 2:5]
        co = self.cube_dec(torch.cat([xc, xa[:, None].expand(-1, 3, -1)], -1))  # (B,3,10)
        ro = self.robot_dec(torch.cat([xr, xa], -1))
        ev = self.event_dec(torch.cat([xr, xa, xc.mean(1)], -1))
        return dict(robot_d8=ro[:, :9], robot_d16=ro[:, 9:18], cube_d8=co[:, :, 0:3], cube_d16=co[:, :, 3:6],
                    held8=co[:, :, 6], held16=co[:, :, 7], corr8=co[:, :, 8], corr16=co[:, :, 9], events=ev)
