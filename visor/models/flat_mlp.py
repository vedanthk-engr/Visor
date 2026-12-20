"""Flat-state world model: one MLP over [state, relative geometry, action chunk]."""
from __future__ import annotations

import torch
import torch.nn as nn

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM


def relative_features(s_raw: torch.Tensor) -> torch.Tensor:
    """Gripper-relative cube (3x3) and bin (3x2) positions, in decimetres. (B, 15)"""
    g = s_raw[:, 6:9]
    cubes = s_raw[:, ROBOT_DIM:ROBOT_DIM + 21].view(-1, 3, CUBE_DIM)[:, :, :3]
    bins = s_raw[:, ROBOT_DIM + 21:STATE_DIM].view(-1, 3, 2)
    rc = (cubes - g[:, None]) * 10.0
    rb = (bins - g[:, None, :2]) * 10.0
    return torch.cat([rc.flatten(1), rb.flatten(1)], 1)


OUT_DIM = 18 + 3 * 10 + 4  # robot d8/d16, per cube (d8 xyz, d16 xyz, held8, held16, corr8, corr16), events


def unpack(out: torch.Tensor) -> dict:
    B = out.shape[0]
    cubes = out[:, 18:48].view(B, 3, 10)
    return dict(robot_d8=out[:, :9], robot_d16=out[:, 9:18], cube_d8=cubes[:, :, 0:3], cube_d16=cubes[:, :, 3:6],
                held8=cubes[:, :, 6], held16=cubes[:, :, 7], corr8=cubes[:, :, 8], corr16=cubes[:, :, 9],
                events=out[:, 48:52])


class FlatMLP(nn.Module):
    kind = "flat_mlp"

    def __init__(self, hidden: int = 256, H: int = 16, perc: int = 0):
        super().__init__()
        self.perc = int(perc)                               # upgrade G: observation age + visibility (2 per cube); v4: + wrist (5)
        d_in = STATE_DIM + 15 + H * 6 + 3 * self.perc
        layers = []
        d = d_in
        for _ in range(3):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, OUT_DIM)

    def forward(self, s_raw: torch.Tensor, s_norm: torch.Tensor, a_norm: torch.Tensor) -> dict:
        x = torch.cat([s_norm[:, :STATE_DIM], relative_features(s_raw), a_norm.flatten(1)]
                      + ([s_raw[:, STATE_DIM:STATE_DIM + 3 * self.perc]] if self.perc else []), 1)
        return unpack(self.head(self.body(x)))
