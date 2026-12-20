"""The trained point-track model (packages/policy/model.py on the origin/imitation_learning and
origin/imitation-learning-5-fingertips branches), with its constants as arguments.

Parameter names and layer defaults are unchanged so the bare state_dict saved by train.py loads with
strict=True. hand points (B, t_in, n_hand, 3) + object points (B, t_in, M, 3) -> future hand points
(B, t_out, n_hand, 3), absolute, same frame and units as the inputs (after the training normalisation, if any).
"""
import torch
import torch.nn as nn


class VNLinear(nn.Module):
    """(..., c_in, 3) -> (..., c_out, 3). Mixes channels, never x/y/z."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.lin = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x):
        return self.lin(x.transpose(-1, -2)).transpose(-1, -2)


class VNReLU(nn.Module):
    """Rotation-safe ReLU: cuts each vector against a learned direction."""

    def __init__(self, c):
        super().__init__()
        self.dir = VNLinear(c, c)

    def forward(self, x):
        k = self.dir(x)
        dot = (x * k).sum(-1, keepdim=True)
        k2 = (k * k).sum(-1, keepdim=True) + 1e-6
        return torch.where(dot >= 0, x, x - dot / k2 * k)


class Policy(nn.Module):
    def __init__(self, n_hand=8, t_in=10, t_out=30, n_obj_points=500, c=64, layers=4, heads=4):
        """n_obj_points: unused (any number of object tokens works); accepted like AinaPolicy's."""
        super().__init__()
        self.n_hand, self.t_in, self.t_out, self.d = n_hand, t_in, t_out, c * 3
        self.encode = nn.Sequential(VNLinear(t_in, c), VNReLU(c), VNLinear(c, c))
        self.tip_pos = nn.Parameter(torch.zeros(n_hand, self.d))     # learned code on the hand tokens only
        layer = nn.TransformerEncoderLayer(self.d, heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.Linear(self.d, 256), nn.ReLU(), nn.Linear(256, t_out * 3))

    def forward(self, hand, obj):
        B, K = hand.shape[0], self.n_hand
        x = torch.cat([hand, obj], dim=2).permute(0, 2, 1, 3)        # (B, K+M, t_in, 3): each point, its history
        x = self.encode(x).reshape(B, -1, self.d)                    # one token per point
        x = torch.cat([x[:, :K] + self.tip_pos, x[:, K:]], dim=1)
        x = self.transformer(x)
        y = self.head(x[:, :K]).reshape(B, K, self.t_out, 3)
        return y.permute(0, 2, 1, 3)                                 # (B, t_out, K, 3)

    def check_state_dict(self, sd):
        """Fail with a clear message when the checkpoint was trained with other sizes."""
        want = {"tip_pos": (0, self.n_hand, "keypoints"), "encode.0.lin.weight": (1, self.t_in, "t_in"),
                "head.2.weight": (0, self.t_out * 3, "t_out * 3")}
        for key, (dim, n, what) in want.items():
            if key not in sd:
                raise ValueError(f"checkpoint has no {key}: not a point-track (vn_transformer) state_dict?")
            if sd[key].shape[dim] != n:
                raise ValueError(f"checkpoint {key} has shape {tuple(sd[key].shape)}: station.yaml policy.model "
                                 f"({what} = {n}) does not match how it was trained")
