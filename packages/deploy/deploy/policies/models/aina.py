"""AINA's policy network (github.com/facebookresearch/AINA, commit 8ed2604), as trained in this project by
packages/policy/aina_fit.py on origin/imitation_learning_force (checkpoints aina_best.pt / aina_last.pt).

Copied from that branch's packages/policy/aina_model.py, which glued AINA's files together word for word. Changes
here (marked CHANGED (deploy)): GPT no longer prints its parameter count; AinaPolicy takes its sizes as arguments
(the branch's values as defaults); predict_points(), predict_grasp() and check_state_dict() for
deploy/policies/core.py. Ported from the imitate-il repo's aina_model.py (2026-12-11, marked CHANGED (imitate_aria)
there and here): the "handN" position code (any number of hand points, e.g. the 3 palm points), the optional grasp
head (aina_fit.py IL_GRASP) and the optional object-ID codes (IL_OBJ_ID).
Input layout as in aina_fit.make_batch: one (B, t_in, n_obj + n_hand, 3) tensor, object points first, the hand
points last (the "hand8" position code sits on the last 8 tokens); the prediction is read off the hand tokens.
Normalisation (per-axis mean/std over all points, inputs and outputs) is stored in the checkpoint; core.py
applies it. AINA is CC-BY-NC licensed (Meta Platforms, Inc. and affiliates); nanoGPT part MIT (Andrej Karpathy).
"""
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
An adaptation of Andrej Karpathy's nanoGPT implementation in PyTorch.
Original source: https://github.com/karpathy/nanoGPT

Original License:
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Original comments:
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# @torch.jit.script # good to enable when not using torch.compile, disable when using (our default)
def new_gelu(x):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    return (
        0.5
        * x
        * (
            1.0
            + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))
        )
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer(
            "bias",
            # torch.ones(1, 1, config.block_size, config.block_size),
            (
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                )
                if config.causal
                else torch.ones(1, 1, config.block_size, config.block_size)
            ),
        )
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        (
            B,
            T,
            C,
        ) = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = (
            y.transpose(1, 2).contiguous().view(B, T, C)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = new_gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    input_dim: int = 256
    output_dim: int = 256
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    causal: bool = False
    use_position_encoding: bool = False
    position_encoding_type: str = (
        "fingertips"  # 5 for fingertips 6 for grasp + fingertips
    )
    n_hand: int = 8  # CHANGED (imitate_aria): size of the "handN" position code
    obj_points: tuple = ()  # CHANGED (imitate_aria): points per object (first tokens); non-empty = object-ID codes


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.input_dim is not None
        assert config.output_dim is not None
        assert config.block_size is not None
        self.config = config

        # Set the position encoding size based on the position encoding type
        if config.position_encoding_type == "fingertips":
            self.position_encoding_size = 5
        elif config.position_encoding_type == "grasp_and_fingertips":
            self.position_encoding_size = 6
        elif config.position_encoding_type == "hand8":  # CHANGED (imitate_aria): our 8 hand points
            self.position_encoding_size = 8
        elif config.position_encoding_type == "handN":  # CHANGED (imitate_aria): any number of hand points
            self.position_encoding_size = config.n_hand  # CHANGED (imitate_aria)
        else:
            self.position_encoding_size = config.block_size

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Linear(config.input_dim, config.n_embd),
                wpe=(
                    nn.Embedding(self.position_encoding_size, config.n_embd)
                    if config.use_position_encoding
                    else None
                ),
                wobj=(  # CHANGED (imitate_aria): one learned code per object, added to its point tokens
                    nn.Embedding(len(config.obj_points), config.n_embd)  # CHANGED (imitate_aria)
                    if config.obj_points  # CHANGED (imitate_aria)
                    else None  # CHANGED (imitate_aria)
                ),  # CHANGED (imitate_aria)
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.output_dim, bias=False)
        if config.obj_points:  # CHANGED (imitate_aria): object index of each object token
            self.register_buffer("obj_ids", torch.repeat_interleave(  # CHANGED (imitate_aria)
                torch.arange(len(config.obj_points)), torch.tensor(config.obj_points)), persistent=False)  # CHANGED (imitate_aria)
        # init all weights, and apply a special scaled init to the residual projections, per GPT-2 paper
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        # CHANGED (deploy): no parameter-count print

    def forward(self, input, targets=None):
        device = input.device
        b, t, d = input.size()
        assert (
            t <= self.config.block_size
        ), f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        # shape (1, t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(
            input
        )  # token embeddings of shape (b, t, n_embd)
        if self.config.use_position_encoding:
            if (
                self.config.position_encoding_type == "fingertips"
                or self.config.position_encoding_type == "grasp_and_fingertips"
                or self.config.position_encoding_type == "hand8"  # CHANGED (imitate_aria)
                or self.config.position_encoding_type == "handN"  # CHANGED (imitate_aria)
            ):  # either fingertips or grasp_and_fingertips
                pos = torch.arange(
                    0, self.position_encoding_size, dtype=torch.long, device=device
                ).unsqueeze(0)
                pos_emb = torch.zeros(
                    1, tok_emb.shape[1], tok_emb.shape[2], device=device
                )
                # breakpoint()
                pos_emb[:, -self.position_encoding_size :, :] = self.transformer.wpe(
                    pos
                )
            else:
                pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
                pos_emb = self.transformer.wpe(
                    pos
                )  # position embeddings of shape (1, t, n_embd)
        else:
            pos_emb = torch.zeros(1, tok_emb.shape[1], tok_emb.shape[2], device=device)
        if self.transformer.wobj is not None:  # CHANGED (imitate_aria): object-ID codes on the object tokens
            obj_emb = torch.zeros(1, t, tok_emb.shape[2], device=device)  # CHANGED (imitate_aria)
            obj_emb[:, : len(self.obj_ids)] = self.transformer.wobj(self.obj_ids)  # CHANGED (imitate_aria)
            pos_emb = pos_emb + obj_emb  # CHANGED (imitate_aria)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)



from typing import Callable, List, Optional  # from vn_mlp.py's imports

# ===================== aina/learning/vector_neurons/vn_layers.py =====================
# Copyright (c) Meta Platforms, Inc. and affiliates.

EPS = 1e-6


class VNLinear(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(VNLinear, self).__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        """
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        """
        x_out = self.map_to_feat(x.transpose(1, -1)).transpose(1, -1)
        return x_out


class VNLeakyReLU(nn.Module):
    def __init__(self, in_channels, share_nonlinearity=False, negative_slope=0.2):
        super(VNLeakyReLU, self).__init__()
        if share_nonlinearity == True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)
        self.negative_slope = negative_slope

    def forward(self, x):
        """
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        """
        d = self.map_to_dir(x.transpose(1, -1)).transpose(1, -1)
        dotprod = (x * d).sum(2, keepdim=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d * d).sum(2, keepdim=True)
        x_out = self.negative_slope * x + (1 - self.negative_slope) * (
            mask * x + (1 - mask) * (x - (dotprod / (d_norm_sq + EPS)) * d)
        )
        return x_out


class VNMLP(torch.nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: List[int],
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ):
        layers = []
        in_dim = in_channels
        for hidden_dim in hidden_channels[:-1]:
            layers.append(VNLinear(in_dim, hidden_dim))
            layers.append(
                VNLeakyReLU(in_channels=hidden_dim, negative_slope=negative_slope)
            )
            layers.append(torch.nn.Dropout(dropout))
            in_dim = hidden_dim

        layers.append(VNLinear(in_dim, hidden_channels[-1]))
        layers.append(torch.nn.Dropout(dropout))

        super().__init__(*layers)


# ===================== aina/learning/networks/policy_head.py =====================
# Copyright (c) Meta Platforms, Inc. and affiliates.


class utils:  # CHANGED (imitate_aria): stands in for aina.utils.model_utils, only used when predict_distribution=True
    Normal = None
    TruncatedNormal = None


######################################### Deterministic Head #########################################
class DeterministicHead(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        hidden_size=1024,
        num_layers=2,
        action_squash=False,
        loss_coef=1.0,
        loss_reduction="sum",
        predict_distribution=True,
    ):
        super().__init__()
        self.loss_coef = loss_coef

        sizes = [input_size] + [hidden_size] * num_layers + [output_size]
        layers = []
        for i in range(num_layers):
            layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU()]
        layers += [nn.Linear(sizes[-2], sizes[-1])]

        if action_squash:
            layers += [nn.Tanh()]

        self.net = nn.Sequential(*layers)
        self.mse_loss = torch.nn.MSELoss(reduction=loss_reduction)
        self.predict_distribution = predict_distribution

    def forward(self, x, stddev=None, ret_action_value=False, **kwargs):
        if self.predict_distribution:
            mu = self.net(x)
            std = stddev if stddev is not None else 0.1
            std = torch.ones_like(mu) * std
            dist = utils.Normal(mu, std)
            if ret_action_value:
                return dist.mean
            else:
                return dist
        else:
            return self.net(x)

    def loss_fn(self, pred, target, mask=None, reduction="mean", **kwargs):
        if self.predict_distribution:
            log_probs = pred.log_prob(target)
            if mask is not None:
                log_probs = log_probs * mask / mask.mean()
            loss = -log_probs

            if reduction == "mean":
                loss = loss.mean() * self.loss_coef
            elif reduction == "none":
                loss = loss * self.loss_coef
            elif reduction == "sum":
                loss = loss.sum() * self.loss_coef
            else:
                raise NotImplementedError

            return loss

        if mask is not None:
            pred = pred * mask
            target = target * mask

        return self.mse_loss(pred, target) * self.loss_coef

    def pred_loss_fn(self, pred, target, mask=None, reduction="mean", **kwargs):
        if self.predict_distribution:
            dist = utils.TruncatedNormal(pred, 0.1)
            log_probs = dist.log_prob(target)
            loss = -log_probs

            if reduction == "mean":
                loss = loss.mean() * self.loss_coef
            elif reduction == "none":
                loss = loss * self.loss_coef
            elif reduction == "sum":
                loss = loss.sum() * self.loss_coef
            else:
                raise NotImplementedError

            return loss

        if mask is not None:
            dist = dist * mask
            target = target * mask
        return self.mse_loss(pred, target) * self.loss_coef


# ===================== aina/learning/vector_neurons/vn_pp_learner.py =====================
# Copyright (c) Meta Platforms, Inc. and affiliates.
# VNPPLearner._init_models and .forward as one nn.Module, with the numbers from AINA's cfgs/train.yaml
# and cfgs/dataset/sequential_points.yaml filled in (their cfg.* names in the comments).

OBS_HORIZON = 10        # dataset.obs_horizon
PRED_HORIZON = 30       # dataset.pred_horizon
NUM_OBJECT_POINTS = 500  # dataset.num_object_points
N_HAND = 8              # task.action_dim / 3 (AINA: 15 / 3 = 5 fingertips)


class AinaPolicy(nn.Module):
    # CHANGED (deploy): sizes as arguments, the branch's constants as defaults
    # CHANGED (deploy): + grasp (the grasp head, aina_fit.py IL_GRASP) and obj_points (object-ID codes, IL_OBJ_ID: the
    # points per object in token order, e.g. (200, 300); () = off), both as trained in imitate-il
    # CHANGED (deploy, 2026-12-13): the Dec 13 checkpoints (imitate-il aina-fp-grasp-done-lag, 6632c64): grasp="mlp" =
    # the grasp head as Linear(512, 256) + ReLU + Linear(256, t_out) (grasp=True: the Dec 11 single Linear);
    # done = a done head of the same shape on the same input; grasp_input = nn.Embedding(3, 192) of the hand's grasp
    # state (0 open, 1 closed, 2 unknown) added to the hand tokens before the GPT; object_labels = n labels:
    # nn.Embedding(n, 192) indexed by the (n_obj_points,) buffer object_ids (loaded from the checkpoint), added to the
    # object tokens before the GPT (not the wobj path above)
    def __init__(self, n_hand=N_HAND, t_in=OBS_HORIZON, t_out=PRED_HORIZON, n_obj_points=NUM_OBJECT_POINTS,
                 grasp=False, obj_points=(), done=False, grasp_input=False, object_labels=0):
        super().__init__()
        if grasp not in (False, True, "linear", "mlp"):
            raise ValueError(f"AinaPolicy: grasp {grasp!r}: False, True / 'linear' or 'mlp'")
        if done and grasp != "mlp":
            raise ValueError("AinaPolicy: done needs grasp='mlp' (the Dec 13 heads)")
        if n_hand < 1:
            raise ValueError(f"AinaPolicy: n_hand must be >= 1, got {n_hand}")
        obj_points = tuple(int(n) for n in (obj_points or ()))
        if obj_points and sum(obj_points) != n_obj_points:
            raise ValueError(f"AinaPolicy: obj_points {obj_points} do not add up to n_obj_points {n_obj_points}")
        self.n_hand, self.t_in, self.t_out, self.n_obj_points = n_hand, t_in, t_out, n_obj_points
        self.encoder = VNMLP(
            in_channels=t_in,
            hidden_channels=[64, 64],           # learner.encoder.repr_dim
            dropout=0.0,                        # learner.encoder.dropout
        )

        self.policy = GPT(
            GPTConfig(
                block_size=n_obj_points + 21,
                input_dim=64 * 3,  # With VNMLP, we'll flatten the 3 embeddings per point into a single embedding
                output_dim=512,                 # learner.policy.output_dim
                n_layer=4,                      # learner.policy.n_layer
                n_head=2,                       # learner.policy.n_head
                n_embd=512,                     # learner.policy.output_dim
                dropout=0.1,                    # learner.policy.dropout
                use_position_encoding=True,     # learner.policy.use_position_encoding
                position_encoding_type={5: "fingertips", 8: "hand8"}.get(n_hand, "handN"),  # CHANGED (deploy)
                n_hand=n_hand,  # CHANGED (deploy)
                obj_points=obj_points,  # CHANGED (deploy)
            )
        )

        self.head = DeterministicHead(
            input_size=512,
            output_size=3 * t_out,  # This will predict next states of all the points
            hidden_size=256,                    # learner.head.hidden_dim
            num_layers=2,                       # learner.head.num_layers
            action_squash=False,                # learner.head.action_squash
            loss_coef=1.0,                      # learner.head.loss_coef
            loss_reduction="sum",
            predict_distribution=False,         # learner.predict_distribution
        )
        # CHANGED (deploy): grasp logits for the t_out future steps from the mean of the hand tokens' features
        def mlp_head():   # CHANGED (deploy, 2026-12-13): the Dec 13 grasp / done heads
            return nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, t_out))
        self.grasp_head = (mlp_head() if grasp == "mlp" else nn.Linear(512, t_out)) if grasp else None
        self.done_head = mlp_head() if done else None
        d_tok = 64 * 3      # the VN encoder's flattened token size (= GPT input_dim)
        self.grasp_emb = nn.Embedding(3, d_tok) if grasp_input else None
        self.object_emb = nn.Embedding(int(object_labels), d_tok) if object_labels else None
        if object_labels:
            self.register_buffer("object_ids", torch.zeros(n_obj_points, dtype=torch.long))
        self.grasp_logits = None    # (B, t_out), set by forward when the head exists
        self.done_logits = None     # (B, t_out), likewise

    def forward(self, input_data, stddev=None, target=None, grasp_state=None):
        # CHANGED (deploy, 2026-12-13): grasp_state (B,) ints 0 open / 1 closed / 2 unknown, for grasp_input models

        # Project each point to a "token"
        # input_data: B, obs_horizon, num_total_points, 3
        batch_size, obs_horizon, num_total_points, _ = input_data.shape

        # Use of the VN Encoder will be different from how it was used in the point policy
        # VNMLP expects the input to be (B, obs_horizon, 3, N) # obs_horizon will be considered to be the feature dimension
        # because we're "flattening" the history
        input_rearranged = input_data.permute(0, 1, 3, 2)  # (B, obs_horizon, 3, N)

        # Input it to the VNMLP
        vn_repr_tokens = self.encoder(input_rearranged)
        # Now the output will be (B, repr_dim, 3, N)
        repr_dim = vn_repr_tokens.shape[1]
        vn_repr_tokens = vn_repr_tokens.reshape(
            batch_size, repr_dim * 3, num_total_points
        )  # (B, repr_dim * 3, N)
        vn_repr_tokens = vn_repr_tokens.permute(0, 2, 1)  # (B, N, repr_dim * 3)

        # CHANGED (deploy, 2026-12-13): object labels and the grasp state, as imitate-il aina_model.AinaPolicy.forward
        if self.object_emb is not None:
            label = torch.zeros_like(vn_repr_tokens[:1])
            label[:, : self.n_obj_points] = self.object_emb(self.object_ids)
            vn_repr_tokens = vn_repr_tokens + label
        if self.grasp_emb is not None:
            if grasp_state is None:
                raise ValueError("AinaPolicy: this model takes the grasp state (grasp_state=...)")
            state = torch.zeros_like(vn_repr_tokens)
            state[:, -self.n_hand:] = self.grasp_emb(grasp_state.long())[:, None]
            vn_repr_tokens = vn_repr_tokens + state

        # Input it to the policy
        features = self.policy(vn_repr_tokens)  # (B, N, out_features)
        if self.grasp_head is not None:  # CHANGED (deploy)
            self.grasp_logits = self.grasp_head(features[:, -self.n_hand:].mean(dim=1))
        if self.done_head is not None:  # CHANGED (deploy, 2026-12-13)
            self.done_logits = self.done_head(features[:, -self.n_hand:].mean(dim=1))

        # Input to the head
        pred_action = self.head(
            features,
            stddev,
            **{
                "action_seq": target if target is not None else None,
            },  # NOTE: This action_seq is only used for the diffusion head
        )

        return pred_action

    def predict_action(self, input_data, grasp_state=None):
        """From PointPolicy.predict_action: (B, 10, 500 + 8, 3) -> future hand points (B, 30, 8, 3)."""
        pred_action = self.forward(input_data, stddev=None, grasp_state=grasp_state)
        future_hand_points = pred_action[:, -self.n_hand:, :].view(-1, self.n_hand, self.t_out, 3)
        return future_hand_points.permute(0, 2, 1, 3)

    # CHANGED (deploy): the interface deploy/policies/core.py uses
    def predict_points(self, hand, obj, grasp_state=None):
        """hand (B, t_in, n_hand, 3), obj (B, t_in, M, 3), both normalised -> (B, t_out, n_hand, 3) normalised.
        aina_fit.make_batch's layout: object points first, hand points last. grasp_state (B,) long: grasp_input
        models only (0 open, 1 closed, 2 unknown)."""
        return self.predict_action(torch.cat([obj, hand], dim=2), grasp_state=grasp_state)

    def predict_grasp(self):
        """CHANGED (deploy): grasp probabilities (B, t_out) of the last predict_points call (None without the head)."""
        return None if self.grasp_head is None else torch.sigmoid(self.grasp_logits)

    def predict_done(self):
        """CHANGED (deploy, 2026-12-13): done probabilities (B, t_out) of the last predict_points call (None without
        the head). Index 0 = the next plan step."""
        return None if self.done_head is None else torch.sigmoid(self.done_logits)

    @staticmethod
    def variant(sd):
        """CHANGED (deploy, 2026-12-13): the optional parts a state_dict holds -> constructor kwargs
        (grasp: False / True (Dec 11 Linear) / "mlp", done, grasp_input, object_labels)."""
        grasp = "mlp" if "grasp_head.0.weight" in sd else bool("grasp_head.weight" in sd)
        return {"grasp": grasp, "done": "done_head.0.weight" in sd, "grasp_input": "grasp_emb.weight" in sd,
                "object_labels": int(sd["object_emb.weight"].shape[0]) if "object_emb.weight" in sd else 0}

    def check_state_dict(self, sd):
        have = self.variant(sd)
        mine = {"grasp": "mlp" if isinstance(self.grasp_head, nn.Sequential) else self.grasp_head is not None,
                "done": self.done_head is not None, "grasp_input": self.grasp_emb is not None,
                "object_labels": 0 if self.object_emb is None else self.object_emb.num_embeddings}
        for key, what in (("grasp", "grasp head (policy.model.grasp)"), ("done", "done head"),
                          ("grasp_input", "grasp-state input"), ("object_labels", "object labels")):
            if have[key] != mine[key]:
                raise ValueError(f"checkpoint {what}: {have[key]!r}, the model built from station.yaml: {mine[key]!r}")
        if ("policy.transformer.wobj.weight" in sd) != (self.policy.transformer.wobj is not None):
            raise ValueError(f"the checkpoint {'has' if 'policy.transformer.wobj.weight' in sd else 'has no'} "
                             "object-ID codes (policy.model.object_ids), station.yaml "
                             f"{'does not ask for them' if 'policy.transformer.wobj.weight' in sd else 'asks for them'}")
        want = {"policy.transformer.wpe.weight": (0, self.n_hand, "keypoints"),
                "encoder.0.map_to_feat.weight": (1, self.t_in, "t_in"),
                "head.net.4.weight": (0, 3 * self.t_out, "t_out * 3"),
                "policy.transformer.h.0.attn.bias": (2, self.n_obj_points + 21, "n_obj_points + 21")}
        for key, (dim, n, what) in want.items():
            if key not in sd:
                raise ValueError(f"checkpoint has no {key}: not an AINA policy state_dict?")
            if sd[key].shape[dim] != n:
                raise ValueError(f"checkpoint {key} has shape {tuple(sd[key].shape)}: station.yaml policy.model "
                                 f"({what} = {n}) does not match how it was trained")

