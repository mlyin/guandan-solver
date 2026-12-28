"""
DanZero-v4, DanZero-v5 & DanZero-v6 Neural Networks in PyTorch + Fast Pure-NumPy Inference.
Matches shared/ml/neuralNet.ts forward pass 1:1 (Dropout active only during training).

Models:
  1. GuanDanQNet (DanZero-v4): 128 -> 256 -> 256 -> 256 -> Q(1) + OutcomeLogits(6)
  2. DanZeroV5Net (DanZero-v5): 192 -> 384 -> 384 -> [Cross-Action Mean+Max Context Pool] -> 384 -> Q(1) + OutcomeLogits(6) + StateValue V(s)
  3. DanZeroV6Net (DanZero-v6): 224 -> 384 -> 384 -> [Pre-LN Multi-Head Cross-Action Self-Attention (4x64=256)] -> [Mean+Max Context Pool + fc3] -> Q(1) + OutcomeLogits(6) + StateValue V(s)
  4. PerfectOracleCritic (CTDE training-only): 120D perfect-info 4-hand state -> 512 -> 512 -> 512 -> V_oracle(1) + OutcomeLogits(6)
  5. WorldValueNet (distilled compact 4-hand determinized PIMC leaf evaluator): 120 -> 256 -> 256 -> V_world(1)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import FEATURE_DIM, ORACLE_DIM


class GuanDanQNet(nn.Module):
    """DanZero-v3/v4 single-action Residual MLP (kept intact for frozen sparring & backwards compatibility)."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, dropout: float = 0.05):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.outcome_head = nn.Linear(hidden_dim, 6)

    def forward(self, x: torch.Tensor):
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1)) + h1
        h3 = F.silu(self.fc3(h2)) + h2
        value = self.value_head(h3).squeeze(-1)
        outcome_logits = self.outcome_head(self.drop(h3))
        return value, outcome_logits

    def load_from_json_dict(self, payload: dict) -> Tuple[np.ndarray, np.ndarray]:
        if int(payload["inputDim"]) != self.input_dim:
            raise ValueError(f"inputDim mismatch: {payload['inputDim']} != {self.input_dim}")
        if int(payload["hiddenDim"]) != self.hidden_dim:
            raise ValueError(f"hiddenDim mismatch: {payload['hiddenDim']} != {self.hidden_dim}")

        layers = payload["layers"]
        with torch.no_grad():
            for py_name, js_name in [
                ("fc1", "fc1"),
                ("fc2", "fc2"),
                ("fc3", "fc3"),
                ("value_head", "valueHead"),
                ("outcome_head", "outcomeHead"),
            ]:
                layer = getattr(self, py_name)
                layer.weight.copy_(torch.tensor(layers[js_name]["weight"], dtype=torch.float32))
                layer.bias.copy_(torch.tensor(layers[js_name]["bias"], dtype=torch.float32))

        mean = np.asarray(payload["featureMean"], dtype=np.float32)
        std = np.asarray(payload["featureStd"], dtype=np.float32)
        return mean, std

    def export_numpy_weights(self, mean: np.ndarray, std: np.ndarray) -> dict:
        def pack(layer: nn.Linear) -> dict:
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            return {
                "weight": w,
                "weight_T": np.ascontiguousarray(w.T),
                "bias": b,
            }

        m = mean.astype(np.float32)
        s = std.astype(np.float32)
        inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "has_ctx": False,
            "has_mha": False,
            "mean": m,
            "std": s,
            "inv_std": inv_s,
            "fc1": pack(self.fc1),
            "fc2": pack(self.fc2),
            "fc3": pack(self.fc3),
            "value_head": pack(self.value_head),
            "outcome_head": pack(self.outcome_head),
        }


class DanZeroV5Net(nn.Module):
    """
    DanZero-v5 Cross-Action Set-Context ResNet + State-Value Head V(s).
    Kept intact for frozen DanZero-v5 sparring & backwards compatibility.
    """

    def __init__(
        self,
        input_dim: int = 192,
        hidden_dim: int = 384,
        state_hidden: int = 128,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.state_hidden = state_hidden

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ctx_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.outcome_head = nn.Linear(hidden_dim, 6)

        self.state_fc = nn.Linear(hidden_dim * 2, state_hidden)
        self.state_head = nn.Linear(state_hidden, 1)

    def forward_set(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1)) + h1

        if mask is None:
            mean_h2 = h2.mean(dim=1)
            max_h2 = h2.max(dim=1).values
        else:
            mf = mask.unsqueeze(-1).float()
            denom = mf.sum(dim=1).clamp_min(1.0)
            mean_h2 = (h2 * mf).sum(dim=1) / denom
            neg_inf = torch.full_like(h2, -1e9)
            max_h2 = torch.where(mask.unsqueeze(-1), h2, neg_inf).max(dim=1).values

        ctx_in = torch.cat([mean_h2, max_h2], dim=-1)
        ctx_add = self.ctx_proj(ctx_in).unsqueeze(1)

        h3 = F.silu(self.fc3(h2) + ctx_add) + h2
        q_values = self.value_head(h3).squeeze(-1)
        outcome_logits = self.outcome_head(self.drop(h3))

        sh = F.silu(self.state_fc(ctx_in))
        state_value = self.state_head(sh).squeeze(-1)
        return q_values, outcome_logits, state_value

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            q, lg, _sv = self.forward_set(x.unsqueeze(1))
            return q.squeeze(1), lg.squeeze(1)
        return self.forward_set(x)

    def load_from_json_dict(self, payload: dict) -> Tuple[np.ndarray, np.ndarray]:
        layers = payload["layers"]
        with torch.no_grad():
            for py_name, js_name in [
                ("fc1", "fc1"),
                ("fc2", "fc2"),
                ("fc3", "fc3"),
                ("ctx_proj", "ctxProj"),
                ("value_head", "valueHead"),
                ("outcome_head", "outcomeHead"),
                ("state_fc", "stateFc"),
                ("state_head", "stateHead"),
            ]:
                layer = getattr(self, py_name)
                layer.weight.copy_(torch.tensor(layers[js_name]["weight"], dtype=torch.float32))
                layer.bias.copy_(torch.tensor(layers[js_name]["bias"], dtype=torch.float32))
        mean = np.asarray(payload["featureMean"], dtype=np.float32)
        std = np.asarray(payload["featureStd"], dtype=np.float32)
        return mean, std

    def export_numpy_weights(self, mean: np.ndarray, std: np.ndarray) -> dict:
        def pack(layer: nn.Linear) -> dict:
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            return {
                "weight": w,
                "weight_T": np.ascontiguousarray(w.T),
                "bias": b,
            }

        m = mean.astype(np.float32)
        s = std.astype(np.float32)
        inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "state_hidden": self.state_hidden,
            "has_ctx": True,
            "has_mha": False,
            "mean": m,
            "std": s,
            "inv_std": inv_s,
            "fc1": pack(self.fc1),
            "fc2": pack(self.fc2),
            "ctx_proj": pack(self.ctx_proj),
            "fc3": pack(self.fc3),
            "value_head": pack(self.value_head),
            "outcome_head": pack(self.outcome_head),
            "state_fc": pack(self.state_fc),
            "state_head": pack(self.state_head),
        }


class DanZeroV6Net(nn.Module):
    """
    DanZero-v6 Multi-Head Cross-Action Self-Attention ResNet + State-Value Head V(s).
    Each legal move in a candidate menu [B, M, 224] attends directly to every competing legal move
    via Pre-LayerNorm Multi-Head Self-Attention (4 heads x 64 = 256, scale = 0.125 exact),
    followed by global Mean+Max Set-Context pooling, residual FFN, Q(s,a), 6-way OutcomeLogits, and V(s).
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 384,
        attn_dim: int = 192,
        attn_heads: int = 4,
        state_hidden: int = 128,
        dropout: float = 0.05,
        attn_dropout: float = 0.05,
    ):
        super().__init__()
        if attn_dim % attn_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by attn_heads ({attn_heads})")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.attn_dim = attn_dim
        self.attn_heads = attn_heads
        self.head_dim = attn_dim // attn_heads
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.state_hidden = state_hidden

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.attn_norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.attn_q = nn.Linear(hidden_dim, attn_dim)
        self.attn_k = nn.Linear(hidden_dim, attn_dim)
        self.attn_v = nn.Linear(hidden_dim, attn_dim)
        self.attn_out = nn.Linear(attn_dim, hidden_dim)
        self.attn_drop = nn.Dropout(attn_dropout)

        self.ctx_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.outcome_head = nn.Linear(hidden_dim, 6)

        self.state_fc = nn.Linear(hidden_dim * 2, state_hidden)
        self.state_head = nn.Linear(state_hidden, 1)

        # Gentle residual initialization for attention output projection so training starts well-conditioned
        with torch.no_grad():
            self.attn_out.weight.mul_(0.5)
            self.attn_out.bias.zero_()

    def forward_set(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
          x: [B, M, input_dim] normalized state-action features
          mask: optional [B, M] bool tensor (True for valid legal moves)
        Returns:
          q_values: [B, M]
          outcome_logits: [B, M, 6]
          state_value: [B]
        """
        bsz, m_len, _ = x.shape
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1)) + h1  # [B, M, H]

        # Pre-LN Multi-Head Cross-Action Self-Attention
        hn = self.attn_norm(h2)
        if m_len == 1:
            ctx_attn = self.attn_v(hn)
        else:
            q = self.attn_q(hn).view(bsz, m_len, self.attn_heads, self.head_dim).transpose(1, 2)
            k = self.attn_k(hn).view(bsz, m_len, self.attn_heads, self.head_dim).transpose(1, 2)
            v = self.attn_v(hn).view(bsz, m_len, self.attn_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale  # [B, heads, M, M]
            if mask is not None:
                scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
            attn = F.softmax(scores, dim=-1)
            attn = self.attn_drop(attn)
            ctx_attn = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, m_len, self.attn_dim)
        h2a = h2 + self.attn_out(self.drop(ctx_attn))

        if mask is None:
            mean_h = h2a.mean(dim=1)
            max_h = h2a.max(dim=1).values
        else:
            mf = mask.unsqueeze(-1).float()
            denom = mf.sum(dim=1).clamp_min(1.0)
            mean_h = (h2a * mf).sum(dim=1) / denom
            neg_inf = torch.full_like(h2a, -1e9)
            max_h = torch.where(mask.unsqueeze(-1), h2a, neg_inf).max(dim=1).values

        ctx_in = torch.cat([mean_h, max_h], dim=-1)
        ctx_add = self.ctx_proj(ctx_in).unsqueeze(1)

        h3 = F.silu(self.fc3(h2a) + ctx_add) + h2a
        q_values = self.value_head(h3).squeeze(-1)
        outcome_logits = self.outcome_head(self.drop(h3))

        sh = F.silu(self.state_fc(ctx_in))
        state_value = self.state_head(sh).squeeze(-1)
        return q_values, outcome_logits, state_value

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            q, lg, _sv = self.forward_set(x.unsqueeze(1))
            return q.squeeze(1), lg.squeeze(1)
        return self.forward_set(x)

    def load_from_json_dict(self, payload: dict) -> Tuple[np.ndarray, np.ndarray]:
        layers = payload["layers"]
        with torch.no_grad():
            for py_name, js_name in [
                ("fc1", "fc1"),
                ("fc2", "fc2"),
                ("attn_q", "attnQ"),
                ("attn_k", "attnK"),
                ("attn_v", "attnV"),
                ("attn_out", "attnOut"),
                ("fc3", "fc3"),
                ("ctx_proj", "ctxProj"),
                ("value_head", "valueHead"),
                ("outcome_head", "outcomeHead"),
                ("state_fc", "stateFc"),
                ("state_head", "stateHead"),
            ]:
                layer = getattr(self, py_name)
                layer.weight.copy_(torch.tensor(layers[js_name]["weight"], dtype=torch.float32))
                layer.bias.copy_(torch.tensor(layers[js_name]["bias"], dtype=torch.float32))
            self.attn_norm.weight.copy_(torch.tensor(layers["attnNorm"]["weight"], dtype=torch.float32))
            self.attn_norm.bias.copy_(torch.tensor(layers["attnNorm"]["bias"], dtype=torch.float32))
        mean = np.asarray(payload["featureMean"], dtype=np.float32)
        std = np.asarray(payload["featureStd"], dtype=np.float32)
        return mean, std

    def export_numpy_weights(self, mean: np.ndarray, std: np.ndarray) -> dict:
        def pack(layer: nn.Linear) -> dict:
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            return {
                "weight": w,
                "weight_T": np.ascontiguousarray(w.T),
                "bias": b,
            }

        def pack_ln(ln: nn.LayerNorm) -> dict:
            return {
                "weight": ln.weight.detach().cpu().numpy().astype(np.float32),
                "bias": ln.bias.detach().cpu().numpy().astype(np.float32),
            }

        m = mean.astype(np.float32)
        s = std.astype(np.float32)
        inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "attn_dim": self.attn_dim,
            "attn_heads": self.attn_heads,
            "state_hidden": self.state_hidden,
            "has_ctx": True,
            "has_mha": True,
            "mean": m,
            "std": s,
            "inv_std": inv_s,
            "fc1": pack(self.fc1),
            "fc2": pack(self.fc2),
            "attn_norm": pack_ln(self.attn_norm),
            "attn_q": pack(self.attn_q),
            "attn_k": pack(self.attn_k),
            "attn_v": pack(self.attn_v),
            "attn_out": pack(self.attn_out),
            "ctx_proj": pack(self.ctx_proj),
            "fc3": pack(self.fc3),
            "value_head": pack(self.value_head),
            "outcome_head": pack(self.outcome_head),
            "state_fc": pack(self.state_fc),
            "state_head": pack(self.state_head),
        }


class PerfectOracleCritic(nn.Module):
    """
    PerfectDou CTDE Centralized Oracle Critic V_oracle(all_4_hands, trick_state).
    Trained centrally on full 4-player hands (120D) to supply ultra-low-variance
    counterfactual advantages to the private-info policy network!
    """

    def __init__(self, input_dim: int = ORACLE_DIM, hidden_dim: int = 512, dropout: float = 0.15):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.outcome_head = nn.Linear(hidden_dim, 6)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(self.drop(h1))) + h1
        h3 = F.silu(self.fc3(self.drop(h2))) + h2
        v = self.value_head(h3).squeeze(-1)
        logits = self.outcome_head(self.drop(h3))
        return v, logits

    def export_numpy_weights(self, mean: np.ndarray, std: np.ndarray) -> dict:
        def pack(layer: nn.Linear) -> dict:
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            return {"weight": w, "weight_T": np.ascontiguousarray(w.T), "bias": b}

        m = mean.astype(np.float32)
        s = std.astype(np.float32)
        inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "has_ctx": False,
            "has_mha": False,
            "mean": m,
            "std": s,
            "inv_std": inv_s,
            "fc1": pack(self.fc1),
            "fc2": pack(self.fc2),
            "fc3": pack(self.fc3),
            "value_head": pack(self.value_head),
            "outcome_head": pack(self.outcome_head),
        }


class WorldValueNet(nn.Module):
    """
    Compact 2-layer Residual MLP (120 -> 256 -> 256 -> 1, ~97k params, ~20us in TS)
    distilled from PerfectOracleCritic for ultra-fast PIMC alpha-beta determinized-world leaf eval.
    Only ever called on belief-sampled determinized worlds at test time (zero hidden-hand leakage).
    """

    def __init__(self, input_dim: int = ORACLE_DIM, hidden_dim: int = 192, dropout: float = 0.05):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(self.drop(h1))) + h1
        return self.value_head(h2).squeeze(-1)

    def load_from_json_dict(self, payload: dict) -> Tuple[np.ndarray, np.ndarray]:
        layers = payload["layers"]
        with torch.no_grad():
            for py_name, js_name in [
                ("fc1", "worldFc1"),
                ("fc2", "worldFc2"),
                ("value_head", "worldHead"),
            ]:
                layer = getattr(self, py_name)
                layer.weight.copy_(torch.tensor(layers[js_name]["weight"], dtype=torch.float32))
                layer.bias.copy_(torch.tensor(layers[js_name]["bias"], dtype=torch.float32))
        mean = np.asarray(payload["worldFeatureMean"], dtype=np.float32)
        std = np.asarray(payload["worldFeatureStd"], dtype=np.float32)
        return mean, std

    def export_numpy_weights(self, mean: np.ndarray, std: np.ndarray) -> dict:
        def pack(layer: nn.Linear) -> dict:
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            return {"weight": w, "weight_T": np.ascontiguousarray(w.T), "bias": b}

        m = mean.astype(np.float32)
        s = std.astype(np.float32)
        inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "mean": m,
            "std": s,
            "inv_std": inv_s,
            "fc1": pack(self.fc1),
            "fc2": pack(self.fc2),
            "value_head": pack(self.value_head),
        }


def json_to_numpy_weights(source: Union[dict, str, Path]) -> dict:
    """Convert a v4, v5, or v6 weights.json dict or file path directly into fast pure-NumPy inference weights."""
    if isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    else:
        payload = source

    def pack(d: Dict[str, list]) -> dict:
        w = np.asarray(d["weight"], dtype=np.float32)
        b = np.asarray(d["bias"], dtype=np.float32)
        return {
            "weight": w,
            "weight_T": np.ascontiguousarray(w.T),
            "bias": b,
        }

    def pack_ln(d: Dict[str, list]) -> dict:
        return {
            "weight": np.asarray(d["weight"], dtype=np.float32),
            "bias": np.asarray(d["bias"], dtype=np.float32),
        }

    m = np.asarray(payload["featureMean"], dtype=np.float32)
    s = np.asarray(payload["featureStd"], dtype=np.float32)
    inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
    layers = payload["layers"]
    has_ctx = "ctxProj" in layers
    has_mha = "attnQ" in layers
    out = {
        "input_dim": int(payload["inputDim"]),
        "hidden_dim": int(payload["hiddenDim"]),
        "has_ctx": has_ctx,
        "has_mha": has_mha,
        "mean": m,
        "std": s,
        "inv_std": inv_s,
        "fc1": pack(layers["fc1"]),
        "fc2": pack(layers["fc2"]),
        "fc3": pack(layers["fc3"]),
        "value_head": pack(layers["valueHead"]),
        "outcome_head": pack(layers["outcomeHead"]),
    }
    if has_ctx:
        out["ctx_proj"] = pack(layers["ctxProj"])
        out["state_fc"] = pack(layers["stateFc"])
        out["state_head"] = pack(layers["stateHead"])
    if has_mha:
        out["attn_dim"] = int(payload.get("attnDim", len(layers["attnQ"]["bias"])))
        out["attn_heads"] = int(payload.get("attnHeads", 4))
        out["attn_norm"] = pack_ln(layers["attnNorm"])
        out["attn_q"] = pack(layers["attnQ"])
        out["attn_k"] = pack(layers["attnK"])
        out["attn_v"] = pack(layers["attnV"])
        out["attn_out"] = pack(layers["attnOut"])
    if "worldFc1" in layers and "worldFeatureMean" in payload:
        wm = np.asarray(payload["worldFeatureMean"], dtype=np.float32)
        ws = np.asarray(payload["worldFeatureStd"], dtype=np.float32)
        out["world"] = {
            "input_dim": int(payload.get("worldInputDim", len(wm))),
            "hidden_dim": len(layers["worldFc1"]["bias"]),
            "mean": wm,
            "std": ws,
            "inv_std": (1.0 / np.where(ws > 1e-6, ws, 1.0)).astype(np.float32),
            "fc1": pack(layers["worldFc1"]),
            "fc2": pack(layers["worldFc2"]),
            "value_head": pack(layers["worldHead"]),
        }
    return out


def quantize_numpy_weights(w: dict, decimals: int = 4) -> dict:
    """Apply exact JSON decimal rounding to numpy weights so held-out eval matches exported weights 1:1."""
    def q_arr(arr: np.ndarray) -> np.ndarray:
        return np.round(arr.astype(np.float64), decimals).astype(np.float32)

    def q_layer(layer: dict) -> dict:
        qw = q_arr(layer["weight"])
        qb = q_arr(layer["bias"])
        return {
            "weight": qw,
            "weight_T": np.ascontiguousarray(qw.T),
            "bias": qb,
        }

    def q_ln(ln: dict) -> dict:
        return {"weight": q_arr(ln["weight"]), "bias": q_arr(ln["bias"])}

    m = q_arr(w["mean"])
    s = q_arr(w["std"])
    inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
    out = {
        "input_dim": w.get("input_dim", len(m)),
        "hidden_dim": w.get("hidden_dim", len(w["fc1"]["bias"])),
        "has_ctx": bool(w.get("has_ctx", False)),
        "has_mha": bool(w.get("has_mha", False)),
        "mean": m,
        "std": s,
        "inv_std": inv_s,
        "fc1": q_layer(w["fc1"]),
        "fc2": q_layer(w["fc2"]),
        "fc3": q_layer(w["fc3"]),
        "value_head": q_layer(w["value_head"]),
        "outcome_head": q_layer(w["outcome_head"]),
    }
    if out["has_ctx"]:
        out["ctx_proj"] = q_layer(w["ctx_proj"])
        out["state_fc"] = q_layer(w["state_fc"])
        out["state_head"] = q_layer(w["state_head"])
    if out["has_mha"]:
        out["attn_dim"] = int(w["attn_dim"])
        out["attn_heads"] = int(w["attn_heads"])
        out["attn_norm"] = q_ln(w["attn_norm"])
        out["attn_q"] = q_layer(w["attn_q"])
        out["attn_k"] = q_layer(w["attn_k"])
        out["attn_v"] = q_layer(w["attn_v"])
        out["attn_out"] = q_layer(w["attn_out"])
    if "world" in w and w["world"] is not None:
        ww = w["world"]
        wm = q_arr(ww["mean"])
        ws = q_arr(ww["std"])
        out["world"] = {
            "input_dim": ww.get("input_dim", len(wm)),
            "hidden_dim": ww.get("hidden_dim", len(ww["fc1"]["bias"])),
            "mean": wm,
            "std": ws,
            "inv_std": (1.0 / np.where(ws > 1e-6, ws, 1.0)).astype(np.float32),
            "fc1": q_layer(ww["fc1"]),
            "fc2": q_layer(ww["fc2"]),
            "value_head": q_layer(ww["value_head"]),
        }
    return out


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def numpy_batch_q_values(features: np.ndarray, w: dict) -> np.ndarray:
    """
    Ultra-fast pure-NumPy inference for v4 (128D), v5 (192D Set-Context), AND v6 (224D Multi-Head Attention).
    When `w["has_ctx"]` is True, `features` [M, D] is treated as the full candidate set for one state!
    """
    in_dim = w.get("input_dim", len(w["mean"]))
    feats = features[:, :in_dim] if features.shape[1] > in_dim else features
    x = (feats - w["mean"]) * w["inv_std"]
    h1 = _silu_np(x @ w["fc1"]["weight_T"] + w["fc1"]["bias"])
    h2 = _silu_np(h1 @ w["fc2"]["weight_T"] + w["fc2"]["bias"]) + h1

    if w.get("has_mha", False):
        mu = h2.mean(axis=-1, keepdims=True)
        var = ((h2 - mu) ** 2).mean(axis=-1, keepdims=True)
        hn = (h2 - mu) / np.sqrt(var + 1e-5) * w["attn_norm"]["weight"] + w["attn_norm"]["bias"]
        m_len = h2.shape[0]
        if m_len == 1:
            ctx_attn = hn @ w["attn_v"]["weight_T"] + w["attn_v"]["bias"]
        else:
            n_heads = w["attn_heads"]
            d_head = w["attn_dim"] // n_heads
            q = (hn @ w["attn_q"]["weight_T"] + w["attn_q"]["bias"]).reshape(m_len, n_heads, d_head).transpose(1, 0, 2)
            k = (hn @ w["attn_k"]["weight_T"] + w["attn_k"]["bias"]).reshape(m_len, n_heads, d_head).transpose(1, 0, 2)
            v = (hn @ w["attn_v"]["weight_T"] + w["attn_v"]["bias"]).reshape(m_len, n_heads, d_head).transpose(1, 0, 2)
            scale = 1.0 / math.sqrt(d_head)
            scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
            scores = scores - scores.max(axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            attn = exp_s / exp_s.sum(axis=-1, keepdims=True)
            ctx_attn = np.matmul(attn, v).transpose(1, 0, 2).reshape(m_len, n_heads * d_head)
        h2 = h2 + (ctx_attn @ w["attn_out"]["weight_T"] + w["attn_out"]["bias"])

    if w.get("has_ctx", False):
        ctx_in = np.concatenate([h2.mean(axis=0), h2.max(axis=0)], axis=0)
        ctx_add = ctx_in @ w["ctx_proj"]["weight_T"] + w["ctx_proj"]["bias"]
        h3 = _silu_np(h2 @ w["fc3"]["weight_T"] + w["fc3"]["bias"] + ctx_add) + h2
    else:
        h3 = _silu_np(h2 @ w["fc3"]["weight_T"] + w["fc3"]["bias"]) + h2

    q = (h3 @ w["value_head"]["weight_T"] + w["value_head"]["bias"]).squeeze(-1)
    return q


def numpy_oracle_values(oracle_feats: np.ndarray, w: dict) -> np.ndarray:
    """Fast pure-NumPy batch inference for PerfectOracleCritic [N, ORACLE_DIM] -> [N]."""
    x = (oracle_feats - w["mean"]) * w["inv_std"]
    h1 = _silu_np(x @ w["fc1"]["weight_T"] + w["fc1"]["bias"])
    h2 = _silu_np(h1 @ w["fc2"]["weight_T"] + w["fc2"]["bias"]) + h1
    h3 = _silu_np(h2 @ w["fc3"]["weight_T"] + w["fc3"]["bias"]) + h2
    return (h3 @ w["value_head"]["weight_T"] + w["value_head"]["bias"]).squeeze(-1)


def numpy_world_values(world_feats: np.ndarray, w: dict) -> np.ndarray:
    """Fast pure-NumPy batch inference for compact WorldValueNet [N, ORACLE_DIM] -> [N]."""
    x = (world_feats - w["mean"]) * w["inv_std"]
    h1 = _silu_np(x @ w["fc1"]["weight_T"] + w["fc1"]["bias"])
    h2 = _silu_np(h1 @ w["fc2"]["weight_T"] + w["fc2"]["bias"]) + h1
    return (h2 @ w["value_head"]["weight_T"] + w["value_head"]["bias"]).squeeze(-1)
