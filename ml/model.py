"""
DanZero-v4 & DanZero-v5 Neural Networks in PyTorch + Fast Pure-NumPy Inference.
Matches shared/ml/neuralNet.ts forward pass 1:1 (Dropout active only during training).

Models:
  1. GuanDanQNet (DanZero-v4): 128 -> 256 -> 256 -> 256 -> Q(1) + OutcomeLogits(6)
  2. DanZeroV5Net (DanZero-v5): 192 -> 384 -> 384 -> [Cross-Action Mean+Max Context Pool] -> 384 -> Q(1) + OutcomeLogits(6) + StateValue V(s)
  3. PerfectOracleCritic (CTDE training-only): 120D perfect-info 4-hand state -> 384 -> 384 -> 384 -> V_oracle(1) + OutcomeLogits(6)
"""
from __future__ import annotations

import json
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
    Scores an entire menu of M legal candidate actions [B, M, 192] (with boolean mask [B, M])
    so every action sees mean+max pooled context of all legal alternatives in the hand!
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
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
        """
        Args:
          x: [B, M, input_dim] normalized state-action features
          mask: optional [B, M] bool tensor (True for valid legal moves)
        Returns:
          q_values: [B, M]
          outcome_logits: [B, M, 6]
          state_value: [B]
        """
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1)) + h1  # [B, M, H]

        if mask is None:
            mean_h2 = h2.mean(dim=1)
            max_h2 = h2.max(dim=1).values
        else:
            mf = mask.unsqueeze(-1).float()  # [B, M, 1]
            denom = mf.sum(dim=1).clamp_min(1.0)
            mean_h2 = (h2 * mf).sum(dim=1) / denom
            neg_inf = torch.full_like(h2, -1e9)
            max_h2 = torch.where(mask.unsqueeze(-1), h2, neg_inf).max(dim=1).values

        ctx_in = torch.cat([mean_h2, max_h2], dim=-1)  # [B, 2H]
        ctx_add = self.ctx_proj(ctx_in).unsqueeze(1)   # [B, 1, H]

        h3 = F.silu(self.fc3(h2) + ctx_add) + h2       # [B, M, H]
        q_values = self.value_head(h3).squeeze(-1)     # [B, M]
        outcome_logits = self.outcome_head(self.drop(h3))  # [B, M, 6]

        sh = F.silu(self.state_fc(ctx_in))
        state_value = self.state_head(sh).squeeze(-1)  # [B]
        return q_values, outcome_logits, state_value

    def forward(self, x: torch.Tensor):
        """Convenience wrapper supporting [B, D] single-action or [B, M, D] set input."""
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


class PerfectOracleCritic(nn.Module):
    """
    PerfectDou CTDE Centralized Oracle Critic V_oracle(all_4_hands, trick_state).
    Trained ONLY during self-play with full 4-player hands visible (120D) to supply
    ultra-low-variance counterfactual advantages to the private-info DanZeroV5Net!
    """

    def __init__(self, input_dim: int = ORACLE_DIM, hidden_dim: int = 384, dropout: float = 0.05):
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
        h2 = F.silu(self.fc2(h1)) + h1
        h3 = F.silu(self.fc3(h2)) + h2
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
            "mean": m,
            "std": s,
            "inv_std": inv_s,
            "fc1": pack(self.fc1),
            "fc2": pack(self.fc2),
            "fc3": pack(self.fc3),
            "value_head": pack(self.value_head),
            "outcome_head": pack(self.outcome_head),
        }


def json_to_numpy_weights(source: Union[dict, str, Path]) -> dict:
    """Convert a v4 or v5 weights.json dict or file path directly into fast pure-NumPy inference weights."""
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

    m = np.asarray(payload["featureMean"], dtype=np.float32)
    s = np.asarray(payload["featureStd"], dtype=np.float32)
    inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
    layers = payload["layers"]
    has_ctx = "ctxProj" in layers
    out = {
        "input_dim": int(payload["inputDim"]),
        "hidden_dim": int(payload["hiddenDim"]),
        "has_ctx": has_ctx,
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

    m = q_arr(w["mean"])
    s = q_arr(w["std"])
    inv_s = (1.0 / np.where(s > 1e-6, s, 1.0)).astype(np.float32)
    out = {
        "input_dim": w.get("input_dim", len(m)),
        "hidden_dim": w.get("hidden_dim", len(w["fc1"]["bias"])),
        "has_ctx": bool(w.get("has_ctx", False)),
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
    return out


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def numpy_batch_q_values(features: np.ndarray, w: dict) -> np.ndarray:
    """
    Ultra-fast pure-NumPy inference for BOTH v4 (128D) and v5 (192D Cross-Action Context ResNet).
    When `w["has_ctx"]` is True, `features` [M, D] is treated as the full candidate set for one state!
    """
    in_dim = w.get("input_dim", len(w["mean"]))
    feats = features[:, :in_dim] if features.shape[1] > in_dim else features
    x = (feats - w["mean"]) * w["inv_std"]
    h1 = _silu_np(x @ w["fc1"]["weight_T"] + w["fc1"]["bias"])
    h2 = _silu_np(h1 @ w["fc2"]["weight_T"] + w["fc2"]["bias"]) + h1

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
