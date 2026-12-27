"""
DanZero-v4 Residual MLP Q-Network + Calibrated 6-Outcome Network in PyTorch.
Matches shared/ml/neuralNet.ts forward pass 1:1 (Dropout is active only during training).
Architecture: 128 -> 256 -> 256 -> 256 -> Q(1) + OutcomeLogits(6).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import FEATURE_DIM


class GuanDanQNet(nn.Module):
    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 256, dropout: float = 0.05):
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
        """Initialize network weights & normalization stats directly from a weights.json dict."""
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
    """Convert a weights.json dict or file path directly into fast pure-NumPy inference weights."""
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
    return {
        "mean": m,
        "std": s,
        "inv_std": inv_s,
        "fc1": pack(layers["fc1"]),
        "fc2": pack(layers["fc2"]),
        "fc3": pack(layers["fc3"]),
        "value_head": pack(layers["valueHead"]),
        "outcome_head": pack(layers["outcomeHead"]),
    }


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
    return {
        "mean": m,
        "std": s,
        "inv_std": inv_s,
        "fc1": q_layer(w["fc1"]),
        "fc2": q_layer(w["fc2"]),
        "fc3": q_layer(w["fc3"]),
        "value_head": q_layer(w["value_head"]),
        "outcome_head": q_layer(w["outcome_head"]),
    }


def numpy_batch_q_values(features: np.ndarray, w: dict) -> np.ndarray:
    """Ultra-fast pure-NumPy batch inference used inside multiprocessing self-play workers."""
    x = (features - w["mean"]) * w["inv_std"]
    h1 = x @ w["fc1"]["weight_T"] + w["fc1"]["bias"]
    h1 = h1 / (1.0 + np.exp(-np.clip(h1, -20.0, 20.0)))
    h2 = h1 @ w["fc2"]["weight_T"] + w["fc2"]["bias"]
    h2 = h2 / (1.0 + np.exp(-np.clip(h2, -20.0, 20.0))) + h1
    h3 = h2 @ w["fc3"]["weight_T"] + w["fc3"]["bias"]
    h3 = h3 / (1.0 + np.exp(-np.clip(h3, -20.0, 20.0))) + h2
    q = (h3 @ w["value_head"]["weight_T"] + w["value_head"]["bias"]).squeeze(-1)
    return q
