"""
Cross-language parity verifier:
Generates a deterministic Guan Dan hand & game state, computes the 96-dim feature vector
and PyTorch neural net prediction in Python, and outputs JSON for TypeScript to verify
exact floating-point parity (< 1e-4 max error).
"""
from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch

from features import extract_state_action_features, partition_hand
from guandan_env import HandSimulator, generate_legal_moves
from model import GuanDanQNet


def main() -> None:
    weights_path = Path(__file__).resolve().parent.parent / "shared" / "ml" / "weights.json"
    with open(weights_path, "r", encoding="utf-8") as fp:
        w = json.load(fp)

    model = GuanDanQNet(input_dim=w["inputDim"], hidden_dim=w["hiddenDim"])
    with torch.no_grad():
        for py_name, js_name in [
            ("fc1", "fc1"),
            ("fc2", "fc2"),
            ("fc3", "fc3"),
            ("value_head", "valueHead"),
            ("outcome_head", "outcomeHead"),
        ]:
            layer = getattr(model, py_name)
            layer.weight.copy_(torch.tensor(w["layers"][js_name]["weight"], dtype=torch.float32))
            layer.bias.copy_(torch.tensor(w["layers"][js_name]["bias"], dtype=torch.float32))
    model.eval()

    mean = np.array(w["featureMean"], dtype=np.float32)
    std = np.array(w["featureStd"], dtype=np.float32)
    std_safe = np.where(std > 1e-6, std, 1.0)

    sim = HandSimulator(level=7, rng=random.Random(12345))
    seat = sim.current_turn
    hand = sim.hands[seat]
    legal = generate_legal_moves(hand, None, sim.level)
    action = legal[0]

    feat = extract_state_action_features(
        seat=seat,
        hand=hand,
        level=sim.level,
        hand_counts=(27, 27, 27, 27),
        last_combo=None,
        last_combo_seat=None,
        played_cards=[],
        finish_order=[],
        action=action,
    )
    x_norm = torch.from_numpy((feat - mean) / std_safe).unsqueeze(0)
    with torch.no_grad():
        val, logits = model(x_norm)
        probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()

    out = {
        "level": sim.level,
        "seat": seat,
        "hand": [{"id": c[0], "rank": c[1], "suit": c[2], "deck": c[3]} for c in hand],
        "action": {
            "type": action.type,
            "cards": [{"id": c[0], "rank": c[1], "suit": c[2], "deck": c[3]} for c in action.cards],
            "primaryRank": action.primary_rank,
            "declaredRank": action.declared_rank,
            "secondaryRank": action.secondary_rank,
            "flushSuit": action.flush_suit,
            "bombTier": action.bomb_tier,
        },
        "features": [float(v) for v in feat],
        "expectedLevelGain": float(max(-4.0, min(4.0, val.item()))),
        "winProb": float(probs[0] + probs[1] + probs[2]),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
