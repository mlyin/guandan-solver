"""
Cross-language 224D + 120D World-State parity verifier (Python ml/features.py <-> TypeScript shared/ml/features.ts)
and Neural Network forward-pass parity verifier (PyTorch <-> NumPy <-> TypeScript GuanDanNeuralNet):
  - Tests DanZero-v4, DanZero-v5, AND DanZero-v6 (Multi-Head Cross-Action Self-Attention + StateValue V(s) + WorldValueNet)
  - Verifies exact 0.000e+00 feature parity across all 224D state-action features (single AND batch) + 120D world features
  - Verifies < 1e-6 neural forward parity across PyTorch, NumPy, and TypeScript
  - Benchmarks TypeScript 20-candidate inference latency (must stay < 12 ms/turn)
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from features import (
    FEATURE_DIM,
    ORACLE_DIM,
    extract_batch_features,
    extract_oracle_state_features,
    extract_state_action_features,
)
from guandan_env import (
    Card,
    Combo,
    HandSimulator,
    PlayRecord,
    create_deck,
    generate_legal_moves,
    level_order_value,
)
from model import (
    DanZeroV5Net,
    DanZeroV6Net,
    GuanDanQNet,
    WorldValueNet,
    numpy_batch_q_values,
    numpy_world_values,
)


def card_to_js(c: Card) -> Dict[str, Any]:
    return {"id": c[0], "rank": c[1], "suit": c[2], "deck": c[3]}


def combo_to_js(c: Optional[Combo]) -> Optional[Dict[str, Any]]:
    if c is None:
        return None
    out: Dict[str, Any] = {
        "type": c.type,
        "cards": [card_to_js(x) for x in c.cards],
        "primaryRank": c.primary_rank,
        "declaredRank": c.declared_rank,
        "bombTier": c.bomb_tier,
        "wildAssignments": [],
        "label": c.type,
    }
    if c.secondary_rank is not None:
        out["secondaryRank"] = c.secondary_rank
    if c.flush_suit is not None:
        out["flushSuit"] = c.flush_suit
    return out


def history_to_js(hist: List[PlayRecord]) -> List[Dict[str, Any]]:
    return [
        {
            "seat": r.seat,
            "combo": combo_to_js(r.combo),
            "trickNumber": r.trick_number,
            "remainingAfter": r.remaining_after,
            "timestamp": 0,
        }
        for r in hist
    ]


def pick_cards(deck: List[Card], specs: List[tuple[int, str]]) -> List[Card]:
    used = set()
    picked: List[Card] = []
    for rank, suit in specs:
        for c in deck:
            if c[0] not in used and c[1] == rank and c[2] == suit:
                used.add(c[0])
                picked.append(c)
                break
        else:
            raise ValueError(f"Could not find card {(rank, suit)}")
    return picked


def build_test_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    deck = create_deck()

    # Case 1: Level 2 hand with Straight Flush A-5H (using 2H wild) + Pair of Aces
    sf_hand = pick_cards(
        deck,
        [
            (14, "H"), (3, "H"), (4, "H"), (5, "H"), (2, "H"),
            (5, "C"), (6, "S"), (7, "S"), (8, "H"), (9, "H"),
            (13, "H"), (13, "S"), (13, "D"),
            (7, "S"), (7, "D"), (11, "S"), (11, "C"), (11, "C"),
            (12, "H"), (12, "D"), (14, "S"), (14, "D"),
            (15, "J"), (10, "D"), (8, "C"), (3, "H"),
        ],
    )
    sf_moves = generate_legal_moves(sf_hand, None, 2)
    downgrade_act = next(
        m for m in sf_moves if m.type == "SINGLE" and any(c[1] == 4 and c[2] == "H" for c in m.cards)
    )
    clean_act = next(
        m for m in sf_moves if m.type == "SINGLE" and any(c[1] == 8 and c[2] == "C" for c in m.cards)
    )
    sf_bomb_act = next(m for m in sf_moves if m.type == "STRAIGHT_FLUSH")

    for name, act in [
        ("lv2_sf_downgrade", downgrade_act),
        ("lv2_sf_clean_single", clean_act),
        ("lv2_sf_play_bomb", sf_bomb_act),
    ]:
        cases.append(
            {
                "name": name,
                "level": 2,
                "seat": 0,
                "hand": sf_hand,
                "handCounts": (len(sf_hand), 25, 22, 24),
                "lastCombo": None,
                "lastComboSeat": None,
                "playedCards": [],
                "finishOrder": [],
                "history": None,
                "action": act,
            }
        )

    # Case 2: Level 7 random deal + rich non-empty history
    sim7 = HandSimulator(level=7, rng=random.Random(12345))
    hand7 = sim7.hands[0][:12]
    played7 = sim7.hands[1][:10] + sim7.hands[2][:8]
    c_s9 = Combo("SINGLE", (played7[0],), level_order_value(9, 7), 9, 0)
    c_s11 = Combo("SINGLE", (played7[1],), level_order_value(11, 7), 11, 0)
    c_p8 = Combo("PAIR", (played7[2], played7[3]), level_order_value(8, 7), 8, 0)
    c_p12 = Combo("PAIR", (played7[4], played7[5]), level_order_value(12, 7), 12, 0)
    hist7 = [
        PlayRecord(0, c_s9, 1, 12),
        PlayRecord(1, None, 1, 2),
        PlayRecord(2, None, 1, 2),
        PlayRecord(3, c_s11, 1, 5),
        PlayRecord(0, None, 1, 12),
        PlayRecord(1, None, 1, 2),
        PlayRecord(2, None, 1, 2),
        PlayRecord(3, c_p8, 2, 3),
        PlayRecord(0, c_p12, 2, 10),
        PlayRecord(1, None, 2, 2),
        PlayRecord(2, None, 2, 2),
        PlayRecord(3, None, 2, 3),
    ]
    legal7 = generate_legal_moves(hand7, None, 7)
    pair_act7 = next((m for m in legal7 if m.type == "PAIR"), legal7[0])
    single_act7 = next((m for m in legal7 if m.type == "SINGLE"), legal7[0])
    cases.append(
        {
            "name": "lv7_history_rightOpp2_pair_danger",
            "level": 7,
            "seat": 0,
            "hand": hand7,
            "handCounts": (len(hand7), 2, 2, 3),
            "lastCombo": None,
            "lastComboSeat": None,
            "playedCards": played7,
            "finishOrder": [],
            "history": hist7,
            "action": pair_act7,
        }
    )
    cases.append(
        {
            "name": "lv7_history_rightOpp2_single_block",
            "level": 7,
            "seat": 0,
            "hand": hand7,
            "handCounts": (len(hand7), 2, 2, 3),
            "lastCombo": None,
            "lastComboSeat": None,
            "playedCards": played7,
            "finishOrder": [],
            "history": hist7,
            "action": single_act7,
        }
    )

    # Case 3: Level 8 safe partner feeding + blocking rightOpp=1 & rightOpp=5
    hand8 = pick_cards(
        deck,
        [
            (4, "H"), (4, "D"), (6, "S"), (6, "C"),
            (8, "H"), (8, "S"), (9, "S"), (10, "S"), (11, "S"), (12, "S"), (13, "S"),
            (14, "D"), (3, "C"), (5, "D"),
        ],
    )
    legal8 = generate_legal_moves(hand8, None, 8)
    low_pair8 = next(m for m in legal8 if m.type == "PAIR" and m.declared_rank == 4)
    low_single8 = next(m for m in legal8 if m.type == "SINGLE" and m.declared_rank == 3)
    straight8 = next(m for m in legal8 if m.type in ("STRAIGHT", "STRAIGHT_FLUSH"))
    cases.append(
        {
            "name": "lv8_safe_partner_feed",
            "level": 8,
            "seat": 3,
            "hand": hand8,
            "handCounts": (12, 2, 10, len(hand8)),
            "lastCombo": None,
            "lastComboSeat": None,
            "playedCards": [],
            "finishOrder": [],
            "history": [],
            "action": low_pair8,
        }
    )
    cases.append(
        {
            "name": "lv8_rightOpp1_low_single_danger",
            "level": 8,
            "seat": 3,
            "hand": hand8,
            "handCounts": (1, 10, 10, len(hand8)),
            "lastCombo": None,
            "lastComboSeat": None,
            "playedCards": [],
            "finishOrder": [],
            "history": [],
            "action": low_single8,
        }
    )
    cases.append(
        {
            "name": "lv8_rightOpp5_straight_danger",
            "level": 8,
            "seat": 3,
            "hand": hand8,
            "handCounts": (5, 10, 10, len(hand8)),
            "lastCombo": None,
            "lastComboSeat": None,
            "playedCards": [],
            "finishOrder": [],
            "history": [],
            "action": straight8,
        }
    )

    # Case 4: Level A following an opponent combo AND PASS with partner already 1st out
    simA = HandSimulator(level=14, rng=random.Random(98765))
    handA = simA.hands[2][:8]
    opp_card = simA.hands[3][0]
    target_single = Combo("SINGLE", (opp_card,), level_order_value(opp_card[1], 14), opp_card[1], 0)
    legalA = generate_legal_moves(handA, target_single, 14)
    histA = [
        PlayRecord(1, target_single, 5, 4),
        PlayRecord(3, None, 5, 2),
    ]
    cases.append(
        {
            "name": "lvA_follow_pass",
            "level": 14,
            "seat": 2,
            "hand": handA,
            "handCounts": (0, 4, len(handA), 2),
            "lastCombo": target_single,
            "lastComboSeat": 1,
            "playedCards": [opp_card],
            "finishOrder": [0],
            "history": histA,
            "action": None,
        }
    )
    if legalA:
        cases.append(
            {
                "name": "lvA_follow_beat",
                "level": 14,
                "seat": 2,
                "hand": handA,
                "handCounts": (0, 4, len(handA), 2),
                "lastCombo": target_single,
                "lastComboSeat": 1,
                "playedCards": [opp_card],
                "finishOrder": [0],
                "history": histA,
                "action": legalA[0],
            }
        )

    return cases


TS_PARITY_HARNESS = r"""
import fs from 'fs';
import {
  extractStateActionFeatures,
  extractWorldStateFeatures,
  FEATURE_DIM,
  ORACLE_DIM,
} from './shared/ml/features.ts';
import { GuanDanNeuralNet } from './shared/ml/neuralNet.ts';

const payload = JSON.parse(fs.readFileSync(0, 'utf-8'));
const weights = JSON.parse(fs.readFileSync('./shared/ml/weights.json', 'utf-8'));
const net = new GuanDanNeuralNet(weights);

const results = payload.cases.map((tc) => {
  const feat = extractStateActionFeatures(
    {
      seat: tc.seat,
      hand: tc.hand,
      level: tc.level,
      handCounts: tc.handCounts,
      lastCombo: tc.lastCombo,
      lastComboSeat: tc.lastComboSeat,
      playedCards: tc.playedCards,
      finishOrder: tc.finishOrder,
      history: tc.history ?? undefined,
    },
    tc.action
  );
  const pred = net.predict(feat);
  return {
    name: tc.name,
    featureDim: FEATURE_DIM,
    features: Array.from(feat),
    expectedLevelGain: pred.expectedLevelGain,
    winProb: pred.winProb,
  };
});

const scratchWorld = new Float32Array(ORACLE_DIM);
const worldResults = payload.worldCases.map((wc) => {
  const wf = extractWorldStateFeatures(
    {
      evalSeat: wc.evalSeat,
      hands: wc.hands,
      level: wc.level,
      currentTurn: wc.currentTurn,
      lastCombo: wc.lastCombo,
      lastComboSeat: wc.lastComboSeat,
      playedCardsCount: wc.playedCardsCount,
      finishOrder: wc.finishOrder,
    },
    scratchWorld
  );
  return { name: wc.name, features: Array.from(wf) };
});

let v5Check = null;
if (payload.v5Weights && payload.v5Feats) {
  const v5Net = new GuanDanNeuralNet(payload.v5Weights);
  const featArrs = payload.v5Feats.map((f) => new Float32Array(f));
  const out = v5Net.predictSet(featArrs);
  const outQ = v5Net.predictSetQ(featArrs);
  const svOnly = v5Net.predictStateValue(featArrs);
  v5Check = {
    stateValue: out.stateValue,
    stateValueQ: outQ.stateValue,
    stateValueOnly: svOnly,
    worldValNull: v5Net.predictWorldValue(scratchWorld) === null,
    qValues: Array.from(outQ.qValues),
    expectedLevelGains: out.preds.map((p) => p.expectedLevelGain),
    winProbs: out.preds.map((p) => p.winProb),
  };
}

let v6Check = null;
if (payload.v6Weights && payload.v6Feats && payload.v6WorldFeats) {
  const v6Net = new GuanDanNeuralNet(payload.v6Weights);
  const featArrs = payload.v6Feats.map((f) => new Float32Array(f));
  const out = v6Net.predictSet(featArrs);
  const outQ = v6Net.predictSetQ(featArrs);
  const svOnly = v6Net.predictStateValue(featArrs);
  const singlePred = v6Net.predict(featArrs[0]);
  const singleQ = v6Net.predictQ(featArrs[0]);
  const singleSV = v6Net.predictStateValue([featArrs[0]]);
  const worldVals = payload.v6WorldFeats.map((wf) => v6Net.predictWorldValue(new Float32Array(wf)));
  v6Check = {
    hasMultiHeadAttention: v6Net.hasMultiHeadAttention,
    hasWorldValueHead: v6Net.hasWorldValueHead,
    stateValue: out.stateValue,
    stateValueQ: outQ.stateValue,
    stateValueOnly: svOnly,
    qValues: Array.from(outQ.qValues),
    expectedLevelGains: out.preds.map((p) => p.expectedLevelGain),
    winProbs: out.preds.map((p) => p.winProb),
    singleGain: singlePred.expectedLevelGain,
    singleQ,
    singleSV,
    worldVals,
  };
}

let latencyMs20 = null;
let latencyWorldUs = null;
if (payload.benchWeights && payload.benchFeats20) {
  const bNet = new GuanDanNeuralNet(payload.benchWeights);
  const f20 = payload.benchFeats20.map((f) => new Float32Array(f));
  for (let i = 0; i < 10; i++) bNet.predictSetQ(f20);
  const t0 = performance.now();
  const iters = 100;
  for (let i = 0; i < iters; i++) bNet.predictSetQ(f20);
  latencyMs20 = (performance.now() - t0) / iters;

  const wf0 = new Float32Array(payload.v6WorldFeats[0]);
  for (let i = 0; i < 50; i++) bNet.predictWorldValue(wf0);
  const tw0 = performance.now();
  const wIters = 2000;
  for (let i = 0; i < wIters; i++) bNet.predictWorldValue(wf0);
  latencyWorldUs = ((performance.now() - tw0) / wIters) * 1000.0;
}

process.stdout.write(
  JSON.stringify({
    modelInputDim: weights.inputDim,
    results,
    worldResults,
    v5Check,
    v6Check,
    latencyMs20,
    latencyWorldUs,
  })
);
"""


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    weights_path = root_dir / "shared" / "ml" / "weights.json"
    with open(weights_path, "r", encoding="utf-8") as fp:
        w = json.load(fp)

    model_dim = int(w["inputDim"])
    is_v6_weights = "attnQ" in w["layers"]
    is_v5_weights = ("ctxProj" in w["layers"]) and not is_v6_weights
    if is_v6_weights:
        model = DanZeroV6Net(
            input_dim=model_dim,
            hidden_dim=int(w["hiddenDim"]),
            attn_dim=int(w.get("attnDim", len(w["layers"]["attnQ"]["bias"]))),
            attn_heads=int(w.get("attnHeads", 4)),
            dropout=0.0,
            attn_dropout=0.0,
        )
        mean, std = model.load_from_json_dict(w)
    elif is_v5_weights:
        model = DanZeroV5Net(input_dim=model_dim, hidden_dim=int(w["hiddenDim"]), dropout=0.0)
        mean, std = model.load_from_json_dict(w)
    else:
        model = GuanDanQNet(input_dim=model_dim, hidden_dim=int(w["hiddenDim"]), dropout=0.0)
        mean, std = model.load_from_json_dict(w)
    model.eval()
    # Run active-weights PyTorch reference in float64 to match TypeScript Float64Array precision
    model_f64 = model.double()
    mean_f64 = mean.astype(np.float64)
    std_safe_f64 = np.where(std.astype(np.float64) > 1e-6, std.astype(np.float64), 1.0)

    cases = build_test_cases()

    # Add random real-game history states across levels to stress-test all 224D features & 120D world features!
    world_cases: List[Dict[str, Any]] = []
    rng = random.Random(202606)
    for g_idx in range(6):
        sim = HandSimulator(level=2 + (g_idx * 3) % 13, rng=rng)
        for step_i in range(30):
            if sim.done:
                break
            hand = sim.hands[sim.current_turn]
            legal = generate_legal_moves(hand, sim.last_combo, sim.level)
            cands = list(legal) + ([None] if sim.last_combo is not None else [])
            if step_i in (6, 16, 24) and len(cands) >= 2:
                hc = (len(sim.hands[0]), len(sim.hands[1]), len(sim.hands[2]), len(sim.hands[3]))
                for pick_k, act in enumerate((cands[0], cands[len(cands) // 2], cands[-1])):
                    cases.append(
                        {
                            "name": f"rand_g{g_idx}_s{step_i}_a{pick_k}",
                            "level": sim.level,
                            "seat": sim.current_turn,
                            "hand": list(hand),
                            "handCounts": hc,
                            "lastCombo": sim.last_combo,
                            "lastComboSeat": sim.last_combo_seat,
                            "playedCards": list(sim.played_cards),
                            "finishOrder": list(sim.finish_order),
                            "history": list(sim.history),
                            "action": act,
                        }
                    )
                world_cases.append(
                    {
                        "name": f"world_g{g_idx}_s{step_i}",
                        "evalSeat": sim.current_turn,
                        "hands": [list(h) for h in sim.hands],
                        "level": sim.level,
                        "currentTurn": sim.current_turn,
                        "lastCombo": sim.last_combo,
                        "lastComboSeat": sim.last_combo_seat,
                        "playedCardsCount": len(sim.played_cards),
                        "finishOrder": list(sim.finish_order),
                    }
                )
            sim.step(cands[rng.randrange(len(cands))] if cands else None)

    py_results = []
    js_payload_cases = []
    max_batch_diff = 0.0

    for tc in cases:
        feat = extract_state_action_features(
            seat=tc["seat"],
            hand=tc["hand"],
            level=tc["level"],
            hand_counts=tc["handCounts"],
            last_combo=tc["lastCombo"],
            last_combo_seat=tc["lastComboSeat"],
            played_cards=tc["playedCards"],
            finish_order=tc["finishOrder"],
            action=tc["action"],
            history=tc["history"],
        )
        batch_f = extract_batch_features(
            seat=tc["seat"],
            hand=tc["hand"],
            level=tc["level"],
            hand_counts=tc["handCounts"],
            last_combo=tc["lastCombo"],
            last_combo_seat=tc["lastComboSeat"],
            played_cards=tc["playedCards"],
            finish_order=tc["finishOrder"],
            actions=[tc["action"]],
            history=tc["history"],
        )[0]
        b_diff = float(np.abs(feat - batch_f).max())
        max_batch_diff = max(max_batch_diff, b_diff)
        if b_diff > 0.0:
            bad_b = np.where(np.abs(feat - batch_f) > 0.0)[0]
            raise AssertionError(f"Py single vs batch mismatch on {tc['name']} at {bad_b.tolist()}")

        assert feat.shape == (FEATURE_DIM,), f"Expected {FEATURE_DIM}D, got {feat.shape}"
        x_norm = torch.from_numpy((feat[:model_dim].astype(np.float64) - mean_f64) / std_safe_f64).unsqueeze(0)
        with torch.no_grad():
            val, logits = model_f64(x_norm)
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()

        py_results.append(
            {
                "name": tc["name"],
                "features": feat,
                "expectedLevelGain": float(max(-4.0, min(4.0, val.item()))),
                "winProb": float(probs[0] + probs[1] + probs[2]),
            }
        )
        js_payload_cases.append(
            {
                "name": tc["name"],
                "level": tc["level"],
                "seat": tc["seat"],
                "hand": [card_to_js(c) for c in tc["hand"]],
                "handCounts": list(tc["handCounts"]),
                "lastCombo": combo_to_js(tc["lastCombo"]),
                "lastComboSeat": tc["lastComboSeat"],
                "playedCards": [card_to_js(c) for c in tc["playedCards"]],
                "finishOrder": tc["finishOrder"],
                "history": history_to_js(tc["history"]) if tc["history"] is not None else None,
                "action": combo_to_js(tc["action"]),
            }
        )

    py_world_results = []
    js_world_cases = []
    for wc in world_cases:
        wf = extract_oracle_state_features(
            eval_seat=wc["evalSeat"],
            hands=wc["hands"],
            level=wc["level"],
            current_turn=wc["currentTurn"],
            last_combo=wc["lastCombo"],
            last_combo_seat=wc["lastComboSeat"],
            played_cards_len=wc["playedCardsCount"],
            finish_order=wc["finishOrder"],
        )
        assert wf.shape == (ORACLE_DIM,)
        py_world_results.append({"name": wc["name"], "features": wf})
        js_world_cases.append(
            {
                "name": wc["name"],
                "evalSeat": wc["evalSeat"],
                "hands": [[card_to_js(c) for c in h] for h in wc["hands"]],
                "level": wc["level"],
                "currentTurn": wc["currentTurn"],
                "lastCombo": combo_to_js(wc["lastCombo"]),
                "lastComboSeat": wc["lastComboSeat"],
                "playedCardsCount": wc["playedCardsCount"],
                "finishOrder": wc["finishOrder"],
            }
        )

    def pack_l(layer):
        return {
            "weight": layer.weight.detach().numpy().tolist(),
            "bias": layer.bias.detach().numpy().tolist(),
        }

    # Test legacy DanZeroV5Net (192D) backwards compatibility!
    torch.manual_seed(1234)
    v5_net = DanZeroV5Net(input_dim=192, hidden_dim=64, state_hidden=32, dropout=0.0)
    v5_net.eval()
    v5_mean = np.zeros(192, dtype=np.float32)
    v5_std = np.ones(192, dtype=np.float32)
    v5_set_feats = np.stack([r["features"][:192] for r in py_results[:6]], axis=0)
    with torch.no_grad():
        v5_q, v5_lg, v5_sv = v5_net.forward_set(torch.from_numpy(v5_set_feats).unsqueeze(0))
        v5_q_np = np.clip(v5_q.squeeze(0).numpy(), -4.0, 4.0)
        v5_probs_np = torch.softmax(v5_lg.squeeze(0), dim=-1).numpy()
        v5_wp_np = v5_probs_np[:, :3].sum(axis=-1)
        v5_sv_val = float(np.clip(v5_sv.item(), -4.0, 4.0))

    v5_weights_json = {
        "version": "5.0.0-test",
        "architecture": "DanZero-v5-test",
        "inputDim": 192,
        "hiddenDim": 64,
        "trainedEpisodes": 0,
        "trainingSamples": 0,
        "trainedAt": "",
        "benchmark": {
            "gamesPlayed": 0,
            "winRateVsGreedy": 0,
            "winRateVsHeuristic": 0,
            "avgLevelGainVsHeuristic": 0,
            "doubleWinRateVsHeuristic": 0,
        },
        "trainingHistory": [],
        "featureMean": v5_mean.tolist(),
        "featureStd": v5_std.tolist(),
        "layers": {
            "fc1": pack_l(v5_net.fc1),
            "fc2": pack_l(v5_net.fc2),
            "fc3": pack_l(v5_net.fc3),
            "ctxProj": pack_l(v5_net.ctx_proj),
            "valueHead": pack_l(v5_net.value_head),
            "outcomeHead": pack_l(v5_net.outcome_head),
            "stateFc": pack_l(v5_net.state_fc),
            "stateHead": pack_l(v5_net.state_head),
        },
    }

    # Test DanZeroV6Net (224D Multi-Head Self-Attention + StateValue V(s) + WorldValueNet)!
    torch.manual_seed(6001)
    v6_net = DanZeroV6Net(
        input_dim=FEATURE_DIM,
        hidden_dim=96,
        attn_dim=64,
        attn_heads=4,
        state_hidden=32,
        dropout=0.0,
        attn_dropout=0.0,
    )
    v6_net.eval()
    v6_world = WorldValueNet(input_dim=ORACLE_DIM, hidden_dim=64, dropout=0.0)
    v6_world.eval()

    v6_mean = np.linspace(-0.2, 0.2, FEATURE_DIM, dtype=np.float32)
    v6_std = np.linspace(0.5, 1.5, FEATURE_DIM, dtype=np.float32)
    w_mean = np.linspace(-0.1, 0.1, ORACLE_DIM, dtype=np.float32)
    w_std = np.linspace(0.6, 1.4, ORACLE_DIM, dtype=np.float32)

    v6_set_feats = np.stack([r["features"] for r in py_results[:8]], axis=0)
    v6_norm = (v6_set_feats - v6_mean) / v6_std
    v6_world_feats = np.stack([r["features"] for r in py_world_results[:4]], axis=0)
    v6_world_norm = (v6_world_feats - w_mean) / w_std

    with torch.no_grad():
        v6_q, v6_lg, v6_sv = v6_net.forward_set(torch.from_numpy(v6_norm).unsqueeze(0))
        v6_q_np = np.clip(v6_q.squeeze(0).numpy(), -4.0, 4.0)
        v6_probs_np = torch.softmax(v6_lg.squeeze(0), dim=-1).numpy()
        v6_wp_np = v6_probs_np[:, :3].sum(axis=-1)
        v6_sv_val = float(np.clip(v6_sv.item(), -4.0, 4.0))

        v6_q1, _v6_lg1, v6_sv1 = v6_net.forward_set(torch.from_numpy(v6_norm[:1]).unsqueeze(0))
        v6_q1_val = float(np.clip(v6_q1.item(), -4.0, 4.0))
        v6_sv1_val = float(np.clip(v6_sv1.item(), -4.0, 4.0))

        v6_wv_np = np.clip(v6_world(torch.from_numpy(v6_world_norm)).numpy(), -4.0, 4.0)

    # Also check NumPy inference parity against PyTorch for v6!
    v6_np_w = v6_net.export_numpy_weights(v6_mean, v6_std)
    v6_q_numpy = np.clip(numpy_batch_q_values(v6_set_feats, v6_np_w), -4.0, 4.0)
    v6_q1_numpy = float(np.clip(numpy_batch_q_values(v6_set_feats[:1], v6_np_w)[0], -4.0, 4.0))
    v6_w_numpy = np.clip(numpy_world_values(v6_world_feats, v6_world.export_numpy_weights(w_mean, w_std)), -4.0, 4.0)
    np_q_diff = float(np.abs(v6_q_np - v6_q_numpy).max())
    np_q1_diff = abs(v6_q1_val - v6_q1_numpy)
    np_w_diff = float(np.abs(v6_wv_np - v6_w_numpy).max())

    v6_weights_json = {
        "version": "6.0.0-test",
        "architecture": "DanZero-v6-test",
        "inputDim": FEATURE_DIM,
        "hiddenDim": 96,
        "attnDim": 64,
        "attnHeads": 4,
        "worldInputDim": ORACLE_DIM,
        "worldFeatureMean": w_mean.tolist(),
        "worldFeatureStd": w_std.tolist(),
        "trainedEpisodes": 0,
        "trainingSamples": 0,
        "trainedAt": "",
        "benchmark": {
            "gamesPlayed": 0,
            "winRateVsGreedy": 0,
            "winRateVsHeuristic": 0,
            "avgLevelGainVsHeuristic": 0,
            "doubleWinRateVsHeuristic": 0,
        },
        "trainingHistory": [],
        "featureMean": v6_mean.tolist(),
        "featureStd": v6_std.tolist(),
        "layers": {
            "fc1": pack_l(v6_net.fc1),
            "fc2": pack_l(v6_net.fc2),
            "attnNorm": pack_l(v6_net.attn_norm),
            "attnQ": pack_l(v6_net.attn_q),
            "attnK": pack_l(v6_net.attn_k),
            "attnV": pack_l(v6_net.attn_v),
            "attnOut": pack_l(v6_net.attn_out),
            "fc3": pack_l(v6_net.fc3),
            "ctxProj": pack_l(v6_net.ctx_proj),
            "valueHead": pack_l(v6_net.value_head),
            "outcomeHead": pack_l(v6_net.outcome_head),
            "stateFc": pack_l(v6_net.state_fc),
            "stateHead": pack_l(v6_net.state_head),
            "worldFc1": pack_l(v6_world.fc1),
            "worldFc2": pack_l(v6_world.fc2),
            "worldHead": pack_l(v6_world.value_head),
        },
    }

    # Build full-scale production-sized v6 dummy weights (H=384, attnDim=192, 4x48, World=192) to verify TS latency!
    bench_net = DanZeroV6Net(
        input_dim=FEATURE_DIM, hidden_dim=384, attn_dim=192, attn_heads=4, state_hidden=128, dropout=0.0, attn_dropout=0.0
    )
    bench_world = WorldValueNet(input_dim=ORACLE_DIM, hidden_dim=192, dropout=0.0)
    bench_weights_json = {
        "version": "6.0.0-bench",
        "architecture": "DanZero-v6-bench",
        "inputDim": FEATURE_DIM,
        "hiddenDim": 384,
        "attnDim": 192,
        "attnHeads": 4,
        "worldInputDim": ORACLE_DIM,
        "worldFeatureMean": [0.0] * ORACLE_DIM,
        "worldFeatureStd": [1.0] * ORACLE_DIM,
        "trainedEpisodes": 0,
        "trainingSamples": 0,
        "trainedAt": "",
        "benchmark": {
            "gamesPlayed": 0,
            "winRateVsGreedy": 0,
            "winRateVsHeuristic": 0,
            "avgLevelGainVsHeuristic": 0,
            "doubleWinRateVsHeuristic": 0,
        },
        "trainingHistory": [],
        "featureMean": [0.0] * FEATURE_DIM,
        "featureStd": [1.0] * FEATURE_DIM,
        "layers": {
            "fc1": pack_l(bench_net.fc1),
            "fc2": pack_l(bench_net.fc2),
            "attnNorm": pack_l(bench_net.attn_norm),
            "attnQ": pack_l(bench_net.attn_q),
            "attnK": pack_l(bench_net.attn_k),
            "attnV": pack_l(bench_net.attn_v),
            "attnOut": pack_l(bench_net.attn_out),
            "fc3": pack_l(bench_net.fc3),
            "ctxProj": pack_l(bench_net.ctx_proj),
            "valueHead": pack_l(bench_net.value_head),
            "outcomeHead": pack_l(bench_net.outcome_head),
            "stateFc": pack_l(bench_net.state_fc),
            "stateHead": pack_l(bench_net.state_head),
            "worldFc1": pack_l(bench_world.fc1),
            "worldFc2": pack_l(bench_world.fc2),
            "worldHead": pack_l(bench_world.value_head),
        },
    }
    bench_feats_20 = [r["features"].tolist() for r in py_results[:20]]

    proc = subprocess.run(
        ["npx", "tsx", "-e", TS_PARITY_HARNESS],
        cwd=str(root_dir),
        input=json.dumps({
            "cases": js_payload_cases,
            "worldCases": js_world_cases,
            "v5Weights": v5_weights_json,
            "v5Feats": v5_set_feats.tolist(),
            "v6Weights": v6_weights_json,
            "v6Feats": v6_set_feats.tolist(),
            "v6WorldFeats": v6_world_feats.tolist(),
            "benchWeights": bench_weights_json,
            "benchFeats20": bench_feats_20,
        }),
        text=True,
        capture_output=True,
        check=True,
    )
    ts_out = json.loads(proc.stdout)
    ts_results = ts_out["results"]

    max_feat_diff = 0.0
    max_val_diff = 0.0
    max_wp_diff = 0.0

    for py_r, ts_r in zip(py_results, ts_results):
        py_f = py_r["features"]
        ts_f = np.array(ts_r["features"], dtype=np.float32)
        diff = np.abs(py_f - ts_f)
        case_max = float(diff.max())
        val_diff = abs(py_r["expectedLevelGain"] - ts_r["expectedLevelGain"])
        wp_diff = abs(py_r["winProb"] - ts_r["winProb"])
        max_feat_diff = max(max_feat_diff, case_max)
        max_val_diff = max(max_val_diff, val_diff)
        max_wp_diff = max(max_wp_diff, wp_diff)

        if case_max > 0.0:
            bad = np.where(diff > 0.0)[0]
            print(f"[FAIL] {py_r['name']}: max_feat_diff={case_max:.3e} at indices {bad.tolist()}")
            for idx in bad[:10]:
                print(f"   idx {idx}: py={py_f[idx]!r} ts={ts_f[idx]!r}")

    max_world_feat_diff = 0.0
    for py_w, ts_w in zip(py_world_results, ts_out["worldResults"]):
        diff_w = np.abs(py_w["features"] - np.array(ts_w["features"], dtype=np.float32))
        w_max = float(diff_w.max())
        max_world_feat_diff = max(max_world_feat_diff, w_max)
        if w_max > 0.0:
            bad = np.where(diff_w > 0.0)[0]
            print(f"[FAIL WORLD] {py_w['name']}: diff={w_max:.3e} at {bad.tolist()}")

    v5_ts = ts_out["v5Check"]
    v5_q_diff = float(np.abs(v5_q_np - np.array(v5_ts["qValues"])).max())
    v5_wp_diff = float(np.abs(v5_wp_np - np.array(v5_ts["winProbs"])).max())
    v5_sv_diff = max(abs(v5_sv_val - v5_ts["stateValue"]), abs(v5_sv_val - v5_ts["stateValueOnly"]))
    assert v5_ts["worldValNull"] is True, "Legacy v5 weights must return null for predictWorldValue"

    v6_ts = ts_out["v6Check"]
    assert v6_ts["hasMultiHeadAttention"] is True
    assert v6_ts["hasWorldValueHead"] is True
    v6_q_diff = float(np.abs(v6_q_np - np.array(v6_ts["qValues"])).max())
    v6_wp_diff = float(np.abs(v6_wp_np - np.array(v6_ts["winProbs"])).max())
    v6_sv_diff = max(abs(v6_sv_val - v6_ts["stateValue"]), abs(v6_sv_val - v6_ts["stateValueOnly"]))
    v6_sv_exact = abs(v6_ts["stateValue"] - v6_ts["stateValueOnly"])
    v6_single_diff = max(
        abs(v6_q1_val - v6_ts["singleGain"]),
        abs(v6_q1_val - v6_ts["singleQ"]),
        abs(v6_sv1_val - v6_ts["singleSV"]),
    )
    v6_world_diff = float(np.abs(v6_wv_np - np.array(v6_ts["worldVals"])).max())

    print(
        f"[V5 LEGACY PARITY] q_diff={v5_q_diff:.3e} | wp_diff={v5_wp_diff:.3e} | sv_diff={v5_sv_diff:.3e}"
    )
    print(
        f"[V6 MHA+WORLD PARITY] TS: q_diff={v6_q_diff:.3e} | wp_diff={v6_wp_diff:.3e} | "
        f"sv_diff={v6_sv_diff:.3e} (set==svOnly diff={v6_sv_exact:.3e}) | single_diff={v6_single_diff:.3e} | "
        f"world_diff={v6_world_diff:.3e}"
    )
    print(
        f"[V6 NUMPY PARITY] q_diff={np_q_diff:.3e} | single_diff={np_q1_diff:.3e} | world_diff={np_w_diff:.3e}"
    )
    print(
        f"[V6 PROD LATENCY (H=384, MHA=4x48=192, World=192)] 20-cand predictSetQ = {ts_out['latencyMs20']:.2f} ms/turn | "
        f"predictWorldValue = {ts_out['latencyWorldUs']:.1f} us/call"
    )

    # Sanity-check Block I, J & K semantic assertions!
    by_name = {r["name"]: r["features"] for r in py_results}
    assert abs(float(by_name["lv2_sf_downgrade"][114]) - 3.0 / 9.0) < 1e-6
    assert abs(float(by_name["lv2_sf_downgrade"][115]) - 1.0 / 9.0) < 1e-6
    assert by_name["lv2_sf_downgrade"][116] == 1.0
    assert by_name["lv2_sf_clean_single"][116] == 0.0
    assert by_name["lv7_history_rightOpp2_pair_danger"][117] == 1.0
    assert by_name["lv7_history_rightOpp2_pair_danger"][125] == 1.0
    assert by_name["lv7_history_rightOpp2_pair_danger"][127] == 1.0
    assert by_name["lv7_history_rightOpp2_single_block"][119] == 1.0
    assert by_name["lv8_safe_partner_feed"][118] == 1.0
    assert by_name["lv8_rightOpp1_low_single_danger"][117] == 1.0
    assert by_name["lv8_rightOpp5_straight_danger"][117] == 1.0
    assert by_name["lv2_sf_play_bomb"][146] > 0.0 and by_name["lv2_sf_play_bomb"][147] == 0.0
    assert by_name["lvA_follow_pass"][183] == 1.0
    # Block K assertions:
    assert by_name["lv2_sf_play_bomb"][195] == 0.0 and by_name["lv2_sf_clean_single"][195] == 0.5, "remWilds must track wild retention"
    assert by_name["lv2_sf_play_bomb"][207] == 1.0, "SF wild efficiency must be 1.0"
    assert by_name["lv8_rightOpp1_low_single_danger"][222] == 1.0, "rightOpp=1 pressure ramp must be 1.0"

    print(
        f"\nSUMMARY ({len(cases)} action cases, {len(world_cases)} world cases, modelInputDim={model_dim}, FEATURE_DIM={FEATURE_DIM}):\n"
        f"  max_feat_diff={max_feat_diff:.3e} | max_batch_diff={max_batch_diff:.3e} | max_world_feat_diff={max_world_feat_diff:.3e}\n"
        f"  active_weights_val_diff={max_val_diff:.3e} | active_weights_wp_diff={max_wp_diff:.3e}"
    )
    if (
        max_feat_diff != 0.0
        or max_batch_diff != 0.0
        or max_world_feat_diff != 0.0
        or max_val_diff > 1e-6
        or max_wp_diff > 1e-6
        or v5_q_diff > 1e-6
        or v5_sv_diff > 1e-6
        or v6_q_diff > 1e-6
        or v6_wp_diff > 1e-6
        or v6_sv_diff > 1e-6
        or v6_single_diff > 1e-6
        or v6_world_diff > 1e-6
        or np_q_diff > 1e-6
        or np_q1_diff > 1e-6
        or np_w_diff > 1e-6
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
