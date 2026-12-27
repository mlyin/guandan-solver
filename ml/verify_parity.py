"""
Cross-language 128D parity verifier (Python ml/features.py <-> TypeScript shared/ml/features.ts):
Tests multiple Pagat Guan Dan scenarios including:
  1. Level 2 opening hand with Straight Flush (A-5H + wild) testing bomb-tier downgrade detection
  2. Level 7 midgame hand with non-empty pass history (single/pair passes + partner yields)
  3. Level 8 seat-order blocking (rightOpp at 1/2/3/5 cards, safe vs unsafe partner feeding, 2-card likelyPair)
  4. Level A endgame following an opponent's combo AND PASS action
  5. Neural network inference parity against shared/ml/weights.json (PyTorch <-> GuanDanNeuralNet TS)

Verifies exact 0.000e+0 feature parity across all 128 dimensions and < 1e-5 neural net parity!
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

from features import FEATURE_DIM, extract_batch_features, extract_state_action_features
from guandan_env import (
    BOMB_TIER,
    Card,
    Combo,
    HandSimulator,
    PlayRecord,
    create_deck,
    generate_legal_moves,
    level_order_value,
)
from model import DanZeroV5Net, GuanDanQNet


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

    # Case 1: Level 2 hand with Straight Flush A-5H (using 2H wild) + Pair of Aces (downgrade test:
    # playing 4H breaks SF A-5H and downgrades Tier-3 SF -> Tier-1 4-Bomb of Aces or Kings!)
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
    # Find single 4H (breaks SF and downgrades to 4-bomb of Aces!) and a clean non-breaking move (e.g. single 8C)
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

    # Case 2: Level 7 random deal + rich non-empty history (single pass, pair pass, partner yield, 2-card likelyPair)
    sim7 = HandSimulator(level=7, rng=random.Random(12345))
    hand7 = sim7.hands[0][:12]
    played7 = sim7.hands[1][:10] + sim7.hands[2][:8]
    c_s9 = Combo("SINGLE", (played7[0],), level_order_value(9, 7), 9, 0)
    c_s11 = Combo("SINGLE", (played7[1],), level_order_value(11, 7), 11, 0)
    c_p8 = Combo("PAIR", (played7[2], played7[3]), level_order_value(8, 7), 8, 0)
    c_p12 = Combo("PAIR", (played7[4], played7[5]), level_order_value(12, 7), 12, 0)
    hist7 = [
        # Trick 1: Seat 0 plays Single 9 -> Seat 1 (rightOpp, 2 cards!) passes -> likelyPair2[1]=True, passedSingle[1]=9!
        PlayRecord(0, c_s9, 1, 12),
        PlayRecord(1, None, 1, 2),
        # Partner Seat 2 yields to Seat 0 (must be ignored!)
        PlayRecord(2, None, 1, 2),
        # Seat 3 (leftOpp) plays Single J -> Seat 0 passes -> Seat 1 passes -> Seat 2 (partner, 2 cards!) passes -> likelyPair2[2]=True!
        PlayRecord(3, c_s11, 1, 5),
        PlayRecord(0, None, 1, 12),
        PlayRecord(1, None, 1, 2),
        PlayRecord(2, None, 1, 2),
        # Trick 2: Seat 3 leads Pair 8 -> Seat 0 plays Pair Q -> Seat 1 passes -> Seat 3 passes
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

    # Case 3: Level 8 safe partner feeding (rightOpp=12, partner=2) + blocking rightOpp=1 & rightOpp=5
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
            "handCounts": (12, 2, 10, len(hand8)),  # rightOpp=0 has 12, partner=1 has 2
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
        PlayRecord(3, None, 5, 2),  # seat 3 (rightOpp of 2) passed at 2 cards!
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
import { extractStateActionFeatures, FEATURE_DIM } from './shared/ml/features.ts';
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

let v5Check = null;
if (payload.v5Weights && payload.v5Feats) {
  const v5Net = new GuanDanNeuralNet(payload.v5Weights);
  const featArrs = payload.v5Feats.map((f) => new Float32Array(f));
  const out = v5Net.predictSet(featArrs);
  const outQ = v5Net.predictSetQ(featArrs);
  v5Check = {
    stateValue: out.stateValue,
    stateValueQ: outQ.stateValue,
    qValues: Array.from(outQ.qValues),
    expectedLevelGains: out.preds.map((p) => p.expectedLevelGain),
    winProbs: out.preds.map((p) => p.winProb),
  };
}

process.stdout.write(JSON.stringify({ modelInputDim: weights.inputDim, results, v5Check }));
"""


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    weights_path = root_dir / "shared" / "ml" / "weights.json"
    with open(weights_path, "r", encoding="utf-8") as fp:
        w = json.load(fp)

    model_dim = int(w["inputDim"])
    is_v5_weights = "ctxProj" in w["layers"]
    if is_v5_weights:
        model = DanZeroV5Net(input_dim=model_dim, hidden_dim=w["hiddenDim"])
        mean, std = model.load_from_json_dict(w)
    else:
        model = GuanDanQNet(input_dim=model_dim, hidden_dim=w["hiddenDim"])
        mean, std = model.load_from_json_dict(w)
    model.eval()
    std_safe = np.where(std > 1e-6, std, 1.0)

    cases = build_test_cases()

    # Add random real-game history states across levels to stress-test all 192D features!
    rng = random.Random(202605)
    for g_idx in range(4):
        sim = HandSimulator(level=2 + (g_idx * 4) % 13, rng=rng)
        for step_i in range(25):
            if sim.done:
                break
            hand = sim.hands[sim.current_turn]
            legal = generate_legal_moves(hand, sim.last_combo, sim.level)
            cands = list(legal) + ([None] if sim.last_combo is not None else [])
            if step_i in (8, 18) and len(cands) >= 2:
                hc = (len(sim.hands[0]), len(sim.hands[1]), len(sim.hands[2]), len(sim.hands[3]))
                for pick_k, act in enumerate((cands[0], cands[-1])):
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
        x_norm = torch.from_numpy((feat[:model_dim] - mean) / std_safe).unsqueeze(0)
        with torch.no_grad():
            val, logits = model(x_norm)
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

    # Also test DanZeroV5Net Cross-Action Set-Context PyTorch <-> TS parity!
    torch.manual_seed(1234)
    v5_net = DanZeroV5Net(input_dim=FEATURE_DIM, hidden_dim=64, state_hidden=32, dropout=0.0)
    v5_net.eval()
    v5_mean = np.zeros(FEATURE_DIM, dtype=np.float32)
    v5_std = np.ones(FEATURE_DIM, dtype=np.float32)
    v5_set_feats = np.stack([r["features"] for r in py_results[:6]], axis=0)
    with torch.no_grad():
        v5_q, v5_lg, v5_sv = v5_net.forward_set(torch.from_numpy(v5_set_feats).unsqueeze(0))
        v5_q_np = np.clip(v5_q.squeeze(0).numpy(), -4.0, 4.0)
        v5_probs_np = torch.softmax(v5_lg.squeeze(0), dim=-1).numpy()
        v5_wp_np = v5_probs_np[:, :3].sum(axis=-1)
        v5_sv_val = float(np.clip(v5_sv.item(), -4.0, 4.0))

    def pack_l(layer):
        return {
            "weight": layer.weight.detach().numpy().tolist(),
            "bias": layer.bias.detach().numpy().tolist(),
        }

    v5_weights_json = {
        "version": "5.0.0-test",
        "architecture": "DanZero-v5-test",
        "inputDim": FEATURE_DIM,
        "hiddenDim": 64,
        "trainedEpisodes": 0,
        "trainingSamples": 0,
        "trainedAt": "",
        "benchmark": {"gamesPlayed": 0, "winRateVsGreedy": 0, "winRateVsHeuristic": 0, "avgLevelGainVsHeuristic": 0, "doubleWinRateVsHeuristic": 0},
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

    proc = subprocess.run(
        ["npx", "tsx", "-e", TS_PARITY_HARNESS],
        cwd=str(root_dir),
        input=json.dumps({
            "cases": js_payload_cases,
            "v5Weights": v5_weights_json,
            "v5Feats": v5_set_feats.tolist(),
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
        else:
            print(
                f"[PASS] {py_r['name']:36s} | 192D feat_diff={case_max:.3e} | "
                f"val_diff={val_diff:.3e} | wp_diff={wp_diff:.3e}"
            )

    v5_ts = ts_out["v5Check"]
    v5_q_diff = float(np.abs(v5_q_np - np.array(v5_ts["qValues"])).max())
    v5_wp_diff = float(np.abs(v5_wp_np - np.array(v5_ts["winProbs"])).max())
    v5_sv_diff = abs(v5_sv_val - v5_ts["stateValue"])
    print(
        f"[V5 SET-CONTEXT PARITY] max_q_diff={v5_q_diff:.3e} | max_wp_diff={v5_wp_diff:.3e} | sv_diff={v5_sv_diff:.3e}"
    )

    # Sanity-check Block I & Block J semantic assertions!
    by_name = {r["name"]: r["features"] for r in py_results}
    assert abs(float(by_name["lv2_sf_downgrade"][114]) - 3.0 / 9.0) < 1e-6, "SF beforeMaxBombTier should be 3/9"
    assert abs(float(by_name["lv2_sf_downgrade"][115]) - 1.0 / 9.0) < 1e-6, "Downgraded afterMaxBombTier should be 1/9"
    assert by_name["lv2_sf_downgrade"][116] == 1.0, "SF->4-Bomb downgrade flag must fire"
    assert by_name["lv2_sf_clean_single"][116] == 0.0, "Clean single must not trigger downgrade"
    assert by_name["lv7_history_rightOpp2_pair_danger"][117] == 1.0, "Low pair into 2-card rightOpp must trigger danger"
    assert by_name["lv7_history_rightOpp2_pair_danger"][125] == 1.0, "rightOpp 2-card likelyPair must fire"
    assert by_name["lv7_history_rightOpp2_pair_danger"][127] == 1.0, "partner 2-card likelyPair must fire"
    assert by_name["lv7_history_rightOpp2_single_block"][119] == 1.0, "Single vs 2-card rightOpp must trigger blocking"
    assert by_name["lv8_safe_partner_feed"][118] == 1.0, "Safe partner feed when rightOpp=12 must fire"
    assert by_name["lv8_rightOpp1_low_single_danger"][117] == 1.0, "Low single into 1-card rightOpp must trigger danger"
    assert by_name["lv8_rightOpp5_straight_danger"][117] == 1.0, "Low 5-card into 5-card rightOpp must trigger danger"
    assert by_name["lv2_sf_play_bomb"][146] > 0.0 and by_name["lv2_sf_play_bomb"][147] == 0.0, "Tier3+ bomb count delta must fire"
    assert by_name["lvA_follow_pass"][183] == 1.0, "Partner 1st-out 1-2 opportunity flag must fire"

    print(
        f"\nSUMMARY ({len(cases)} cases, modelInputDim={model_dim}, FEATURE_DIM={FEATURE_DIM}): "
        f"max_feat_diff={max_feat_diff:.3e} | max_batch_diff={max_batch_diff:.3e} | "
        f"max_val_diff={max_val_diff:.3e} | max_wp_diff={max_wp_diff:.3e}"
    )
    if max_feat_diff != 0.0 or max_batch_diff != 0.0 or max_val_diff > 1e-5 or max_wp_diff > 1e-5 or v5_q_diff > 1e-5 or v5_sv_diff > 1e-5:
        sys.exit(1)


if __name__ == "__main__":
    main()
