"""
DanZero-v3: Large-Scale Self-Play League Deep Monte Carlo + TD(lambda) RL Trainer for Pagat.com Guan Dan.

Key Upgrades over DanZero-v2:
1. 128-dimensional state-action encoder (adds Block I: bomb-tier power distinguishing Tier-3 SF vs
   Tier-1 4-Bomb, bomb-tier downgrade flag, seat-order blocking / rightOpp 1/2/3/5 danger, safe
   partner feeding, and per-seat pass-history beliefs + 2-card likelyPair signals).
2. Compact 128 -> 256 -> 256 -> 256 -> Q + 6Cls Residual MLP trained on Apple MPS GPU with 4-decimal
   JSON export (~1.3 MB for instant browser loading).
3. Scales to 30,000+ hands (~2M+ transitions) using 12-core multiprocessing self-play league generation
   (50% Self-Play, 25% Hall-of-Fame Past Checkpoints, 20% Strong Heuristic, 5% Greedy) + rolling FIFO
   replay buffer + pure unbiased MSE/TD(lambda) Q-regression & calibrated 6-outcome Cross-Entropy.
4. Eliminates DanZero-v2 Stage-2 regression via strict 200-game validation duplicate tournament gating
   every iteration and a final held-out 400-game duplicate 2v2 tournament acceptance gate (>58% WR vs
   Strong Heuristic and >97% WR vs Greedy) before exporting shared/ml/weights.json.
"""
from __future__ import annotations

import os

# Prevent BLAS thread oversubscription across multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import FEATURE_DIM, extract_batch_features, partition_hand
from guandan_env import Combo, HandSimulator, generate_legal_moves
from model import GuanDanQNet, numpy_batch_q_values

# Exact Pagat payoffs corresponding to the 6 outcome classes [1-2W, 1-3W, 1-4W, 1-4L, 1-3L, 1-2L]
OUTCOME_PAYOFFS = [4.0, 2.0, 1.0, -1.0, -2.0, -4.0]


def heuristic_score(feat: np.ndarray) -> float:
    """Fixed reference Strong Heuristic baseline (unchanged from v1/v2 for apples-to-apples benchmarking)."""
    is_pass = feat[56] > 0.5
    is_bomb = feat[64] > 0.5
    empties = feat[69] > 0.5
    breaks_bomb = feat[70] > 0.5
    uses_high = feat[71] > 0.5
    is_top = feat[73] > 0.5
    turn_delta = feat[76] * 4.0
    singles_delta = feat[84] * 4.0
    strength_delta = feat[87]
    pass_on_partner = feat[88] > 0.5
    beat_partner = feat[89] > 0.5
    bomb_on_danger = feat[90] > 0.5
    bomb_on_partner = feat[91] > 0.5
    overkill = feat[92]
    feed_partner = feat[93] > 0.5
    finish_first = feat[94] > 0.5
    finish_second = feat[95] > 0.5
    is_leading = feat[37] > 0.5
    primary_rank = feat[66] * 16.0
    cards_played = feat[67] * 10.0
    min_opp = feat[45] * 27.0

    if empties:
        return 25.0 + (10.0 if finish_second else 5.0 if finish_first else 0.0)

    if is_pass:
        s = 0.2
        if pass_on_partner:
            s += 2.6
        if min_opp <= 4:
            s -= 1.8
        return s

    s = turn_delta * 1.45 + strength_delta * 3.5 + singles_delta * 0.45 + cards_played * 0.16
    if is_leading:
        s -= (primary_rank / 16.0) * 1.1
        if is_bomb:
            s -= 3.2
        if feed_partner:
            s += 2.2
    else:
        s -= overkill * 1.6
        if beat_partner:
            s -= 2.4
            if is_bomb:
                s -= 5.0
        if is_bomb:
            s += 1.6 if bomb_on_danger else -2.3
            s -= feat[65] * 2.0
    if breaks_bomb:
        s -= 2.8
    if uses_high and not is_top and min_opp > 6:
        s -= 0.45
    if bomb_on_partner:
        s -= 6.0
    if feat[68] > 0:
        s -= feat[68] * 0.55
    return float(s)


def heuristic_score_batch(feats: np.ndarray) -> np.ndarray:
    """Vectorized exact implementation of heuristic_score() for fast benchmarking."""
    is_pass = feats[:, 56] > 0.5
    is_bomb = feats[:, 64] > 0.5
    empties = feats[:, 69] > 0.5
    breaks_bomb = feats[:, 70] > 0.5
    uses_high = feats[:, 71] > 0.5
    is_top = feats[:, 73] > 0.5
    turn_delta = feats[:, 76] * 4.0
    singles_delta = feats[:, 84] * 4.0
    strength_delta = feats[:, 87]
    pass_on_partner = feats[:, 88] > 0.5
    beat_partner = feats[:, 89] > 0.5
    bomb_on_danger = feats[:, 90] > 0.5
    bomb_on_partner = feats[:, 91] > 0.5
    overkill = feats[:, 92]
    feed_partner = feats[:, 93] > 0.5
    finish_first = feats[:, 94] > 0.5
    finish_second = feats[:, 95] > 0.5
    is_leading = feats[:, 37] > 0.5
    primary_rank = feats[:, 66] * 16.0
    cards_played = feats[:, 67] * 10.0
    min_opp = feats[:, 45] * 27.0

    s = turn_delta * 1.45 + strength_delta * 3.5 + singles_delta * 0.45 + cards_played * 0.16
    lead_adj = -(primary_rank / 16.0) * 1.1 - np.where(is_bomb, 3.2, 0.0) + np.where(feed_partner, 2.2, 0.0)
    follow_adj = (
        -overkill * 1.6
        - np.where(beat_partner, 2.4 + np.where(is_bomb, 5.0, 0.0), 0.0)
        + np.where(is_bomb, np.where(bomb_on_danger, 1.6, -2.3) - feats[:, 65] * 2.0, 0.0)
    )
    s = s + np.where(is_leading, lead_adj, follow_adj)
    s = s - np.where(breaks_bomb, 2.8, 0.0)
    s = s - np.where(uses_high & (~is_top) & (min_opp > 6.0), 0.45, 0.0)
    s = s - np.where(bomb_on_partner, 6.0, 0.0)
    s = s - np.where(feats[:, 68] > 0.0, feats[:, 68] * 0.55, 0.0)

    pass_s = 0.2 + np.where(pass_on_partner, 2.6, 0.0) - np.where(min_opp <= 4.0, 1.8, 0.0)
    s = np.where(is_pass, pass_s, s)

    empty_s = 25.0 + np.where(finish_second, 10.0, np.where(finish_first, 5.0, 0.0))
    s = np.where(empties, empty_s, s)
    return s.astype(np.float32)


def teacher_v3_score_batch(feats: np.ndarray) -> np.ndarray:
    """
    Upgraded 128D tactical teacher used ONLY for Phase 1 warm-start (first 3,000 hands)
    before pure unbiased Self-Play League DMC RL takes over.
    """
    s = heuristic_score_batch(feats).copy()
    is_pass = feats[:, 56] > 0.5
    is_bomb = feats[:, 64] > 0.5
    empties = feats[:, 69] > 0.5
    partner_out = feats[:, 34] > 0.5
    opp_out = (feats[:, 35] > 0.5) | (feats[:, 36] > 0.5)
    min_opp = feats[:, 45] * 27.0
    is_leading = feats[:, 37] > 0.5
    last_by_p = feats[:, 38] > 0.5

    # Block H endgame & timing awareness
    s += feats[:, 106] * 3.8   # Unstoppable 1-turn finish (bomb or control remaining)
    s += feats[:, 105] * 1.6   # 1-turn remaining
    s += np.where(is_bomb & (feats[:, 105] > 0.5), 5.2, 0.0)  # Bomb + 1-turn forced checkmate!
    s += feats[:, 111] * 0.7   # <= 2 turns with control
    s -= feats[:, 103] * 2.2   # Early-game bomb waste
    s -= feats[:, 107] * 1.2   # Overtaking partner's high control
    s -= feats[:, 109] * 2.0   # Passing when opp <= 3 cards
    s += feats[:, 108] * 0.8   # Contesting when opp <= 4 cards
    s += feats[:, 104] * 0.45  # Shedding 5+ card combos on fresh lead

    # Block I bomb-tier preservation, seat-order blocking, safe partner feeding & pass-belief exploitation
    bomb_power_loss = np.maximum(0.0, feats[:, 112] - feats[:, 113]) * 8.0
    s -= np.where((~is_pass) & (~is_bomb) & (min_opp >= 6.0), feats[:, 116] * (2.0 + 1.1 * bomb_power_loss), 0.0)
    s -= feats[:, 117] * 4.2   # Never gift rightOpp their exact 1/2/3/5-card winning combo!
    s += feats[:, 118] * 2.4   # Safe partner feeding (when rightOpp does NOT threaten!)
    s += feats[:, 119] * 1.6   # Blocking lead (顶下家)
    # Undo legacy f[93] feed bonus when rightOpp threatens (unsafe feed!)
    unsafe_feed = (feats[:, 93] > 0.5) & (feats[:, 118] < 0.5) & (feats[:, 117] > 0.5)
    s -= np.where(unsafe_feed, 2.2, 0.0)

    # Exploit 2-card likelyPair beliefs:
    # If rightOpp is likely holding a Pair (f[125]=1), penalize leading Pair even harder & boost leading Single!
    is_pair = feats[:, 58] > 0.5
    is_single = feats[:, 57] > 0.5
    s -= np.where(is_leading & is_pair & (feats[:, 125] > 0.5), 2.0, 0.0)
    s += np.where(is_leading & is_single & (feats[:, 125] > 0.5), 0.7, 0.0)
    # If partner is likely holding a Pair (f[127]=1) and rightOpp doesn't threaten pairs, favor feeding low pair!
    s += np.where(is_leading & is_pair & (feats[:, 127] > 0.5) & (feats[:, 117] < 0.5) & (feats[:, 66] <= 0.65), 1.4, 0.0)

    # Finish-order urgency: partner already #1 out -> race aggressively for 1-2 double win!
    s += np.where((~is_pass) & partner_out & (feats[:, 75] * 15.0 <= 3.0), 0.9, 0.0)
    s -= np.where(is_pass & partner_out & (~last_by_p), 1.1, 0.0)
    # Opponent already #1 out -> prevent 1-2 double loss!
    s -= np.where(is_pass & opp_out & (~last_by_p) & (min_opp <= 6.0), 1.2, 0.0)

    # Preserve immediate finish dominance
    s = np.where(empties, heuristic_score_batch(feats), s)
    return s.astype(np.float32)


def greedy_score_batch(feats: np.ndarray) -> np.ndarray:
    """Vectorized Greedy baseline (unchanged from v1/v2)."""
    is_pass = feats[:, 56] > 0.5
    empties = feats[:, 69] > 0.5
    is_bomb = feats[:, 64] > 0.5
    s = feats[:, 67] * 4.0 - feats[:, 66] * 1.2
    s = np.where(is_bomb, -1.0, s)
    s = np.where(is_pass, -0.5, s)
    s = np.where(empties, 20.0, s)
    return s.astype(np.float32)


def select_candidates_deterministic(
    legal: List[Combo],
    hand_len: int,
    has_target: bool,
    max_candidates: int = 36,
) -> List[Optional[Combo]]:
    """
    Deterministic structured candidate filter that keeps every tactically relevant move
    (PASS, winning moves, bombs, lowest/highest of every combo type) without random dropping.
    """
    cands: List[Optional[Combo]] = list(legal)
    if has_target:
        cands.append(None)
    if len(cands) <= max_candidates:
        return cands

    must: List[Optional[Combo]] = []
    if has_target:
        must.append(None)
    by_type: Dict[str, List[Combo]] = {}
    bombs: List[Combo] = []
    for m in legal:
        if len(m.cards) == hand_len:
            must.append(m)
        elif m.bomb_tier > 0:
            bombs.append(m)
        else:
            by_type.setdefault(m.type, []).append(m)

    # Keep lowest & highest bombs of each tier
    bombs.sort(key=lambda m: (m.bomb_tier, m.primary_rank))
    seen_bomb_tier: Dict[int, int] = {}
    for b in bombs:
        cnt = seen_bomb_tier.get(b.bomb_tier, 0)
        if cnt < 2:
            must.append(b)
            seen_bomb_tier[b.bomb_tier] = cnt + 1

    # Keep lowest 3 and highest 2 of each ordinary type
    extra: List[Combo] = []
    for t, arr in by_type.items():
        arr.sort(key=lambda m: (m.primary_rank, m.secondary_rank or 0))
        if len(arr) <= 5:
            must.extend(arr)
        else:
            must.extend(arr[:3])
            must.extend(arr[-2:])
            extra.extend(arr[3:-2])

    if len(must) < max_candidates and extra:
        must.extend(extra[: max_candidates - len(must)])
    return must[:max_candidates]


def get_candidates_and_features(
    sim: HandSimulator,
    max_candidates: int = 36,
) -> Tuple[List[Optional[Combo]], np.ndarray]:
    seat = sim.current_turn
    hand = sim.hands[seat]
    level = sim.level
    hand_counts = (len(sim.hands[0]), len(sim.hands[1]), len(sim.hands[2]), len(sim.hands[3]))
    before = partition_hand(hand, level)

    legal = generate_legal_moves(hand, sim.last_combo, level)
    candidates = select_candidates_deterministic(
        legal, len(hand), sim.last_combo is not None, max_candidates=max_candidates
    )
    feats = extract_batch_features(
        seat=seat,
        hand=hand,
        level=level,
        hand_counts=hand_counts,
        last_combo=sim.last_combo,
        last_combo_seat=sim.last_combo_seat,
        played_cards=sim.played_cards,
        finish_order=sim.finish_order,
        actions=candidates,
        before_partition=before,
        history=sim.history,
    )
    return candidates, feats


def pick_action_eval(
    sim: HandSimulator,
    policy: str,
    weights: Optional[dict],
) -> Optional[Combo]:
    seat = sim.current_turn
    hand = sim.hands[seat]
    legal = generate_legal_moves(hand, sim.last_combo, sim.level)
    if not legal:
        return None
    for m in legal:
        if len(m.cards) == len(hand):
            return m

    candidates, feats = get_candidates_and_features(sim, max_candidates=64)
    if policy == "heuristic":
        scores = heuristic_score_batch(feats)
    elif policy == "greedy":
        scores = greedy_score_batch(feats)
    elif policy == "teacher_v3":
        scores = teacher_v3_score_batch(feats)
    else:
        assert weights is not None
        scores = numpy_batch_q_values(feats, weights)
    return candidates[int(np.argmax(scores))]


def sample_exploratory_action(
    scores: np.ndarray,
    cands: List[Optional[Combo]],
    hand_len: int,
    rng: random.Random,
    eps_boltz: float,
    boltz_temp: float,
    eps_rand: float,
) -> int:
    # Never randomly throw away an immediate hand-winning move!
    for i, c in enumerate(cands):
        if c is not None and len(c.cards) == hand_len:
            return i

    if len(cands) <= 1:
        return 0

    u = rng.random()
    if u < eps_rand:
        return rng.randrange(len(cands))
    if u < eps_rand + eps_boltz:
        shifted = (scores - float(scores.max())) / max(0.05, boltz_temp)
        probs = np.exp(np.clip(shifted, -20.0, 0.0))
        probs_sum = float(probs.sum())
        if probs_sum > 0.0:
            probs = probs / probs_sum
            r = rng.random()
            acc = 0.0
            for idx, p in enumerate(probs):
                acc += float(p)
                if r <= acc:
                    return idx
            return len(cands) - 1
    return int(np.argmax(scores))


def _worker_warmstart(args):
    """Phase 1 worker: plays 128D upgraded tactical teacher with exploration, returns group & MC data."""
    n_hands, seed = args
    rng = random.Random(seed)

    # Group data for initial soft ranking + MC targets
    g_feats: List[np.ndarray] = []
    g_adv: List[np.ndarray] = []
    g_mc: List[float] = []
    g_cls: List[int] = []
    g_ch: List[int] = []

    # Flat MC transitions for replay buffer seeding
    flat_X: List[np.ndarray] = []
    flat_Y: List[float] = []
    flat_C: List[int] = []

    for h_i in range(n_hands):
        sim = HandSimulator(rng=rng)
        traj_grp = []
        traj_flat = []
        steps = 0
        while not sim.done and steps < 240:
            seat = sim.current_turn
            hand = sim.hands[seat]
            cands, feats = get_candidates_and_features(sim, max_candidates=32)
            t_sc = teacher_v3_score_batch(feats)
            chosen = sample_exploratory_action(
                t_sc, cands, len(hand), rng, eps_boltz=0.10, boltz_temp=0.45, eps_rand=0.03
            )
            traj_flat.append((seat % 2, feats[chosen]))

            if len(cands) >= 2 and (steps % 2 == 0 or len(hand) <= 10):
                order = list(np.argsort(t_sc)[::-1])
                keep = [int(i) for i in order[: min(6, len(order))]]
                if chosen not in keep:
                    keep.append(chosen)
                rest = [i for i in range(len(cands)) if i not in keep]
                rng.shuffle(rest)
                keep.extend(rest[: max(0, 10 - len(keep))])
                traj_grp.append((seat % 2, feats[keep], t_sc[keep], keep.index(chosen)))

            sim.step(cands[chosen])
            steps += 1

        if not sim.done:
            continue
        t0_v, t0_c = sim.team_outcome(0)
        t1_v, t1_c = sim.team_outcome(1)
        for team, ft in traj_flat:
            v, c = (t0_v, t0_c) if team == 0 else (t1_v, t1_c)
            flat_X.append(ft)
            flat_Y.append(v)
            flat_C.append(c)
        for team, sf, sh, ch in traj_grp:
            v, c = (t0_v, t0_c) if team == 0 else (t1_v, t1_c)
            g_feats.append(sf)
            g_adv.append(sh)
            g_mc.append(v)
            g_cls.append(c)
            g_ch.append(ch)

    return (
        g_feats,
        g_adv,
        g_mc,
        g_cls,
        g_ch,
        np.asarray(flat_X, dtype=np.float32),
        np.asarray(flat_Y, dtype=np.float32),
        np.asarray(flat_C, dtype=np.int64),
        n_hands,
    )


def _worker_league_selfplay(args):
    """
    Phase 2/3 League Self-Play DMC + TD(lambda) worker.
    Generates pure on-policy/league trajectories across:
      - 50% Self-Play (current vs current, both teams recorded)
      - 25% Hall-of-Fame past checkpoints (duplicate pairs, current team recorded)
      - 20% Strong Heuristic (duplicate pairs, current team recorded)
      -  5% Greedy (current team recorded)
    Computes exact terminal MC return AND TD(lambda) return using frozen target_weights!
    """
    (
        n_hands,
        cur_weights,
        target_weights,
        hof_pool,
        eps_boltz,
        boltz_temp,
        eps_rand,
        td_lambda,
        seed,
    ) = args
    rng = random.Random(seed)

    out_X: List[np.ndarray] = []
    out_Y_td: List[float] = []
    out_Y_mc: List[float] = []
    out_C: List[int] = []
    hands_completed = 0

    def run_one_hand(
        deal_seed: int,
        level: int,
        mode: str,
        cur_team: int,
        opp_weights: Optional[dict],
    ) -> None:
        nonlocal hands_completed
        sim = HandSimulator(level=level, rng=random.Random(deal_seed))
        # Per-team trajectory: list of (chosen_feat, v_state_est)
        team_traj: List[List[Tuple[np.ndarray, float]]] = [[], []]
        steps = 0

        while not sim.done and steps < 240:
            seat = sim.current_turn
            team = seat % 2
            hand = sim.hands[seat]
            legal = generate_legal_moves(hand, sim.last_combo, sim.level)

            # Fast path when forced to PASS
            if not legal:
                sim.step(None)
                steps += 1
                continue

            cands, feats = get_candidates_and_features(sim, max_candidates=32)

            if mode == "selfplay" or team == cur_team:
                q_cur = numpy_batch_q_values(feats, cur_weights)
                chosen = sample_exploratory_action(
                    q_cur, cands, len(hand), rng, eps_boltz=eps_boltz, boltz_temp=boltz_temp, eps_rand=eps_rand
                )
                # Double-Q estimate V(s) from frozen target_weights (eliminates max-overestimation bias!)
                greedy_idx = int(np.argmax(q_cur))
                if target_weights is not None:
                    q_tgt = numpy_batch_q_values(feats, target_weights)
                    v_est = float(np.clip(q_tgt[greedy_idx], -4.0, 4.0))
                else:
                    v_est = float(np.clip(q_cur[greedy_idx], -4.0, 4.0))
                team_traj[team].append((feats[chosen], v_est))
                sim.step(cands[chosen])
            else:
                # Opponent team plays deterministically (or slight noise for HoF)
                if mode == "heuristic":
                    sc = heuristic_score_batch(feats)
                    chosen = int(np.argmax(sc))
                elif mode == "greedy":
                    sc = greedy_score_batch(feats)
                    chosen = int(np.argmax(sc))
                else:
                    assert opp_weights is not None
                    sc = numpy_batch_q_values(feats, opp_weights)
                    chosen = sample_exploratory_action(
                        sc, cands, len(hand), rng, eps_boltz=0.04, boltz_temp=0.25, eps_rand=0.0
                    )
                sim.step(cands[chosen])
            steps += 1

        if not sim.done:
            return
        hands_completed += 1

        teams_to_record = (0, 1) if mode == "selfplay" else (cur_team,)
        for tm in teams_to_record:
            traj = team_traj[tm]
            if not traj:
                continue
            mc_val, mc_cls = sim.team_outcome(tm)
            # Compute backward TD(lambda) targets along the team's own turn sequence!
            n_t = len(traj)
            td_targets = [0.0] * n_t
            g_lam = mc_val
            for idx in range(n_t - 1, -1, -1):
                td_targets[idx] = g_lam
                if idx > 0:
                    v_curr = traj[idx][1]
                    g_lam = (1.0 - td_lambda) * v_curr + td_lambda * g_lam

            for idx in range(n_t):
                out_X.append(traj[idx][0])
                out_Y_td.append(td_targets[idx])
                out_Y_mc.append(mc_val)
                out_C.append(mc_cls)

    h_idx = 0
    while h_idx < n_hands:
        r = rng.random()
        deal_seed = seed * 100000 + h_idx
        level = 2 + (h_idx % 13)

        if r < 0.50:
            run_one_hand(deal_seed, level, "selfplay", 0, None)
            h_idx += 1
        elif r < 0.75 and hof_pool:
            opp_w = hof_pool[rng.randrange(len(hof_pool))]
            # Duplicate pair against HoF checkpoint (cancels deal luck!)
            run_one_hand(deal_seed, level, "hof", 0, opp_w)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "hof", 1, opp_w)
                h_idx += 1
        elif r < 0.95:
            # Duplicate pair against Strong Heuristic (cancels deal luck!)
            run_one_hand(deal_seed, level, "heuristic", 0, None)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "heuristic", 1, None)
                h_idx += 1
        else:
            run_one_hand(deal_seed, level, "greedy", h_idx % 2, None)
            h_idx += 1

    return (
        np.asarray(out_X, dtype=np.float32),
        np.asarray(out_Y_td, dtype=np.float32),
        np.asarray(out_Y_mc, dtype=np.float32),
        np.asarray(out_C, dtype=np.int64),
        hands_completed,
    )


def _worker_eval_pair(args) -> Tuple[int, float, int, int]:
    n_pairs, opp_policy, weights, opp_weights, seed_start = args
    wins = 0
    total_gain = 0.0
    double_wins = 0
    total_games = 0

    for i in range(n_pairs):
        deal_seed = seed_start + i
        level = 2 + (i % 13)
        for swap in (0, 1):
            sim = HandSimulator(level=level, rng=random.Random(deal_seed))
            steps = 0
            while not sim.done and steps < 260:
                team = sim.current_turn % 2
                if team == swap:
                    act = pick_action_eval(sim, "neural", weights)
                else:
                    act = pick_action_eval(sim, opp_policy, opp_weights)
                sim.step(act)
                steps += 1
            if sim.done:
                val, cls = sim.team_outcome(swap)
                total_games += 1
                total_gain += val
                if val > 0:
                    wins += 1
                if cls == 0:
                    double_wins += 1

    return wins, total_gain, double_wins, total_games


def evaluate_model(
    executor: ProcessPoolExecutor,
    n_workers: int,
    weights: dict,
    opp_policy: str,
    total_pairs: int = 100,
    seed_base: int = 500000,
    opp_weights: Optional[dict] = None,
) -> Tuple[float, float, float, int]:
    """Run an exact duplicate 2v2 tournament (total_pairs deals x 2 seat-swapped games)."""
    base_per = total_pairs // n_workers
    rem = total_pairs % n_workers
    tasks = []
    offset = 0
    for w in range(n_workers):
        cnt = base_per + (1 if w < rem else 0)
        if cnt > 0:
            tasks.append((cnt, opp_policy, weights, opp_weights, seed_base + offset))
            offset += cnt

    wins, gain, dwins, games = 0, 0.0, 0, 0
    for w, g, d, n in executor.map(_worker_eval_pair, tasks):
        wins += w
        gain += g
        dwins += d
        games += n
    return wins / max(1, games), gain / max(1, games), dwins / max(1, games), games


class ReplayBuffer:
    """Compact FIFO circular replay buffer storing normalized or raw transitions in RAM."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.X = np.empty((max_size, FEATURE_DIM), dtype=np.float32)
        self.Y_td = np.empty(max_size, dtype=np.float32)
        self.Y_mc = np.empty(max_size, dtype=np.float32)
        self.C = np.empty(max_size, dtype=np.int64)
        self.size = 0
        self.ptr = 0

    def add(self, X: np.ndarray, Y_td: np.ndarray, Y_mc: np.ndarray, C: np.ndarray) -> None:
        n = len(X)
        if n == 0:
            return
        if n >= self.max_size:
            self.X[:] = X[-self.max_size :]
            self.Y_td[:] = Y_td[-self.max_size :]
            self.Y_mc[:] = Y_mc[-self.max_size :]
            self.C[:] = C[-self.max_size :]
            self.size = self.max_size
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.X[self.ptr : end] = X
            self.Y_td[self.ptr : end] = Y_td
            self.Y_mc[self.ptr : end] = Y_mc
            self.C[self.ptr : end] = C
        else:
            first = self.max_size - self.ptr
            self.X[self.ptr :] = X[:first]
            self.Y_td[self.ptr :] = Y_td[:first]
            self.Y_mc[self.ptr :] = Y_mc[:first]
            self.C[self.ptr :] = C[:first]
            rest = n - first
            self.X[:rest] = X[first:]
            self.Y_td[:rest] = Y_td[first:]
            self.Y_mc[:rest] = Y_mc[first:]
            self.C[:rest] = C[first:]
        self.ptr = end % self.max_size
        self.size = min(self.max_size, self.size + n)


def round_nested(arr: np.ndarray, decimals: int = 4):
    return np.round(arr.astype(np.float64), decimals).tolist()


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    n_workers = min(12, max(4, (os.cpu_count() or 8) - 2))
    hidden_dim = 256

    model = GuanDanQNet(input_dim=FEATURE_DIM, hidden_dim=hidden_dim, dropout=0.06).to(device)
    payoffs_t = torch.tensor(OUTCOME_PAYOFFS, dtype=torch.float32, device=device)

    print(
        f"[DanZero-v3] Starting 128D Residual MLP ({FEATURE_DIM}->{hidden_dim}x3->Q+6Cls) "
        f"Large-Scale Self-Play League DMC RL | workers={n_workers} | device={device}",
        flush=True,
    )

    history: List[dict] = []
    total_episodes = 0
    total_samples = 0

    # Keep rolling FIFO buffer of ~650,000 recent transitions (~10,000 hands)
    replay = ReplayBuffer(max_size=650_000)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # =========================================================================
        # PHASE 1: Rich 128D Warm-Start & Normalization Calibration (3,000 hands)
        # =========================================================================
        p1_t0 = time.time()
        ws_hands = 3000
        per_w = ws_hands // n_workers
        ws_tasks = [(per_w + (1 if w < ws_hands % n_workers else 0), 10000 + w) for w in range(n_workers)]

        g_feats: List[np.ndarray] = []
        g_adv: List[np.ndarray] = []
        g_mc: List[float] = []
        g_cls: List[int] = []
        g_ch: List[int] = []
        ws_flat_X_parts: List[np.ndarray] = []
        ws_flat_Y_parts: List[np.ndarray] = []
        ws_flat_C_parts: List[np.ndarray] = []

        for gf, ga, gm, gc, gch, fx, fy, fc, h_cnt in executor.map(_worker_warmstart, ws_tasks):
            g_feats.extend(gf)
            g_adv.extend(ga)
            g_mc.extend(gm)
            g_cls.extend(gc)
            g_ch.extend(gch)
            if len(fx) > 0:
                ws_flat_X_parts.append(fx)
                ws_flat_Y_parts.append(fy)
                ws_flat_C_parts.append(fc)
            total_episodes += h_cnt

        ws_flat_X = np.concatenate(ws_flat_X_parts, axis=0)
        ws_flat_Y = np.concatenate(ws_flat_Y_parts, axis=0)
        ws_flat_C = np.concatenate(ws_flat_C_parts, axis=0)
        total_samples += len(ws_flat_X)

        feature_mean = ws_flat_X.mean(axis=0).astype(np.float32)
        feature_std = np.maximum(ws_flat_X.std(axis=0), 0.20).astype(np.float32)
        inv_std = (1.0 / feature_std).astype(np.float32)

        # Seed replay buffer with normalized Phase 1 MC transitions
        replay.add((ws_flat_X - feature_mean) * inv_std, ws_flat_Y, ws_flat_Y, ws_flat_C)

        # Pack Phase 1 ranking groups
        n_g = len(g_feats)
        k_max = max(len(a) for a in g_adv)
        G_X = np.zeros((n_g, k_max, FEATURE_DIM), dtype=np.float32)
        G_ADV = np.zeros((n_g, k_max), dtype=np.float32)
        G_MC = np.asarray(g_mc, dtype=np.float32)
        G_CLS = np.asarray(g_cls, dtype=np.int64)
        G_CH = np.asarray(g_ch, dtype=np.int64)
        G_M = np.zeros((n_g, k_max), dtype=np.bool_)

        for gi in range(n_g):
            m = len(g_adv[gi])
            G_X[gi, :m] = (g_feats[gi] - feature_mean) * inv_std
            sh = g_adv[gi]
            G_ADV[gi, :m] = np.clip((sh - sh[g_ch[gi]]) * 0.30, -2.5, 2.5)
            G_M[gi, :m] = True

        t_X = torch.from_numpy(G_X).to(device)
        t_ADV = torch.from_numpy(G_ADV).to(device)
        t_MC = torch.from_numpy(G_MC).to(device)
        t_CLS = torch.from_numpy(G_CLS).to(device)
        t_CH = torch.from_numpy(G_CH).to(device)
        t_M = torch.from_numpy(G_M).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
        model.train()
        last_v, last_c = 0.0, 0.0
        for ep in range(14):
            perm = torch.randperm(n_g, device=device)
            v_sum, c_sum, nb = 0.0, 0.0, 0
            for start in range(0, n_g, 512):
                idx = perm[start : start + 512]
                bx, badv, bmc, bcls, bch, bm = (
                    t_X[idx], t_ADV[idx], t_MC[idx], t_CLS[idx], t_CH[idx], t_M[idx]
                )
                B, K, D = bx.shape
                pv_flat, pl_flat = model(bx.reshape(B * K, D))
                pv = pv_flat.reshape(B, K)
                pl = pl_flat.reshape(B, K, 6)

                target_q = torch.clamp(bmc.unsqueeze(1) + badv, -4.0, 4.0)
                mask_f = bm.float()
                loss_v = (F.mse_loss(pv, target_q, reduction="none") * mask_f).sum() / mask_f.sum()

                chosen_logits = pl[torch.arange(B, device=device), bch]
                loss_c = F.cross_entropy(chosen_logits, bcls, label_smoothing=0.03)

                neg_inf = torch.full_like(pv, -1e9)
                tgt_dist = F.softmax(torch.where(bm, badv, neg_inf) / 0.35, dim=-1)
                pred_log = F.log_softmax(torch.where(bm, pv, neg_inf) / 0.35, dim=-1)
                loss_rank = -(tgt_dist * torch.where(bm, pred_log, torch.zeros_like(pred_log))).sum(dim=-1).mean()

                loss = loss_v + 0.55 * loss_c + 1.15 * loss_rank
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                v_sum += float(loss_v.item())
                c_sum += float(loss_c.item())
                nb += 1
            last_v = v_sum / max(1, nb)
            last_c = c_sum / max(1, nb)

        # Free Phase 1 GPU tensors before Phase 2
        del t_X, t_ADV, t_MC, t_CLS, t_CH, t_M, G_X, G_ADV, g_feats, g_adv

        model.eval()
        cur_w = model.export_numpy_weights(feature_mean, feature_std)
        val_wr, val_gain, val_dw, val_n = evaluate_model(
            executor, n_workers, cur_w, "heuristic", total_pairs=100, seed_base=500000
        )
        print(
            f"Phase 1 [128D WarmStart] | ep={total_episodes:5d} | samples={total_samples:7d} | "
            f"vLoss={last_v:.3f} cLoss={last_c:.3f} | "
            f"Val vs Heur: WR={val_wr*100:5.1f}% gain={val_gain:+.3f} 1-2={val_dw*100:4.1f}% ({val_n}g) | "
            f"{time.time()-p1_t0:.1f}s",
            flush=True,
        )
        history.append({
            "episode": int(total_episodes),
            "valueLoss": round(last_v, 4),
            "outcomeLoss": round(last_c, 4),
            "winRateVsHeuristic": round(val_wr, 4),
            "avgLevelGainVsHeuristic": round(val_gain, 4),
        })

        best_val_score = val_gain + 1.5 * (val_wr - 0.5)
        best_val_gain = val_gain
        best_val_wr = val_wr
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_weights = cur_w
        hof_pool: List[dict] = [cur_w]

        # =========================================================================
        # PHASE 2: Large-Scale Self-Play League DMC + TD(lambda) RL (11 rounds x 2,500 = 27,500 hands)
        # + PHASE 3: Low-LR On-Policy Calibration Polish (2 rounds x 2,500 = 5,000 hands)
        # Total = 35,500 hands (~2.5M+ transitions)!
        # =========================================================================
        # Schedule: (hands, eps_boltz, boltz_temp, eps_rand, td_lambda, epochs, lr, batch_size)
        rl_schedule = [
            # Phase 2: Pure League Self-Play DMC + TD(lambda)
            (2500, 0.14, 0.36, 0.035, 0.90, 3, 5.5e-4, 2048),
            (2500, 0.13, 0.34, 0.030, 0.88, 3, 5.0e-4, 2048),
            (2500, 0.12, 0.32, 0.025, 0.88, 3, 4.5e-4, 2048),
            (2500, 0.11, 0.30, 0.025, 0.85, 3, 4.0e-4, 2048),
            (2500, 0.10, 0.28, 0.020, 0.85, 3, 3.5e-4, 2048),
            (2500, 0.09, 0.26, 0.020, 0.85, 3, 3.0e-4, 2048),
            (2500, 0.08, 0.25, 0.015, 0.85, 3, 2.5e-4, 2048),
            (2500, 0.08, 0.24, 0.015, 0.85, 3, 2.2e-4, 2048),
            (2500, 0.07, 0.22, 0.012, 0.85, 3, 1.8e-4, 2048),
            (2500, 0.06, 0.20, 0.010, 0.85, 3, 1.5e-4, 2048),
            (2500, 0.05, 0.18, 0.010, 0.85, 3, 1.2e-4, 2048),
            # Phase 3: Low-Exploration Calibration Polish
            (2500, 0.04, 0.16, 0.005, 0.90, 3, 8.0e-5, 4096),
            (2500, 0.03, 0.14, 0.005, 0.92, 3, 5.0e-5, 4096),
        ]

        optimizer = torch.optim.AdamW(model.parameters(), lr=5.5e-4, weight_decay=2.5e-4)

        for it, (n_hands, eps_b, temp_b, eps_r, td_lam, epochs, lr, bs) in enumerate(rl_schedule):
            it_t0 = time.time()
            cur_w = model.export_numpy_weights(feature_mean, feature_std)
            per_w = n_hands // n_workers
            rem_w = n_hands % n_workers
            tasks = [
                (
                    per_w + (1 if w < rem_w else 0),
                    cur_w,
                    best_weights,
                    hof_pool,
                    eps_b,
                    temp_b,
                    eps_r,
                    td_lam,
                    100000 + it * 1000 + w,
                )
                for w in range(n_workers)
            ]

            new_X_list: List[np.ndarray] = []
            new_Ytd_list: List[np.ndarray] = []
            new_Ymc_list: List[np.ndarray] = []
            new_C_list: List[np.ndarray] = []
            round_hands = 0

            for cx, cytd, cymc, cc, h_cnt in executor.map(_worker_league_selfplay, tasks):
                if len(cx) > 0:
                    new_X_list.append(cx)
                    new_Ytd_list.append(cytd)
                    new_Ymc_list.append(cymc)
                    new_C_list.append(cc)
                round_hands += h_cnt

            total_episodes += round_hands
            if not new_X_list:
                continue

            new_X = (np.concatenate(new_X_list, axis=0) - feature_mean) * inv_std
            new_Ytd = np.concatenate(new_Ytd_list, axis=0)
            new_Ymc = np.concatenate(new_Ymc_list, axis=0)
            new_C = np.concatenate(new_C_list, axis=0)
            total_samples += len(new_X)
            replay.add(new_X, new_Ytd, new_Ymc, new_C)
            sim_dt = time.time() - it_t0

            # Train on MPS GPU over rolling replay buffer (Pure MSE Value + 6-Outcome CE + Consistency)
            buf_n = replay.size
            t_bx = torch.from_numpy(replay.X[:buf_n]).to(device)
            t_by_td = torch.from_numpy(replay.Y_td[:buf_n]).to(device)
            t_by_mc = torch.from_numpy(replay.Y_mc[:buf_n]).to(device)
            t_bc = torch.from_numpy(replay.C[:buf_n]).to(device)

            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            last_v, last_c = 0.0, 0.0
            for _ep in range(epochs):
                perm = torch.randperm(buf_n, device=device)
                v_sum, c_sum, nb = 0.0, 0.0, 0
                for start in range(0, buf_n, bs):
                    idx = perm[start : start + bs]
                    bx = t_bx[idx]
                    by_td = t_by_td[idx]
                    by_mc = t_by_mc[idx]
                    bc = t_bc[idx]

                    q_pred, logits = model(bx)
                    # Blend Double-Q TD(lambda) target with unbiased terminal MC return
                    y_target = 0.50 * by_td + 0.50 * by_mc
                    loss_v = F.mse_loss(q_pred, y_target)
                    loss_c = F.cross_entropy(logits, bc, label_smoothing=0.02)

                    # Soft value-outcome consistency: tie value head and 6-outcome expectation together
                    probs = F.softmax(logits, dim=-1)
                    exp_from_cls = (probs * payoffs_t).sum(dim=-1)
                    loss_cons = F.mse_loss(q_pred, exp_from_cls.detach())

                    loss = loss_v + 0.65 * loss_c + 0.12 * loss_cons
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    optimizer.step()

                    v_sum += float(loss_v.item())
                    c_sum += float(loss_c.item())
                    nb += 1
                last_v = v_sum / max(1, nb)
                last_c = c_sum / max(1, nb)

            del t_bx, t_by_td, t_by_mc, t_bc

            # Strict Validation Duplicate Tournament Gating (200 games on held-out val seed 500000)
            model.eval()
            cand_w = model.export_numpy_weights(feature_mean, feature_std)
            val_wr, val_gain, val_dw, val_n = evaluate_model(
                executor, n_workers, cand_w, "heuristic", total_pairs=100, seed_base=500000
            )
            cand_score = val_gain + 1.5 * (val_wr - 0.5)
            promoted = cand_score > best_val_score

            # Also check head-to-head vs current Best Checkpoint every 3 rounds
            h2h_str = ""
            if (it + 1) % 3 == 0:
                h2h_wr, h2h_gain, _, _ = evaluate_model(
                    executor,
                    n_workers,
                    cand_w,
                    "neural",
                    total_pairs=50,
                    seed_base=600000 + it * 100,
                    opp_weights=best_weights,
                )
                h2h_str = f" | vsBest={h2h_wr*100:4.1f}%({h2h_gain:+.2f})"
                if h2h_wr >= 0.52 and val_gain >= best_val_gain - 0.06:
                    promoted = True

            if promoted:
                best_val_score = max(best_val_score, cand_score)
                best_val_gain = max(best_val_gain, val_gain)
                best_val_wr = max(best_val_wr, val_wr)
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_weights = cand_w
                hof_pool.append(cand_w)
                if len(hof_pool) > 6:
                    hof_pool.pop(1)  # Always keep Phase-1 baseline + 5 strongest checkpoints
                tag = "*NEW BEST*"
            else:
                tag = " (kept best)"
                # Guard against drift: if validation gain drops > 0.25 below best, softly pull weights toward best
                if val_gain < best_val_gain - 0.25:
                    with torch.no_grad():
                        for k, p in model.state_dict().items():
                            p.copy_(0.5 * p + 0.5 * best_state_dict[k].to(device))
                    tag = " (soft-anchor->best)"

            phase_lbl = "Phase 3 Polish" if it >= 11 else f"Phase 2 RL {it+1:2d}/11"
            print(
                f"{phase_lbl:15s} | ep={total_episodes:5d} | buf={buf_n:6d} | "
                f"vLoss={last_v:.3f} cLoss={last_c:.3f} | "
                f"Val vs Heur: WR={val_wr*100:5.1f}% gain={val_gain:+.3f} 1-2={val_dw*100:4.1f}%{h2h_str} "
                f"| sim={sim_dt:.1f}s tot={time.time()-it_t0:.1f}s {tag}",
                flush=True,
            )
            history.append({
                "episode": int(total_episodes),
                "valueLoss": round(last_v, 4),
                "outcomeLoss": round(last_c, 4),
                "winRateVsHeuristic": round(val_wr, 4),
                "avgLevelGainVsHeuristic": round(val_gain, 4),
            })

        # =========================================================================
        # FINAL HELD-OUT 400-GAME DUPLICATE 2v2 TOURNAMENT (ACCEPTANCE GATE!)
        # =========================================================================
        model.load_state_dict(best_state_dict)
        model.eval()
        final_w = model.export_numpy_weights(feature_mean, feature_std)

        print("\n[Held-Out Benchmark] Running 400-game duplicate 2v2 tournament (200 deals x 2 swaps)...", flush=True)
        wr_h, gain_h, dw_h, n_h = evaluate_model(
            executor, n_workers, final_w, "heuristic", total_pairs=200, seed_base=800000
        )
        wr_g, gain_g, dw_g, n_g = evaluate_model(
            executor, n_workers, final_w, "greedy", total_pairs=200, seed_base=900000
        )
        print(
            f"Held-Out vs Strong Heuristic ({n_h} games): WR={wr_h*100:.2f}%, "
            f"AvgGain={gain_h:+.3f}, 1-2 DoubleWin={dw_h*100:.2f}%",
            flush=True,
        )
        print(
            f"Held-Out vs Greedy           ({n_g} games): WR={wr_g*100:.2f}%, "
            f"AvgGain={gain_g:+.3f}, 1-2 DoubleWin={dw_g*100:.2f}%",
            flush=True,
        )

    # Hard Acceptance Gate before exporting shared/ml/weights.json!
    if wr_h <= 0.58 or wr_g <= 0.97:
        print(
            f"\n[GATE FAILED] Required WR vs Heuristic > 58.0% (got {wr_h*100:.2f}%) "
            f"and WR vs Greedy > 97.0% (got {wr_g*100:.2f}%). Aborting export!"
        )
        raise SystemExit(1)

    out_path = Path(__file__).resolve().parent.parent / "shared" / "ml" / "weights.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": "3.0.0",
        "architecture": f"DanZero-v3 Residual MLP ({FEATURE_DIM} -> {hidden_dim} -> {hidden_dim} -> {hidden_dim} -> Q+6Cls)",
        "inputDim": FEATURE_DIM,
        "hiddenDim": hidden_dim,
        "trainedEpisodes": int(total_episodes),
        "trainingSamples": int(total_samples),
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "gamesPlayed": int(n_h),
            "winRateVsGreedy": round(wr_g, 4),
            "winRateVsHeuristic": round(wr_h, 4),
            "avgLevelGainVsHeuristic": round(gain_h, 4),
            "doubleWinRateVsHeuristic": round(dw_h, 4),
        },
        "trainingHistory": history,
        "featureMean": round_nested(feature_mean, 4),
        "featureStd": round_nested(feature_std, 4),
        "layers": {
            "fc1": {
                "weight": round_nested(final_w["fc1"]["weight"], 4),
                "bias": round_nested(final_w["fc1"]["bias"], 4),
            },
            "fc2": {
                "weight": round_nested(final_w["fc2"]["weight"], 4),
                "bias": round_nested(final_w["fc2"]["bias"], 4),
            },
            "fc3": {
                "weight": round_nested(final_w["fc3"]["weight"], 4),
                "bias": round_nested(final_w["fc3"]["bias"], 4),
            },
            "valueHead": {
                "weight": round_nested(final_w["value_head"]["weight"], 4),
                "bias": round_nested(final_w["value_head"]["bias"], 4),
            },
            "outcomeHead": {
                "weight": round_nested(final_w["outcome_head"]["weight"], 4),
                "bias": round_nested(final_w["outcome_head"]["bias"], 4),
            },
        },
    }

    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, separators=(",", ":"))

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"\n[SUCCESS] Exported DanZero-v3 weights (v3.0.0) to {out_path} "
        f"({size_mb:.2f} MB) in {time.time() - t0:.1f}s!"
    )


if __name__ == "__main__":
    main()
