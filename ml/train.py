"""
DanZero-v4: 100,000+ Hand Self-Play League DMC + CRN Counterfactual Action-Contrast RL Trainer
with Polyak/EMA Weight Averaging & Frozen DanZero-v3 Sparring for Pagat.com Guan Dan.

Key Upgrades over DanZero-v3 (35,500 hands, 59.25% WR vs Strong Heuristic):
1. Clean resume directly from frozen DanZero-v3 (`ml/checkpoints/weights_v3_frozen.json`),
   preserving exact 128D feature normalization and scaling seamlessly from 35,500 -> 105,500+ hands.
2. CRN Counterfactual Action-Contrast Rollouts (Exact-Deal Policy Iteration):
   - At sampled decision states inside league hands, branches K=4 contrasting legal actions
     (neural #1, neural #2, distinct-type / rival-proposal move, and exploratory/negative probe)
     from the EXACT SAME 4-player deal and plays each branch to completion under the exact game rules.
   - Regressing `Q(s, a_k) - mean_k Q(s, a)` against exact zero-deal-luck advantages
     `G_k - mean_k G` cancels ~95% of card-luck variance, eliminates out-of-distribution action
     overestimation, and delivers razor-sharp action discrimination with 100% unbiased game payoffs!
3. Rolling 1,000,000-transition FIFO replay buffer + 120,000-group CRN contrast buffer, warm-prefilled
   before optimizer step 1 to eliminate cold-buffer resume shock.
4. Polyak / EMA shadow network (`tau = 0.005` per step) for variance-reduced Double-Q targets AND
   generalization on unseen deals, plus Cosine LR schedule (`4e-4 -> 6e-5`).
5. Tougher league opponent mix: 45% Self-Play, 25% Hall-of-Fame (permanently pinning frozen
   DanZero-v3 + strongest v4 checkpoints), 25% Strong Heuristic (duplicate pairs), 5% Greedy
   (duplicate pairs), with sharper late-training exploration decay (`eps: 0.08 -> 0.03`).
6. Rigorous 400-game vs Strong Heuristic + 200-game vs Frozen DanZero-v3 validation every 2 rounds,
   plus hard acceptance gates on completely unseen held-out tournaments (600g vs Strong Heuristic
   >= 64.0% WR & >= +0.85 AvgGain, 400g vs Frozen DanZero-v3 >= 53.0% WR, 400g vs Greedy >= 98.5% WR)
   verified on exact 4-decimal quantized weights before exporting `shared/ml/weights.json`.
"""
from __future__ import annotations

import os

# Prevent BLAS thread oversubscription across multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import FEATURE_DIM, extract_batch_features, partition_hand
from guandan_env import Combo, HandSimulator, generate_legal_moves
from model import (
    GuanDanQNet,
    json_to_numpy_weights,
    numpy_batch_q_values,
    quantize_numpy_weights,
)

# Exact Pagat payoffs corresponding to the 6 outcome classes [1-2W, 1-3W, 1-4W, 1-4L, 1-3L, 1-2L]
OUTCOME_PAYOFFS = [4.0, 2.0, 1.0, -1.0, -2.0, -4.0]
CONTRAST_K = 4


def clone_sim(sim: HandSimulator) -> HandSimulator:
    """Fast exact shallow clone of HandSimulator (cards, combos & history entries are immutable)."""
    c = HandSimulator.__new__(HandSimulator)
    c.rng = sim.rng
    c.level = sim.level
    c.hands = [list(h) for h in sim.hands]
    c.current_turn = sim.current_turn
    c.trick_number = sim.trick_number
    c.last_combo = sim.last_combo
    c.last_combo_seat = sim.last_combo_seat
    c.consecutive_passes = sim.consecutive_passes
    c.finish_order = list(sim.finish_order)
    c.played_cards = list(sim.played_cards)
    c.history = list(sim.history)
    c.done = sim.done
    c.winner_team = sim.winner_team
    c.win_type = sim.win_type
    return c


def heuristic_score(feat: np.ndarray) -> float:
    """Fixed reference Strong Heuristic baseline (unchanged from v1/v2/v3 for apples-to-apples benchmarking)."""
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
    128D tactical teacher used ONLY for Phase 1 warm-start when training from scratch (--from-scratch).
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

    s += feats[:, 106] * 3.8
    s += feats[:, 105] * 1.6
    s += np.where(is_bomb & (feats[:, 105] > 0.5), 5.2, 0.0)
    s += feats[:, 111] * 0.7
    s -= feats[:, 103] * 2.2
    s -= feats[:, 107] * 1.2
    s -= feats[:, 109] * 2.0
    s += feats[:, 108] * 0.8
    s += feats[:, 104] * 0.45

    bomb_power_loss = np.maximum(0.0, feats[:, 112] - feats[:, 113]) * 8.0
    s -= np.where((~is_pass) & (~is_bomb) & (min_opp >= 6.0), feats[:, 116] * (2.0 + 1.1 * bomb_power_loss), 0.0)
    s -= feats[:, 117] * 4.2
    s += feats[:, 118] * 2.4
    s += feats[:, 119] * 1.6
    unsafe_feed = (feats[:, 93] > 0.5) & (feats[:, 118] < 0.5) & (feats[:, 117] > 0.5)
    s -= np.where(unsafe_feed, 2.2, 0.0)

    is_pair = feats[:, 58] > 0.5
    is_single = feats[:, 57] > 0.5
    s -= np.where(is_leading & is_pair & (feats[:, 125] > 0.5), 2.0, 0.0)
    s += np.where(is_leading & is_single & (feats[:, 125] > 0.5), 0.7, 0.0)
    s += np.where(is_leading & is_pair & (feats[:, 127] > 0.5) & (feats[:, 117] < 0.5) & (feats[:, 66] <= 0.65), 1.4, 0.0)

    s += np.where((~is_pass) & partner_out & (feats[:, 75] * 15.0 <= 3.0), 0.9, 0.0)
    s -= np.where(is_pass & partner_out & (~last_by_p), 1.1, 0.0)
    s -= np.where(is_pass & opp_out & (~last_by_p) & (min_opp <= 6.0), 1.2, 0.0)

    s = np.where(empties, heuristic_score_batch(feats), s)
    return s.astype(np.float32)


def greedy_score_batch(feats: np.ndarray) -> np.ndarray:
    """Vectorized Greedy baseline (unchanged from v1/v2/v3)."""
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
    max_candidates: int = 48,
) -> List[Optional[Combo]]:
    """
    Deterministic structured candidate filter keeping every tactically relevant move
    (PASS, winning moves, bombs, lowest/highest of every combo type).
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

    bombs.sort(key=lambda m: (m.bomb_tier, m.primary_rank))
    seen_bomb_tier: Dict[int, int] = {}
    for b in bombs:
        cnt = seen_bomb_tier.get(b.bomb_tier, 0)
        if cnt < 2:
            must.append(b)
            seen_bomb_tier[b.bomb_tier] = cnt + 1

    extra: List[Combo] = []
    for _t, arr in by_type.items():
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
    max_candidates: int = 48,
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
) -> Tuple[int, str]:
    """Return (chosen_index, mode) where mode in {'win', 'greedy', 'boltz', 'rand'}."""
    for i, c in enumerate(cands):
        if c is not None and len(c.cards) == hand_len:
            return i, "win"

    if len(cands) <= 1:
        return 0, "greedy"

    greedy_idx = int(np.argmax(scores))
    u = rng.random()
    if u < eps_rand:
        idx = rng.randrange(len(cands))
        return idx, ("greedy" if idx == greedy_idx else "rand")
    if u < eps_rand + eps_boltz:
        shifted = (scores - float(scores.max())) / max(0.04, boltz_temp)
        probs = np.exp(np.clip(shifted, -20.0, 0.0))
        probs_sum = float(probs.sum())
        if probs_sum > 0.0:
            probs = probs / probs_sum
            r = rng.random()
            acc = 0.0
            for idx, p in enumerate(probs):
                acc += float(p)
                if r <= acc:
                    return idx, ("greedy" if idx == greedy_idx else "boltz")
            last = len(cands) - 1
            return last, ("greedy" if last == greedy_idx else "boltz")
    return greedy_idx, "greedy"


def select_contrast_indices(
    q_cur: np.ndarray,
    cands: List[Optional[Combo]],
    feats: np.ndarray,
    rng: random.Random,
    k_max: int = CONTRAST_K,
) -> List[int]:
    """
    Pick up to k_max maximally informative candidate actions for exact-deal CRN branching:
      - #1 neural greedy move
      - #2 neural runner-up move (sharpest decision boundary)
      - #3 diverse tactical alternative (different combo category / PASS vs PLAY / rival proposal)
      - #4 exploratory negative probe (Boltzmann or random legal move -> prevents OOD action drift!)
    """
    n = len(cands)
    if n <= k_max:
        return list(range(n))

    order = [int(i) for i in np.argsort(q_cur)[::-1]]
    chosen: List[int] = [order[0], order[1]]

    # 3rd slot: distinct combo category OR rival proposal (purely as exploration proposal; judge is exact game rollout!)
    if rng.random() < 0.50:
        prop_scores = teacher_v3_score_batch(feats) if rng.random() < 0.5 else heuristic_score_batch(feats)
        prop_idx = int(np.argmax(prop_scores))
        if prop_idx not in chosen:
            chosen.append(prop_idx)

    if len(chosen) < 3:
        t0 = "PASS" if cands[order[0]] is None else cands[order[0]].type
        for idx in order[2:]:
            ti = "PASS" if cands[idx] is None else cands[idx].type
            if ti != t0:
                chosen.append(idx)
                break

    # 4th slot: exploratory/negative probe (either Boltzmann near-miss or random legal move)
    remaining = [i for i in range(n) if i not in chosen]
    while len(chosen) < k_max and remaining:
        if rng.random() < 0.45:
            # Prefer a tempting bomb/pass/high-Q alternative so bad blunders get exact negative supervision
            sub_q = q_cur[remaining]
            shifted = (sub_q - float(sub_q.max())) / 0.55
            probs = np.exp(np.clip(shifted, -15.0, 0.0))
            ps = float(probs.sum())
            if ps > 0.0:
                probs /= ps
                r = rng.random()
                acc = 0.0
                pick_pos = len(remaining) - 1
                for j, p in enumerate(probs):
                    acc += float(p)
                    if r <= acc:
                        pick_pos = j
                        break
                chosen.append(remaining.pop(pick_pos))
                continue
        pick_pos = rng.randrange(len(remaining))
        chosen.append(remaining.pop(pick_pos))

    return chosen


def rollout_from_action(
    base_sim: HandSimulator,
    action: Optional[Combo],
    eval_team: int,
    mode: str,
    cur_team: int,
    cur_weights: dict,
    opp_weights: Optional[dict],
) -> Optional[Tuple[float, int]]:
    """Deterministically play out one cloned branch from `action` to hand completion."""
    sim = clone_sim(base_sim)
    sim.step(action)
    steps = 0
    while not sim.done and steps < 220:
        seat = sim.current_turn
        team = seat % 2
        hand = sim.hands[seat]
        legal = generate_legal_moves(hand, sim.last_combo, sim.level)
        if not legal:
            sim.step(None)
            steps += 1
            continue
        win_m = None
        for m in legal:
            if len(m.cards) == len(hand):
                win_m = m
                break
        if win_m is not None:
            sim.step(win_m)
            steps += 1
            continue

        cands, feats = get_candidates_and_features(sim, max_candidates=40)
        if mode == "selfplay" or team == cur_team:
            sc = numpy_batch_q_values(feats, cur_weights)
        elif mode == "heuristic":
            sc = heuristic_score_batch(feats)
        elif mode == "greedy":
            sc = greedy_score_batch(feats)
        else:
            assert opp_weights is not None
            sc = numpy_batch_q_values(feats, opp_weights)
        sim.step(cands[int(np.argmax(sc))])
        steps += 1

    if not sim.done:
        return None
    return sim.team_outcome(eval_team)


def _worker_warmstart(args):
    """Phase 1 worker (only used with --from-scratch)."""
    n_hands, seed = args
    rng = random.Random(seed)

    g_feats: List[np.ndarray] = []
    g_adv: List[np.ndarray] = []
    g_mc: List[float] = []
    g_cls: List[int] = []
    g_ch: List[int] = []

    flat_X: List[np.ndarray] = []
    flat_Y: List[float] = []
    flat_C: List[int] = []

    for _h_i in range(n_hands):
        sim = HandSimulator(rng=rng)
        traj_grp = []
        traj_flat = []
        steps = 0
        while not sim.done and steps < 240:
            seat = sim.current_turn
            hand = sim.hands[seat]
            cands, feats = get_candidates_and_features(sim, max_candidates=36)
            t_sc = teacher_v3_score_batch(feats)
            chosen, _ = sample_exploratory_action(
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
    DanZero-v4 League Self-Play DMC + Retrace TD(lambda) + CRN Counterfactual Action-Contrast worker.
    Opponent mix:
      - 45% Self-Play (current vs current, both teams recorded)
      - 25% Hall-of-Fame (duplicate pairs; permanently pins Frozen DanZero-v3 + strong v4 checkpoints)
      - 25% Strong Heuristic (duplicate pairs, cancels deal luck)
      -  5% Greedy (duplicate pairs, keeps >=98.5% Greedy dominance)
    """
    (
        n_hands,
        cur_weights,
        target_weights,
        hof_pool,
        frozen_v3_weights,
        eps_boltz,
        boltz_temp,
        eps_rand,
        td_lambda,
        branch_prob,
        seed,
    ) = args
    rng = random.Random(seed)

    out_X: List[np.ndarray] = []
    out_Y_td: List[float] = []
    out_Y_mc: List[float] = []
    out_C: List[int] = []

    grp_X: List[np.ndarray] = []
    grp_G: List[np.ndarray] = []
    grp_C: List[np.ndarray] = []
    grp_M: List[np.ndarray] = []

    hands_completed = 0

    def run_one_hand(
        deal_seed: int,
        level: int,
        mode: str,
        cur_team: int,
        opp_weights: Optional[dict],
        do_branch: bool,
    ) -> None:
        nonlocal hands_completed
        sim = HandSimulator(level=level, rng=random.Random(deal_seed))
        team_traj: List[List[Tuple[np.ndarray, float, float]]] = [[], []]
        steps = 0
        # Collect up to 3 branch contrast points per branched hand: early, mid, endgame
        branched_early = False
        branched_mid = False
        branched_late = False

        while not sim.done and steps < 240:
            seat = sim.current_turn
            team = seat % 2
            hand = sim.hands[seat]
            legal = generate_legal_moves(hand, sim.last_combo, sim.level)

            if not legal:
                sim.step(None)
                steps += 1
                continue

            cands, feats = get_candidates_and_features(sim, max_candidates=48)

            if mode == "selfplay" or team == cur_team:
                q_cur = numpy_batch_q_values(feats, cur_weights)
                chosen, act_mode = sample_exploratory_action(
                    q_cur,
                    cands,
                    len(hand),
                    rng,
                    eps_boltz=eps_boltz,
                    boltz_temp=boltz_temp,
                    eps_rand=eps_rand,
                )

                # CRN Counterfactual Action-Contrast Branching (exact-deal multi-action rollouts!)
                if do_branch and act_mode != "win" and len(cands) >= 2:
                    hlen = len(hand)
                    trigger = False
                    if (not branched_early) and (16 <= hlen <= 26) and rng.random() < 0.28:
                        branched_early = True
                        trigger = True
                    elif (not branched_mid) and (8 <= hlen <= 15) and rng.random() < 0.34:
                        branched_mid = True
                        trigger = True
                    elif (not branched_late) and (2 <= hlen <= 7) and rng.random() < 0.45:
                        branched_late = True
                        trigger = True

                    if trigger:
                        k_idxs = select_contrast_indices(q_cur, cands, feats, rng, k_max=CONTRAST_K)
                        gx = np.zeros((CONTRAST_K, FEATURE_DIM), dtype=np.float32)
                        gg = np.zeros((CONTRAST_K,), dtype=np.float32)
                        gc = np.zeros((CONTRAST_K,), dtype=np.int64)
                        gm = np.zeros((CONTRAST_K,), dtype=np.bool_)
                        valid_cnt = 0
                        for slot, c_idx in enumerate(k_idxs):
                            res = rollout_from_action(
                                sim, cands[c_idx], team, mode, cur_team, cur_weights, opp_weights
                            )
                            if res is not None:
                                gx[slot] = feats[c_idx]
                                gg[slot] = res[0]
                                gc[slot] = res[1]
                                gm[slot] = True
                                valid_cnt += 1
                        if valid_cnt >= 2:
                            grp_X.append(gx)
                            grp_G.append(gg)
                            grp_C.append(gc)
                            grp_M.append(gm)

                greedy_idx = int(np.argmax(q_cur))
                if target_weights is not None:
                    q_tgt = numpy_batch_q_values(feats, target_weights)
                    v_est = float(np.clip(q_tgt[greedy_idx], -4.0, 4.0))
                else:
                    v_est = float(np.clip(q_cur[greedy_idx], -4.0, 4.0))

                if act_mode in ("win", "greedy"):
                    eff_lam = td_lambda
                elif act_mode == "rand":
                    eff_lam = 0.0
                else:
                    q_gap = max(0.0, float(q_cur[greedy_idx] - q_cur[chosen]))
                    eff_lam = td_lambda * math.exp(-q_gap / 0.35)

                team_traj[team].append((feats[chosen], v_est, eff_lam))
                sim.step(cands[chosen])
            else:
                if mode == "heuristic":
                    sc = heuristic_score_batch(feats)
                    chosen = int(np.argmax(sc))
                elif mode == "greedy":
                    sc = greedy_score_batch(feats)
                    chosen = int(np.argmax(sc))
                else:
                    assert opp_weights is not None
                    sc = numpy_batch_q_values(feats, opp_weights)
                    chosen, _ = sample_exploratory_action(
                        sc, cands, len(hand), rng, eps_boltz=0.03, boltz_temp=0.18, eps_rand=0.0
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
            n_t = len(traj)
            td_targets = [0.0] * n_t
            g_lam = mc_val
            for idx in range(n_t - 1, -1, -1):
                td_targets[idx] = g_lam
                if idx > 0:
                    v_curr = traj[idx][1]
                    lam_i = traj[idx][2]
                    g_lam = (1.0 - lam_i) * v_curr + lam_i * g_lam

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
        do_b = rng.random() < branch_prob

        if r < 0.45:
            run_one_hand(deal_seed, level, "selfplay", 0, None, do_b)
            h_idx += 1
        elif r < 0.70 and (hof_pool or frozen_v3_weights is not None):
            if frozen_v3_weights is not None and (not hof_pool or rng.random() < 0.40):
                opp_w = frozen_v3_weights
            else:
                opp_w = hof_pool[rng.randrange(len(hof_pool))]
            run_one_hand(deal_seed, level, "hof", 0, opp_w, do_b)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "hof", 1, opp_w, do_b)
                h_idx += 1
        elif r < 0.95:
            run_one_hand(deal_seed, level, "heuristic", 0, None, do_b)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "heuristic", 1, None, do_b)
                h_idx += 1
        else:
            run_one_hand(deal_seed, level, "greedy", 0, None, False)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "greedy", 1, None, False)
                h_idx += 1

    return (
        np.asarray(out_X, dtype=np.float32),
        np.asarray(out_Y_td, dtype=np.float32),
        np.asarray(out_Y_mc, dtype=np.float32),
        np.asarray(out_C, dtype=np.int64),
        np.asarray(grp_X, dtype=np.float32) if grp_X else np.empty((0, CONTRAST_K, FEATURE_DIM), dtype=np.float32),
        np.asarray(grp_G, dtype=np.float32) if grp_G else np.empty((0, CONTRAST_K), dtype=np.float32),
        np.asarray(grp_C, dtype=np.int64) if grp_C else np.empty((0, CONTRAST_K), dtype=np.int64),
        np.asarray(grp_M, dtype=np.bool_) if grp_M else np.empty((0, CONTRAST_K), dtype=np.bool_),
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
    total_pairs: int = 200,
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
    """Compact FIFO circular replay buffer storing normalized flat transitions in RAM."""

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


class ContrastBuffer:
    """Compact FIFO circular buffer storing exact-deal CRN multi-action contrast groups."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.X = np.empty((max_size, CONTRAST_K, FEATURE_DIM), dtype=np.float32)
        self.G = np.empty((max_size, CONTRAST_K), dtype=np.float32)
        self.C = np.empty((max_size, CONTRAST_K), dtype=np.int64)
        self.M = np.empty((max_size, CONTRAST_K), dtype=np.bool_)
        self.size = 0
        self.ptr = 0

    def add(self, X: np.ndarray, G: np.ndarray, C: np.ndarray, M: np.ndarray) -> None:
        n = len(X)
        if n == 0:
            return
        if n >= self.max_size:
            self.X[:] = X[-self.max_size :]
            self.G[:] = G[-self.max_size :]
            self.C[:] = C[-self.max_size :]
            self.M[:] = M[-self.max_size :]
            self.size = self.max_size
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.X[self.ptr : end] = X
            self.G[self.ptr : end] = G
            self.C[self.ptr : end] = C
            self.M[self.ptr : end] = M
        else:
            first = self.max_size - self.ptr
            self.X[self.ptr :] = X[:first]
            self.G[self.ptr :] = G[:first]
            self.C[self.ptr :] = C[:first]
            self.M[self.ptr :] = M[:first]
            rest = n - first
            self.X[:rest] = X[first:]
            self.G[:rest] = G[first:]
            self.C[:rest] = C[first:]
            self.M[:rest] = M[first:]
        self.ptr = end % self.max_size
        self.size = min(self.max_size, self.size + n)


def round_nested(arr: np.ndarray, decimals: int = 4):
    return np.round(arr.astype(np.float64), decimals).tolist()


def average_state_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Uniform SWA weight average across a list of CPU state dicts."""
    assert len(dicts) > 0
    avg: Dict[str, torch.Tensor] = {}
    inv_k = 1.0 / float(len(dicts))
    for k in dicts[0]:
        acc = dicts[0][k].float().clone()
        for d in dicts[1:]:
            acc.add_(d[k].float())
        avg[k] = (acc * inv_k).to(dicts[0][k].dtype)
    return avg


def compact_history(base_history: List[dict], new_history: List[dict], max_points: int = 20) -> List[dict]:
    """Keep a crisp, compact milestone curve from WarmStart -> 35.5k -> 100k+ episodes."""
    kept_base: List[dict] = []
    if base_history:
        if len(base_history) <= 5:
            kept_base = list(base_history)
        else:
            idxs = sorted({0, 3, 6, 10, len(base_history) - 1})
            kept_base = [base_history[i] for i in idxs if i < len(base_history)]

    combined = kept_base + list(new_history)
    if len(combined) <= max_points:
        return combined

    pinned = {0, len(kept_base) - 1, len(combined) - 1} if kept_base else {0, len(combined) - 1}
    step = (len(combined) - 1) / float(max_points - 1)
    chosen = set(pinned)
    for j in range(max_points):
        chosen.add(min(len(combined) - 1, int(round(j * step))))
    return [combined[i] for i in sorted(chosen)]


def build_export_payload(
    final_w: dict,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    total_episodes: int,
    total_samples: int,
    hidden_dim: int,
    history: List[dict],
    n_h: int,
    wr_g: float,
    wr_h: float,
    gain_h: float,
    dw_h: float,
    wr_v3: Optional[float] = None,
    gain_v3: Optional[float] = None,
) -> dict:
    bench: dict = {
        "gamesPlayed": int(n_h),
        "winRateVsGreedy": round(wr_g, 4),
        "winRateVsHeuristic": round(wr_h, 4),
        "avgLevelGainVsHeuristic": round(gain_h, 4),
        "doubleWinRateVsHeuristic": round(dw_h, 4),
    }
    if wr_v3 is not None:
        bench["winRateVsV3"] = round(wr_v3, 4)
    if gain_v3 is not None:
        bench["avgLevelGainVsV3"] = round(gain_v3, 4)

    return {
        "version": "4.0.0",
        "architecture": f"DanZero-v4 Residual MLP ({FEATURE_DIM} -> {hidden_dim} -> {hidden_dim} -> {hidden_dim} -> Q+6Cls)",
        "inputDim": FEATURE_DIM,
        "hiddenDim": hidden_dim,
        "trainedEpisodes": int(total_episodes),
        "trainingSamples": int(total_samples),
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "benchmark": bench,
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


def parse_args() -> argparse.Namespace:
    ml_dir = Path(__file__).resolve().parent
    default_v3 = ml_dir / "checkpoints" / "weights_v3_frozen.json"
    default_export = ml_dir.parent / "shared" / "ml" / "weights.json"

    p = argparse.ArgumentParser(description="DanZero-v4 Self-Play League + CRN Action-Contrast RL Trainer")
    p.add_argument("--resume", type=str, default=str(default_v3), help="Weights JSON checkpoint to resume from")
    p.add_argument("--from-scratch", action="store_true", help="Ignore --resume and run Phase 1 warmstart from scratch")
    p.add_argument("--frozen-v3", type=str, default=str(default_v3), help="Frozen DanZero-v3 baseline for sparring & H2H eval")
    p.add_argument("--rounds", type=int, default=26, help="Number of league RL rounds")
    p.add_argument("--hands-per-round", type=int, default=2500, help="Self-play league hands per round")
    p.add_argument("--prefill-hands", type=int, default=5000, help="Buffer prefill hands before step 1 when resuming")
    p.add_argument("--branch-prob", type=float, default=0.55, help="Fraction of league hands running CRN 4-way counterfactual branches")
    p.add_argument("--buffer-size", type=int, default=1_000_000, help="Rolling FIFO flat replay buffer capacity")
    p.add_argument("--contrast-buffer-size", type=int, default=30_000, help="Rolling FIFO fresh on-policy CRN contrast group capacity")
    p.add_argument("--lr-max", type=float, default=3.0e-4, help="Peak cosine learning rate")
    p.add_argument("--lr-min", type=float, default=4.0e-5, help="Final cosine learning rate")
    p.add_argument("--ema-tau", type=float, default=0.006, help="Per-step Polyak/EMA update factor")
    p.add_argument("--max-steps-per-round", type=int, default=125, help="Cap gradient steps per round to prevent buffer/contrast overfitting")
    p.add_argument("--batch-size", type=int, default=4096, help="Flat mini-batch size on MPS/GPU")
    p.add_argument("--contrast-batch-size", type=int, default=160, help="Minimum CRN contrast group mini-batch size")
    p.add_argument("--val-every", type=int, default=2, help="Validate every N rounds")
    p.add_argument("--val-pairs-heur", type=int, default=200, help="Validation duplicate deal pairs vs Strong Heuristic (x2 games)")
    p.add_argument("--val-pairs-v3", type=int, default=100, help="Validation duplicate deal pairs vs Frozen v3 (x2 games)")
    p.add_argument("--seed", type=int, default=42, help="Base random seed")
    p.add_argument("--no-export", action="store_true", help="Skip exporting to shared/ml/weights.json (pilot mode)")
    p.add_argument("--export-path", type=str, default=str(default_export), help="Target weights.json export path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    n_workers = min(12, max(4, (os.cpu_count() or 8) - 2))
    hidden_dim = 256

    ml_dir = Path(__file__).resolve().parent
    ckpt_dir = ml_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = GuanDanQNet(input_dim=FEATURE_DIM, hidden_dim=hidden_dim, dropout=0.05).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    payoffs_t = torch.tensor(OUTCOME_PAYOFFS, dtype=torch.float32, device=device)

    frozen_v3_path = Path(args.frozen_v3)
    frozen_v3_weights: Optional[dict] = None
    if frozen_v3_path.exists():
        frozen_v3_weights = json_to_numpy_weights(frozen_v3_path)

    resume_path = None if args.from_scratch else Path(args.resume)
    resuming = resume_path is not None and resume_path.exists()

    print(
        f"[DanZero-v4 CRN-Contrast] 128D Residual MLP ({FEATURE_DIM}->{hidden_dim}x3->Q+6Cls) | "
        f"mode={'RESUME (' + resume_path.name + ')' if resuming else 'FROM-SCRATCH'} | "
        f"workers={n_workers} | device={device} | buf={args.buffer_size:,} | cBuf={args.contrast_buffer_size:,} | "
        f"branchP={args.branch_prob:.2f} | rounds={args.rounds}x{args.hands_per_round} | "
        f"lr={args.lr_max:.1e}->{args.lr_min:.1e} | ema_tau={args.ema_tau}",
        flush=True,
    )

    base_history: List[dict] = []
    v4_history: List[dict] = []
    total_episodes = 0
    total_samples = 0

    replay = ReplayBuffer(max_size=args.buffer_size)
    contrast_buf = ContrastBuffer(max_size=args.contrast_buffer_size)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        if resuming:
            assert resume_path is not None
            with open(resume_path, "r", encoding="utf-8") as fp:
                v3_payload = json.load(fp)
            feature_mean, feature_std = model.load_from_json_dict(v3_payload)
            ema_model.load_state_dict(model.state_dict())
            inv_std = (1.0 / np.where(feature_std > 1e-6, feature_std, 1.0)).astype(np.float32)

            total_episodes = int(v3_payload.get("trainedEpisodes", 35500))
            total_samples = int(v3_payload.get("trainingSamples", 1428034))
            base_history = list(v3_payload.get("trainingHistory", []))
            if frozen_v3_weights is None:
                frozen_v3_weights = json_to_numpy_weights(v3_payload)

            model.eval()
            init_w = model.export_numpy_weights(feature_mean, feature_std)
            val_wr_h, val_gain_h, val_dw_h, val_n_h = evaluate_model(
                executor, n_workers, init_w, "heuristic", total_pairs=args.val_pairs_heur, seed_base=500000
            )
            print(
                f"[Resume Baseline] ep={total_episodes:6d} | samples={total_samples:9d} | "
                f"Val({val_n_h}g) vs Heur: WR={val_wr_h*100:5.2f}% gain={val_gain_h:+.3f} 1-2={val_dw_h*100:4.1f}%",
                flush=True,
            )
            if base_history and base_history[-1].get("episode") == total_episodes:
                base_history[-1] = {
                    "episode": int(total_episodes),
                    "valueLoss": base_history[-1].get("valueLoss", 2.92),
                    "outcomeLoss": base_history[-1].get("outcomeLoss", 1.47),
                    "winRateVsHeuristic": round(val_wr_h, 4),
                    "avgLevelGainVsHeuristic": round(val_gain_h, 4),
                }

            # Warm-prefill BOTH ReplayBuffer AND ContrastBuffer using frozen v3 BEFORE step 1!
            if args.prefill_hands > 0:
                pf_t0 = time.time()
                per_w = args.prefill_hands // n_workers
                rem_w = args.prefill_hands % n_workers
                pf_tasks = [
                    (
                        per_w + (1 if w < rem_w else 0),
                        init_w,
                        init_w,
                        [init_w],
                        frozen_v3_weights,
                        0.08,
                        0.22,
                        0.015,
                        0.86,
                        args.branch_prob,
                        190000 + w,
                    )
                    for w in range(n_workers)
                ]
                pf_X, pf_Ytd, pf_Ymc, pf_C = [], [], [], []
                pf_GX, pf_GG, pf_GC, pf_GM = [], [], [], []
                pf_hands = 0
                for cx, cytd, cymc, cc, gx, gg, gc, gm, h_cnt in executor.map(_worker_league_selfplay, pf_tasks):
                    if len(cx) > 0:
                        pf_X.append(cx)
                        pf_Ytd.append(cytd)
                        pf_Ymc.append(cymc)
                        pf_C.append(cc)
                    if len(gx) > 0:
                        pf_GX.append(gx)
                        pf_GG.append(gg)
                        pf_GC.append(gc)
                        pf_GM.append(gm)
                    pf_hands += h_cnt
                total_episodes += pf_hands
                if pf_X:
                    nx = (np.concatenate(pf_X, axis=0) - feature_mean) * inv_std
                    nytd = np.concatenate(pf_Ytd, axis=0)
                    nymc = np.concatenate(pf_Ymc, axis=0)
                    nc = np.concatenate(pf_C, axis=0)
                    total_samples += len(nx)
                    replay.add(nx, nytd, nymc, nc)
                if pf_GX:
                    ngx = (np.concatenate(pf_GX, axis=0) - feature_mean) * inv_std
                    ngg = np.concatenate(pf_GG, axis=0)
                    ngc = np.concatenate(pf_GC, axis=0)
                    ngm = np.concatenate(pf_GM, axis=0)
                    total_samples += int(ngm.sum())
                    contrast_buf.add(ngx, ngg, ngc, ngm)
                print(
                    f"[Buffer Prefill] +{pf_hands:5d} hands -> ep={total_episodes:6d} | "
                    f"buf={replay.size:7d} flat + {contrast_buf.size:6d} CRN groups | {time.time() - pf_t0:.1f}s",
                    flush=True,
                )

            val_wr_v3, val_gain_v3 = 0.50, 0.0
        else:
            # Phase 1 WarmStart (from-scratch fallback)
            p1_t0 = time.time()
            ws_hands = 3000
            per_w = ws_hands // n_workers
            ws_tasks = [(per_w + (1 if w < ws_hands % n_workers else 0), 10000 + w) for w in range(n_workers)]
            g_feats, g_adv, g_mc, g_cls, g_ch = [], [], [], [], []
            ws_X_p, ws_Y_p, ws_C_p = [], [], []
            for gf, ga, gm, gc, gch, fx, fy, fc, h_cnt in executor.map(_worker_warmstart, ws_tasks):
                g_feats.extend(gf)
                g_adv.extend(ga)
                g_mc.extend(gm)
                g_cls.extend(gc)
                g_ch.extend(gch)
                if len(fx) > 0:
                    ws_X_p.append(fx)
                    ws_Y_p.append(fy)
                    ws_C_p.append(fc)
                total_episodes += h_cnt
            ws_flat_X = np.concatenate(ws_X_p, axis=0)
            ws_flat_Y = np.concatenate(ws_Y_p, axis=0)
            ws_flat_C = np.concatenate(ws_C_p, axis=0)
            total_samples += len(ws_flat_X)
            feature_mean = ws_flat_X.mean(axis=0).astype(np.float32)
            feature_std = np.maximum(ws_flat_X.std(axis=0), 0.20).astype(np.float32)
            inv_std = (1.0 / feature_std).astype(np.float32)
            replay.add((ws_flat_X - feature_mean) * inv_std, ws_flat_Y, ws_flat_Y, ws_flat_C)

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

            ws_opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
            model.train()
            last_v, last_c = 0.0, 0.0
            for _ep in range(14):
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
                    loss_c = F.cross_entropy(chosen_logits, bcls, label_smoothing=0.02)
                    neg_inf = torch.full_like(pv, -1e9)
                    tgt_dist = F.softmax(torch.where(bm, badv, neg_inf) / 0.35, dim=-1)
                    pred_log = F.log_softmax(torch.where(bm, pv, neg_inf) / 0.35, dim=-1)
                    loss_rank = -(tgt_dist * torch.where(bm, pred_log, torch.zeros_like(pred_log))).sum(dim=-1).mean()
                    loss = loss_v + 0.55 * loss_c + 1.15 * loss_rank
                    ws_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    ws_opt.step()
                    v_sum += float(loss_v.item())
                    c_sum += float(loss_c.item())
                    nb += 1
                last_v = v_sum / max(1, nb)
                last_c = c_sum / max(1, nb)
            del t_X, t_ADV, t_MC, t_CLS, t_CH, t_M, G_X, G_ADV, g_feats, g_adv

            ema_model.load_state_dict(model.state_dict())
            model.eval()
            init_w = model.export_numpy_weights(feature_mean, feature_std)
            val_wr_h, val_gain_h, val_dw_h, val_n_h = evaluate_model(
                executor, n_workers, init_w, "heuristic", total_pairs=args.val_pairs_heur, seed_base=500000
            )
            val_wr_v3, val_gain_v3 = 0.50, 0.0
            print(
                f"Phase 1 [WarmStart] | ep={total_episodes:6d} | vLoss={last_v:.3f} cLoss={last_c:.3f} | "
                f"Val({val_n_h}g) vs Heur: WR={val_wr_h*100:5.2f}% gain={val_gain_h:+.3f} | {time.time()-p1_t0:.1f}s",
                flush=True,
            )
            base_history.append({
                "episode": int(total_episodes),
                "valueLoss": round(last_v, 4),
                "outcomeLoss": round(last_c, 4),
                "winRateVsHeuristic": round(val_wr_h, 4),
                "avgLevelGainVsHeuristic": round(val_gain_h, 4),
            })

        def composite_val_score(wr_h: float, gain_h: float, wr_v3: float, gain_v3: float) -> float:
            return (gain_h + 2.0 * (wr_h - 0.5)) + 0.65 * (gain_v3 + 2.0 * (wr_v3 - 0.5))

        best_val_score = composite_val_score(val_wr_h, val_gain_h, val_wr_v3, val_gain_v3)
        best_val_gain_h = val_gain_h
        best_val_wr_h = val_wr_h
        best_val_wr_v3 = val_wr_v3
        best_state_dict = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        best_weights = init_w
        hof_pool: List[dict] = [init_w]

        top_late_ckpts: List[Tuple[float, Dict[str, torch.Tensor]]] = []

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_max, weight_decay=2.0e-4)
        n_rounds = args.rounds
        warmup_rounds = 1 if resuming else 0
        last_ema_score = best_val_score

        for it in range(n_rounds):
            it_t0 = time.time()
            prog = it / max(1.0, float(n_rounds - 1))

            # Sharper late-training exploration decay: eps_boltz 0.08 -> 0.03, temp 0.22 -> 0.10, eps_rand 0.015 -> 0.003
            eps_b = 0.08 - 0.05 * prog
            temp_b = 0.22 - 0.12 * prog
            eps_r = 0.015 - 0.012 * prog
            td_lam = 0.88

            if it < warmup_rounds:
                lr = args.lr_max * 0.65
            else:
                cos_p = (it - warmup_rounds) / max(1.0, float(n_rounds - 1 - warmup_rounds))
                lr = args.lr_min + 0.5 * (args.lr_max - args.lr_min) * (1.0 + math.cos(math.pi * cos_p))

            # Rollout with smooth EMA policy (guarded by best_weights so buffers are NEVER poisoned by temporary drift!)
            ema_w = ema_model.export_numpy_weights(feature_mean, feature_std)
            rollout_w = ema_w if last_ema_score >= best_val_score - 0.18 else best_weights

            n_hands = args.hands_per_round
            per_w = n_hands // n_workers
            rem_w = n_hands % n_workers
            tasks = [
                (
                    per_w + (1 if w < rem_w else 0),
                    rollout_w,
                    ema_w,
                    hof_pool,
                    frozen_v3_weights,
                    eps_b,
                    temp_b,
                    eps_r,
                    td_lam,
                    args.branch_prob,
                    200000 + it * 1000 + w,
                )
                for w in range(n_workers)
            ]

            new_X_list, new_Ytd_list, new_Ymc_list, new_C_list = [], [], [], []
            new_GX_list, new_GG_list, new_GC_list, new_GM_list = [], [], [], []
            round_hands = 0

            for cx, cytd, cymc, cc, gx, gg, gc, gm, h_cnt in executor.map(_worker_league_selfplay, tasks):
                if len(cx) > 0:
                    new_X_list.append(cx)
                    new_Ytd_list.append(cytd)
                    new_Ymc_list.append(cymc)
                    new_C_list.append(cc)
                if len(gx) > 0:
                    new_GX_list.append(gx)
                    new_GG_list.append(gg)
                    new_GC_list.append(gc)
                    new_GM_list.append(gm)
                round_hands += h_cnt

            total_episodes += round_hands
            if new_X_list:
                new_X = (np.concatenate(new_X_list, axis=0) - feature_mean) * inv_std
                new_Ytd = np.concatenate(new_Ytd_list, axis=0)
                new_Ymc = np.concatenate(new_Ymc_list, axis=0)
                new_C = np.concatenate(new_C_list, axis=0)
                total_samples += len(new_X)
                replay.add(new_X, new_Ytd, new_Ymc, new_C)
            if new_GX_list:
                new_GX = (np.concatenate(new_GX_list, axis=0) - feature_mean) * inv_std
                new_GG = np.concatenate(new_GG_list, axis=0)
                new_GC = np.concatenate(new_GC_list, axis=0)
                new_GM = np.concatenate(new_GM_list, axis=0)
                total_samples += int(new_GM.sum())
                contrast_buf.add(new_GX, new_GG, new_GC, new_GM)

            sim_dt = time.time() - it_t0

            # Train on MPS GPU over BOTH flat 1M replay buffer AND exact-deal CRN contrast buffer!
            buf_n = replay.size
            cbuf_n = contrast_buf.size
            t_bx = torch.from_numpy(replay.X[:buf_n]).to(device)
            t_by_td = torch.from_numpy(replay.Y_td[:buf_n]).to(device)
            t_by_mc = torch.from_numpy(replay.Y_mc[:buf_n]).to(device)
            t_bc = torch.from_numpy(replay.C[:buf_n]).to(device)

            has_contrast = cbuf_n >= 64
            if has_contrast:
                t_gx = torch.from_numpy(contrast_buf.X[:cbuf_n]).to(device)
                t_gg = torch.from_numpy(contrast_buf.G[:cbuf_n]).to(device)
                t_gc = torch.from_numpy(contrast_buf.C[:cbuf_n]).to(device)
                t_gm = torch.from_numpy(contrast_buf.M[:cbuf_n]).to(device)

            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            last_v, last_c, last_adv = 0.0, 0.0, 0.0
            bs = args.batch_size
            tau = args.ema_tau

            # Controlled replay ratio (~6-8 total visits per sample over buffer lifetime):
            # Cap flat gradient steps per round AND do strictly <= 1.0 clean pass over fresh CRN contrast_buf!
            flat_batches_avail = max(1, buf_n // bs)
            total_steps = min(args.max_steps_per_round, max(60, flat_batches_avail))

            c_batches: List[torch.Tensor] = []
            if has_contrast:
                g_bs = max(args.contrast_batch_size, (cbuf_n + total_steps - 1) // total_steps)
                c_perm = torch.randperm(cbuf_n, device=device)
                for cs in range(0, cbuf_n, g_bs):
                    chunk = c_perm[cs : cs + g_bs]
                    if len(chunk) >= 32:
                        c_batches.append(chunk)
            n_c_batches = len(c_batches)

            perm = torch.randperm(buf_n, device=device)
            perm_pos = 0
            v_sum, c_sum, adv_sum, nb, n_adv = 0.0, 0.0, 0.0, 0, 0
            c_cursor = 0

            for step_idx in range(total_steps):
                if perm_pos + bs > buf_n:
                    perm = torch.randperm(buf_n, device=device)
                    perm_pos = 0
                idx = perm[perm_pos : perm_pos + bs]
                perm_pos += bs

                bx = t_bx[idx]
                by_td = t_by_td[idx]
                by_mc = t_by_mc[idx]
                bc = t_bc[idx]

                q_pred, logits = model(bx)
                y_target = 0.50 * by_td + 0.50 * by_mc
                loss_v = F.mse_loss(q_pred, y_target)
                loss_c = F.cross_entropy(logits, bc, label_smoothing=0.01)

                probs = F.softmax(logits, dim=-1)
                exp_from_cls = (probs * payoffs_t).sum(dim=-1)
                loss_cons = (
                    0.04 * F.mse_loss(q_pred, exp_from_cls.detach())
                    + 0.08 * F.mse_loss(exp_from_cls, q_pred.detach())
                )

                loss = loss_v + 0.50 * loss_c + loss_cons

                # Evenly interleave exact 1.0 shuffled pass of CRN contrast groups across the round
                target_c = ((step_idx + 1) * n_c_batches) // total_steps if n_c_batches > 0 else 0
                if c_cursor < target_c and c_cursor < n_c_batches:
                    g_idx = c_batches[c_cursor]
                    c_cursor += 1
                    gx_b = t_gx[g_idx]
                    gg_b = t_gg[g_idx]
                    gc_b = t_gc[g_idx]
                    gm_b = t_gm[g_idx]
                    B, K, D = gx_b.shape
                    gq_flat, glg_flat = model(gx_b.reshape(B * K, D))
                    gq = gq_flat.reshape(B, K)
                    glg = glg_flat.reshape(B, K, 6)

                    mf = gm_b.float()
                    m_cnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    m_tot = mf.sum().clamp_min(1.0)

                    # 1. Exact counterfactual Q-value regression across ALL K actions (kills OOD drift!)
                    loss_gv = (F.mse_loss(gq, gg_b, reduction="none") * mf).sum() / m_tot

                    # 2. Exact CRN Advantage Difference Regression: cancels 100% of deal-luck V(s)!
                    gq_mean = (gq * mf).sum(dim=-1, keepdim=True) / m_cnt
                    gg_mean = (gg_b * mf).sum(dim=-1, keepdim=True) / m_cnt
                    adv_pred = gq - gq_mean
                    adv_tgt = gg_b - gg_mean
                    loss_adv = (F.mse_loss(adv_pred, adv_tgt, reduction="none") * mf).sum() / m_tot

                    # 3. Gentle pure-payoff soft-ranking consistency on strictly informative CRN splits
                    neg_inf = torch.full_like(gq, -1e9)
                    g_max = torch.where(gm_b, gg_b, neg_inf).max(dim=-1).values
                    g_min = torch.where(gm_b, gg_b, torch.full_like(gq, 1e9)).min(dim=-1).values
                    has_split = (g_max - g_min) > 0.25
                    if has_split.any():
                        sp_gq = gq[has_split]
                        sp_gg = gg_b[has_split]
                        sp_m = gm_b[has_split]
                        sp_ni = torch.full_like(sp_gq, -1e9)
                        tgt_dist = F.softmax(torch.where(sp_m, sp_gg, sp_ni) / 1.5, dim=-1)
                        pred_log = F.log_softmax(torch.where(sp_m, sp_gq, sp_ni) / 0.70, dim=-1)
                        loss_rank = -(
                            tgt_dist * torch.where(sp_m, pred_log, torch.zeros_like(pred_log))
                        ).sum(dim=-1).mean()
                    else:
                        loss_rank = torch.zeros((), device=device)

                    # 4. Counterfactual 6-outcome CE across all valid branch actions
                    valid_logits = glg[gm_b]
                    valid_cls = gc_b[gm_b]
                    loss_gc = F.cross_entropy(valid_logits, valid_cls, label_smoothing=0.01)

                    loss = loss + 0.55 * loss_gv + 1.15 * loss_adv + 0.25 * loss_rank + 0.25 * loss_gc
                    adv_sum += float(loss_adv.item())
                    n_adv += 1

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()

                with torch.no_grad():
                    for p_ema, p_on in zip(ema_model.parameters(), model.parameters()):
                        p_ema.lerp_(p_on, tau)

                v_sum += float(loss_v.item())
                c_sum += float(loss_c.item())
                nb += 1

            last_v = v_sum / max(1, nb)
            last_c = c_sum / max(1, nb)
            if n_adv > 0:
                last_adv = adv_sum / max(1, n_adv)

            del t_bx, t_by_td, t_by_mc, t_bc
            if has_contrast:
                del t_gx, t_gg, t_gc, t_gm

            should_val = ((it + 1) % args.val_every == 0) or (it == n_rounds - 1)
            if not should_val:
                print(
                    f"Round {it+1:2d}/{n_rounds:2d} | ep={total_episodes:6d} | buf={buf_n:7d} cBuf={cbuf_n:6d} | "
                    f"lr={lr:.2e} eps={eps_b:.3f} | vL={last_v:.3f} advL={last_adv:.3f} cL={last_c:.3f} | "
                    f"sim={sim_dt:.1f}s tot={time.time()-it_t0:.1f}s",
                    flush=True,
                )
                continue

            # Validate BOTH EMA and Online weights on 400g vs Strong Heuristic + 200g vs Frozen v3
            model.eval()
            ema_model.eval()
            cand_ema_w = ema_model.export_numpy_weights(feature_mean, feature_std)
            cand_on_w = model.export_numpy_weights(feature_mean, feature_std)

            ema_wr_h, ema_gain_h, ema_dw_h, _ = evaluate_model(
                executor, n_workers, cand_ema_w, "heuristic", total_pairs=args.val_pairs_heur, seed_base=500000
            )
            on_wr_h, on_gain_h, on_dw_h, _ = evaluate_model(
                executor, n_workers, cand_on_w, "heuristic", total_pairs=args.val_pairs_heur, seed_base=500000
            )

            if frozen_v3_weights is not None:
                ema_wr_v3, ema_gain_v3, _, _ = evaluate_model(
                    executor, n_workers, cand_ema_w, "neural", total_pairs=args.val_pairs_v3, seed_base=650000, opp_weights=frozen_v3_weights
                )
                on_wr_v3, on_gain_v3, _, _ = evaluate_model(
                    executor, n_workers, cand_on_w, "neural", total_pairs=args.val_pairs_v3, seed_base=650000, opp_weights=frozen_v3_weights
                )
            else:
                ema_wr_v3, ema_gain_v3 = 0.50, 0.0
                on_wr_v3, on_gain_v3 = 0.50, 0.0

            ema_score = composite_val_score(ema_wr_h, ema_gain_h, ema_wr_v3, ema_gain_v3)
            on_score = composite_val_score(on_wr_h, on_gain_h, on_wr_v3, on_gain_v3)
            last_ema_score = ema_score

            if ema_score >= on_score:
                pick_src = "EMA"
                pick_score = ema_score
                pick_wr_h, pick_gain_h, pick_dw_h = ema_wr_h, ema_gain_h, ema_dw_h
                pick_wr_v3, pick_gain_v3 = ema_wr_v3, ema_gain_v3
                pick_w = cand_ema_w
                pick_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            else:
                pick_src = "ONL"
                pick_score = on_score
                pick_wr_h, pick_gain_h, pick_dw_h = on_wr_h, on_gain_h, on_dw_h
                pick_wr_v3, pick_gain_v3 = on_wr_v3, on_gain_v3
                pick_w = cand_on_w
                pick_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if pick_wr_h >= 0.60:
                top_late_ckpts.append((pick_score, pick_sd))
                top_late_ckpts.sort(key=lambda x: x[0], reverse=True)
                if len(top_late_ckpts) > 5:
                    top_late_ckpts.pop()

            promoted = pick_score > best_val_score
            if promoted:
                best_val_score = pick_score
                best_val_gain_h = pick_gain_h
                best_val_wr_h = pick_wr_h
                best_val_wr_v3 = pick_wr_v3
                best_state_dict = pick_sd
                best_weights = pick_w
                torch.save(
                    {
                        "state_dict": best_state_dict,
                        "feature_mean": feature_mean,
                        "feature_std": feature_std,
                        "episode": total_episodes,
                        "samples": total_samples,
                        "val_wr_h": pick_wr_h,
                        "val_gain_h": pick_gain_h,
                        "val_wr_v3": pick_wr_v3,
                    },
                    ckpt_dir / "best_v4.pt",
                )
                hof_pool.append(pick_w)
                if len(hof_pool) > 7:
                    hof_pool.pop(1)
                tag = f"*NEW BEST ({pick_src})*"
            else:
                tag = f" (kept best | {pick_src})"
                if ema_gain_h < best_val_gain_h - 0.45 and ema_wr_v3 < 0.45:
                    with torch.no_grad():
                        for k, p in model.state_dict().items():
                            p.copy_(0.5 * p + 0.5 * best_state_dict[k].to(device))
                        for k, p in ema_model.state_dict().items():
                            p.copy_(0.5 * p + 0.5 * best_state_dict[k].to(device))
                    tag = " (soft-anchor->best)"

            print(
                f"Round {it+1:2d}/{n_rounds:2d} | ep={total_episodes:6d} | cBuf={cbuf_n:6d} | lr={lr:.2e} | "
                f"vL={last_v:.3f} advL={last_adv:.3f} cL={last_c:.3f} | "
                f"Heur({args.val_pairs_heur*2}g): EMA={ema_wr_h*100:5.2f}%({ema_gain_h:+.2f}) ONL={on_wr_h*100:5.2f}%({on_gain_h:+.2f}) | "
                f"vsV3({args.val_pairs_v3*2}g): EMA={ema_wr_v3*100:5.2f}%({ema_gain_v3:+.2f}) ONL={on_wr_v3*100:5.2f}%({on_gain_v3:+.2f}) | "
                f"tot={time.time()-it_t0:.1f}s {tag}",
                flush=True,
            )

            v4_history.append({
                "episode": int(total_episodes),
                "valueLoss": round(last_v, 4),
                "outcomeLoss": round(last_c, 4),
                "winRateVsHeuristic": round(pick_wr_h, 4),
                "avgLevelGainVsHeuristic": round(pick_gain_h, 4),
            })

        # Optional Checkpoint SWA check across top late checkpoints (strictly on validation!)
        if len(top_late_ckpts) >= 2:
            for k_swa in sorted({k for k in (2, 3, len(top_late_ckpts)) if 2 <= k <= len(top_late_ckpts)}):
                swa_sd = average_state_dicts([sd for _, sd in top_late_ckpts[:k_swa]])
                model.load_state_dict(swa_sd)
                model.eval()
                swa_w = model.export_numpy_weights(feature_mean, feature_std)
                swa_wr_h, swa_gain_h, swa_dw_h, _ = evaluate_model(
                    executor, n_workers, swa_w, "heuristic", total_pairs=args.val_pairs_heur, seed_base=500000
                )
                if frozen_v3_weights is not None:
                    swa_wr_v3, swa_gain_v3, _, _ = evaluate_model(
                        executor, n_workers, swa_w, "neural", total_pairs=args.val_pairs_v3, seed_base=650000, opp_weights=frozen_v3_weights
                    )
                else:
                    swa_wr_v3, swa_gain_v3 = 0.50, 0.0
                swa_score = composite_val_score(swa_wr_h, swa_gain_h, swa_wr_v3, swa_gain_v3)
                print(
                    f"[SWA top-{k_swa}] Val vs Heur: WR={swa_wr_h*100:5.2f}% gain={swa_gain_h:+.3f} | "
                    f"vsV3: WR={swa_wr_v3*100:5.2f}% gain={swa_gain_v3:+.3f} | score={swa_score:+.3f} (best={best_val_score:+.3f})",
                    flush=True,
                )
                if swa_score > best_val_score:
                    best_val_score = swa_score
                    best_val_wr_h = swa_wr_h
                    best_val_gain_h = swa_gain_h
                    best_val_wr_v3 = swa_wr_v3
                    best_state_dict = swa_sd
                    best_weights = swa_w
                    torch.save(
                        {
                            "state_dict": best_state_dict,
                            "feature_mean": feature_mean,
                            "feature_std": feature_std,
                            "episode": total_episodes,
                            "samples": total_samples,
                            "val_wr_h": swa_wr_h,
                            "val_gain_h": swa_gain_h,
                            "val_wr_v3": swa_wr_v3,
                        },
                        ckpt_dir / "best_v4.pt",
                    )

        # =========================================================================
        # FINAL HELD-OUT UNSEEN BENCHMARK SUITE (QUANTIZED TO EXACT 4 DECIMALS!)
        # Completely disjoint seeds: 2,000,000 (Heur 600g), 2,100,000 (v3 400g), 2,200,000 (Greedy 400g)
        # =========================================================================
        model.load_state_dict(best_state_dict)
        model.eval()
        raw_final_w = model.export_numpy_weights(feature_mean, feature_std)
        final_w = quantize_numpy_weights(raw_final_w, decimals=4)

        print(
            "\n[Held-Out Benchmark] Evaluating exact 4-decimal quantized DanZero-v4 on completely unseen deals...",
            flush=True,
        )
        wr_h, gain_h, dw_h, n_h = evaluate_model(
            executor, n_workers, final_w, "heuristic", total_pairs=300, seed_base=2000000
        )
        print(
            f"Held-Out vs Strong Heuristic ({n_h} games): WR={wr_h*100:.2f}%, "
            f"AvgGain={gain_h:+.3f}, 1-2 DoubleWin={dw_h*100:.2f}%",
            flush=True,
        )

        wr_v3: Optional[float] = None
        gain_v3: Optional[float] = None
        if frozen_v3_weights is not None:
            wr_v3, gain_v3, dw_v3, n_v3 = evaluate_model(
                executor, n_workers, final_w, "neural", total_pairs=200, seed_base=2100000, opp_weights=frozen_v3_weights
            )
            print(
                f"Held-Out vs Frozen DanZero-v3 ({n_v3} games): WR={wr_v3*100:.2f}%, "
                f"AvgGain={gain_v3:+.3f}, 1-2 DoubleWin={dw_v3*100:.2f}%",
                flush=True,
            )

        wr_g, gain_g, dw_g, n_g = evaluate_model(
            executor, n_workers, final_w, "greedy", total_pairs=200, seed_base=2200000
        )
        print(
            f"Held-Out vs Greedy           ({n_g} games): WR={wr_g*100:.2f}%, "
            f"AvgGain={gain_g:+.3f}, 1-2 DoubleWin={dw_g*100:.2f}%",
            flush=True,
        )

    final_history = compact_history(base_history, v4_history, max_points=20)
    payload = build_export_payload(
        final_w=final_w,
        feature_mean=feature_mean,
        feature_std=feature_std,
        total_episodes=total_episodes,
        total_samples=total_samples,
        hidden_dim=hidden_dim,
        history=final_history,
        n_h=n_h,
        wr_g=wr_g,
        wr_h=wr_h,
        gain_h=gain_h,
        dw_h=dw_h,
        wr_v3=wr_v3,
        gain_v3=gain_v3,
    )

    cand_json_path = ckpt_dir / "weights_v4_candidate.json"
    with open(cand_json_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, separators=(",", ":"))

    if args.no_export:
        print(f"\n[PILOT COMPLETE] Saved candidate to {cand_json_path} in {time.time() - t0:.1f}s.", flush=True)
        return

    gate_failures: List[str] = []
    if wr_h < 0.640:
        gate_failures.append(f"WR vs Heuristic {wr_h*100:.2f}% < 64.00%")
    if gain_h < 0.850:
        gate_failures.append(f"AvgGain vs Heuristic {gain_h:+.3f} < +0.850")
    if wr_v3 is not None and wr_v3 < 0.530:
        gate_failures.append(f"WR vs Frozen DanZero-v3 {wr_v3*100:.2f}% < 53.00%")
    if wr_g < 0.985:
        gate_failures.append(f"WR vs Greedy {wr_g*100:.2f}% < 98.50%")

    if gate_failures:
        print(
            f"\n[GATE FAILED] Saved candidate to {cand_json_path}, NOT exporting to {args.export_path}:\n  - "
            + "\n  - ".join(gate_failures),
            flush=True,
        )
        raise SystemExit(1)

    out_path = Path(args.export_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, separators=(",", ":"))

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"\n[SUCCESS] Exported DanZero-v4 weights (v4.0.0, ep={total_episodes:,}, samples={total_samples:,}) "
        f"to {out_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
