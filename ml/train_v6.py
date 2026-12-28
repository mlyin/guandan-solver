"""
DanZero-v6: 224D Multi-Head Cross-Action Self-Attention ResNet + PFSP League +
PerfectDou CTDE Oracle-Critic + Distilled 4-Hand WorldValueNet Trainer for Pagat.com Guan Dan.

Major Architectural & Algorithmic Upgrades over DanZero-v5:
1. 224D Level-Invariant Features (Block K [192..223]): post-move control-card retention
   (remaining RJ/BJ/Lv/Wilds/lv13, guaranteed boss groups & boss/turn coverage), post-move
   regrouping quality (new low singles, pairs/FH deltas, split-break & wild efficiency),
   partner/opponent void & tempo signals, and 2v2 trick-count race differentials
   (exact 0.000e+00 Python <-> TypeScript parity; [0..191] bit-identical to DanZero-v5).
2. DanZeroV6Net (224 -> 384 -> 384 -> Pre-LN 4-Head Cross-Action Self-Attention [4x48=192]
   -> [Mean+Max Set-Context Pool + fc3(384)] -> Q(1) + 6Cls + StateValue V(s), ~1.07M params).
   Every candidate move attends pairwise to every competing legal move before global pooling.
3. Prioritized Fictitious Self-Play (PFSP) League Pool:
   - Maintains live win-rate estimates vs Frozen DanZero-v5 + top historical DanZero-v6 checkpoints
     and samples harder opponents via AlphaStar f_hard(p) = (1 - p)^2 in exact duplicate pairs,
     eliminating cyclic forgetting while continuously pushing ceiling above DanZero-v5!
4. Continuously Updated 512D PerfectDou CTDE Oracle Critic (strictly `eval_seat = next_seat`
   zero-sum sign-flip so `rel_turn == 0` stays 100% in-distribution) + Unbiased MSE Advantage
   regression + Exact-Deal 4-Way CRN Rollouts + Distilled Compact WorldValueNet (120->192->192->1)
   weighted toward endgame states for ultra-fast (~45us) PIMC alpha-beta leaf evaluation!
5. Seamless Phase 1 Knowledge Distillation from Frozen DanZero-v5 (`weights_v5_frozen.json`),
   per-round checkpointing (`latest_v6.pt`, `best_v6.pt`, `weights_v6_best.json`), `--resume-ckpt`,
   and full 2,000-game (1,000-pair) unseen duplicate validation across all 13 levels (`Lv2..LvA`).
"""
from __future__ import annotations

import os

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
import resource
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import (
    FEATURE_DIM,
    ORACLE_DIM,
    HandPartition,
    extract_batch_features,
    extract_oracle_state_features,
    partition_hand,
)
from guandan_env import Combo, HandSimulator, generate_legal_moves
from model import (
    DanZeroV6Net,
    PerfectOracleCritic,
    WorldValueNet,
    json_to_numpy_weights,
    numpy_batch_q_values,
    numpy_oracle_values,
    quantize_numpy_weights,
)

# Win-First + Level-Gain Pareto payoffs (exact scale-alignment with Frozen v5 & solver alpha-beta 0.9x)
WIN_FIRST_PAYOFFS = [4.0, 3.0, 2.5, -2.5, -3.0, -4.0]
MENU_MAX = 24
CONTRAST_K = 4


def clone_sim(sim: HandSimulator) -> HandSimulator:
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


def heuristic_score_batch(feats: np.ndarray) -> np.ndarray:
    """Fixed reference Strong Heuristic baseline (unchanged from v1..v5 for apples-to-apples benchmarking)."""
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


def greedy_score_batch(feats: np.ndarray) -> np.ndarray:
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


def pack_menu_indices(
    scores: np.ndarray,
    cands: List[Optional[Combo]],
    chosen_idx: int,
    max_m: int = MENU_MAX,
) -> Tuple[List[int], int]:
    """Select up to `max_m` representative legal candidates (always including chosen_idx, PASS, top moves & diverse types)."""
    n = len(cands)
    if n <= max_m:
        return list(range(n)), chosen_idx

    order = [int(i) for i in np.argsort(scores)[::-1]]
    keep: List[int] = [chosen_idx]
    keep_set = {chosen_idx}

    for i, c in enumerate(cands):
        if c is None and i not in keep_set:
            keep.append(i)
            keep_set.add(i)
            break

    for idx in order:
        if len(keep) >= min(max_m, 10):
            break
        if idx not in keep_set:
            keep.append(idx)
            keep_set.add(idx)

    seen_types = {"PASS" if cands[i] is None else cands[i].type for i in keep}
    for idx in order:
        if len(keep) >= max_m:
            break
        if idx in keep_set:
            continue
        t = "PASS" if cands[idx] is None else cands[idx].type
        if t not in seen_types:
            keep.append(idx)
            keep_set.add(idx)
            seen_types.add(t)

    for idx in order:
        if len(keep) >= max_m:
            break
        if idx not in keep_set:
            keep.append(idx)
            keep_set.add(idx)

    return keep, keep.index(chosen_idx)


def compute_menu_oracle_values(
    sim: HandSimulator,
    cands: Sequence[Optional[Combo]],
    keep_idxs: Sequence[int],
    oracle_weights: dict,
) -> np.ndarray:
    """
    Fast exact post-action 4-hand Perfect-Information Oracle evaluation across ALL `keep_idxs`.
    Strictly queries from `eval_seat = next_seat` (so `rel_turn == 0` is 100% in-distribution!)
    and applies exact zero-sum team sign flip.
    """
    seat = sim.current_turn
    eval_team = seat % 2
    level = sim.level
    k = len(keep_idxs)
    out_vals = np.zeros(k, dtype=np.float32)

    base_parts: List[Optional[HandPartition]] = [
        partition_hand(sim.hands[s], level) if s != seat else None for s in range(4)
    ]

    oracle_rows: List[np.ndarray] = []
    non_term_slots: List[Tuple[int, float]] = []

    for slot, ci in enumerate(keep_idxs):
        act = cands[ci]
        ns = clone_sim(sim)
        ns.step(act)
        if ns.done:
            _, cls_i = ns.team_outcome(eval_team)
            out_vals[slot] = WIN_FIRST_PAYOFFS[cls_i]
        else:
            next_seat = ns.current_turn
            parts = list(base_parts)
            parts[seat] = partition_hand(ns.hands[seat], level)
            o_feat = extract_oracle_state_features(
                eval_seat=next_seat,
                hands=ns.hands,
                level=level,
                current_turn=next_seat,
                last_combo=ns.last_combo,
                last_combo_seat=ns.last_combo_seat,
                played_cards_len=len(ns.played_cards),
                finish_order=ns.finish_order,
                partitions=parts,  # type: ignore[arg-type]
            )
            sign = 1.0 if (next_seat % 2) == eval_team else -1.0
            oracle_rows.append(o_feat)
            non_term_slots.append((slot, sign))

    if oracle_rows:
        o_mat = np.stack(oracle_rows, axis=0)
        preds = np.clip(numpy_oracle_values(o_mat, oracle_weights), -4.0, 4.0)
        for j, (slot, sign) in enumerate(non_term_slots):
            out_vals[slot] = float(sign * preds[j])

    return out_vals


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
        ps = float(probs.sum())
        if ps > 0.0:
            probs /= ps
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
    oracle_vals: Optional[np.ndarray],
    keep_idxs: List[int],
    rng: random.Random,
    k_max: int = CONTRAST_K,
) -> List[int]:
    n = len(cands)
    if n <= k_max:
        return list(range(n))

    order = [int(i) for i in np.argsort(q_cur)[::-1]]
    chosen: List[int] = [order[0], order[1]]

    if oracle_vals is not None and len(oracle_vals) == len(keep_idxs):
        o_best_local = int(np.argmax(oracle_vals))
        o_best = keep_idxs[o_best_local]
        if o_best not in chosen:
            chosen.append(o_best)

    if len(chosen) < 3:
        t0 = "PASS" if cands[order[0]] is None else cands[order[0]].type
        for idx in order[2:]:
            ti = "PASS" if cands[idx] is None else cands[idx].type
            if ti != t0:
                chosen.append(idx)
                break

    remaining = [i for i in range(n) if i not in chosen]
    while len(chosen) < k_max and remaining:
        if rng.random() < 0.5:
            sub_q = q_cur[remaining]
            shifted = (sub_q - float(sub_q.max())) / 0.5
            probs = np.exp(np.clip(shifted, -15.0, 0.0))
            ps = float(probs.sum())
            if ps > 0.0:
                probs /= ps
                r = rng.random()
                acc = 0.0
                pick = len(remaining) - 1
                for j, p in enumerate(probs):
                    acc += float(p)
                    if r <= acc:
                        pick = j
                        break
                chosen.append(remaining.pop(pick))
                continue
        chosen.append(remaining.pop(rng.randrange(len(remaining))))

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
    _, cls_i = sim.team_outcome(eval_team)
    return WIN_FIRST_PAYOFFS[cls_i], cls_i


def _worker_distill_v5(args):
    """
    Phase 1 worker: plays Frozen DanZero-v5 hands (80% v5-vs-v5, 20% v5-vs-Heuristic)
    collecting full 224D legal-action menus + v5 teacher Q-values + 120D perfect-info oracle states!
    """
    n_hands, v5_weights, seed = args
    rng = random.Random(seed)

    set_X: List[np.ndarray] = []
    set_M: List[np.ndarray] = []
    set_V5Q: List[np.ndarray] = []
    set_CH: List[int] = []
    set_MC: List[float] = []
    set_CLS: List[int] = []

    ora_X: List[np.ndarray] = []
    ora_Y: List[float] = []
    ora_C: List[int] = []

    hands_done = 0

    for h_i in range(n_hands):
        deal_seed = seed * 10000 + h_i
        level = 2 + (deal_seed % 13)
        vs_heur = (h_i % 5 == 4)
        v5_team = h_i % 2
        sim = HandSimulator(level=level, rng=random.Random(deal_seed))
        traj_set = []
        traj_ora = []
        steps = 0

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
            is_v5_turn = (not vs_heur) or (team == v5_team)

            if steps % 2 == 0 or len(hand) <= 10:
                o_f = extract_oracle_state_features(
                    eval_seat=seat,
                    hands=sim.hands,
                    level=sim.level,
                    current_turn=seat,
                    last_combo=sim.last_combo,
                    last_combo_seat=sim.last_combo_seat,
                    played_cards_len=len(sim.played_cards),
                    finish_order=sim.finish_order,
                )
                traj_ora.append((team, o_f))

            if is_v5_turn:
                q_v5 = numpy_batch_q_values(feats, v5_weights)
                chosen, act_mode = sample_exploratory_action(
                    q_v5, cands, len(hand), rng, eps_boltz=0.08, boltz_temp=0.22, eps_rand=0.015
                )
                # Keep 100% of endgame/opening menus and 65% of midgame menus for max diversity within lean RAM
                keep_menu = (len(hand) <= 9) or (steps <= 4) or (rng.random() < 0.65)
                if keep_menu and len(cands) >= 2 and act_mode != "win":
                    keep, ch_local = pack_menu_indices(q_v5, cands, chosen, max_m=MENU_MAX)
                    m_len = len(keep)
                    sx = np.zeros((MENU_MAX, FEATURE_DIM), dtype=np.float16)
                    sm = np.zeros((MENU_MAX,), dtype=np.bool_)
                    sq = np.zeros((MENU_MAX,), dtype=np.float32)
                    sx[:m_len] = feats[keep].astype(np.float16)
                    sm[:m_len] = True
                    sq[:m_len] = np.clip(q_v5[keep], -4.0, 4.0)
                    traj_set.append((team, sx, sm, sq, ch_local))
                sim.step(cands[chosen])
            else:
                sc = heuristic_score_batch(feats)
                sim.step(cands[int(np.argmax(sc))])
            steps += 1

        if not sim.done:
            continue
        hands_done += 1
        _, t0_c = sim.team_outcome(0)
        _, t1_c = sim.team_outcome(1)
        t0_v = WIN_FIRST_PAYOFFS[t0_c]
        t1_v = WIN_FIRST_PAYOFFS[t1_c]

        for tm, of in traj_ora:
            v, c = (t0_v, t0_c) if tm == 0 else (t1_v, t1_c)
            ora_X.append(of)
            ora_Y.append(v)
            ora_C.append(c)

        for tm, sx, sm, sq, ch_l in traj_set:
            v, c = (t0_v, t0_c) if tm == 0 else (t1_v, t1_c)
            set_X.append(sx)
            set_M.append(sm)
            set_V5Q.append(sq)
            set_CH.append(ch_l)
            set_MC.append(v)
            set_CLS.append(c)

    return (
        np.asarray(set_X, dtype=np.float16) if set_X else np.empty((0, MENU_MAX, FEATURE_DIM), dtype=np.float16),
        np.asarray(set_M, dtype=np.bool_) if set_M else np.empty((0, MENU_MAX), dtype=np.bool_),
        np.asarray(set_V5Q, dtype=np.float32) if set_V5Q else np.empty((0, MENU_MAX), dtype=np.float32),
        np.asarray(set_CH, dtype=np.int64),
        np.asarray(set_MC, dtype=np.float32),
        np.asarray(set_CLS, dtype=np.int64),
        np.asarray(ora_X, dtype=np.float32) if ora_X else np.empty((0, ORACLE_DIM), dtype=np.float32),
        np.asarray(ora_Y, dtype=np.float32),
        np.asarray(ora_C, dtype=np.int64),
        hands_done,
    )


def _worker_pfsp_ctde_league(args):
    """
    Phase 2 PFSP + CTDE League Self-Play worker:
      - 35% Pure Self-Play
      - 59% PFSP League Opponents (Frozen DanZero-v5 + historical DanZero-v6 checkpoints, sampled by
            prioritized probability `pfsp_probs` proportional to `(1 - win_rate)^2`, played in duplicate pairs!)
      - 6% Strong Heuristic anti-forgetting anchor (duplicate pairs)
      - Returns transitions + per-opponent `(wins, games)` stats so the main process updates PFSP win-rates live!
    """
    (
        n_hands,
        cur_weights,
        oracle_weights,
        pfsp_pool,      # List[Tuple[str, dict]] -> (opp_name, opp_weights)
        pfsp_probs,     # List[float] summing to 1.0
        eps_boltz,
        boltz_temp,
        eps_rand,
        td_lambda,
        oracle_menu_prob,
        branch_prob,
        seed,
    ) = args
    rng = random.Random(seed)

    ora_X: List[np.ndarray] = []
    ora_Y_td: List[float] = []
    ora_Y_mc: List[float] = []
    ora_C: List[int] = []

    set_X: List[np.ndarray] = []
    set_M: List[np.ndarray] = []
    set_CH: List[int] = []
    set_Y_td: List[float] = []
    set_Y_mc: List[float] = []
    set_C: List[int] = []
    set_SV_ora: List[float] = []
    set_O_menu: List[np.ndarray] = []
    set_has_O: List[bool] = []

    crn_X: List[np.ndarray] = []
    crn_M: List[np.ndarray] = []
    crn_SLOTS: List[np.ndarray] = []
    crn_G: List[np.ndarray] = []
    crn_C: List[np.ndarray] = []
    crn_VALID: List[np.ndarray] = []

    opp_stats: Dict[str, List[int]] = {}
    hands_done = 0

    def sample_pfsp_opp() -> Tuple[str, dict]:
        u = rng.random()
        acc = 0.0
        for (nm, w), p in zip(pfsp_pool, pfsp_probs):
            acc += p
            if u <= acc:
                return nm, w
        return pfsp_pool[-1]

    def run_one_hand(
        deal_seed: int,
        level: int,
        mode: str,
        cur_team: int,
        opp_weights: Optional[dict],
        opp_name: str,
        do_branch: bool,
    ) -> None:
        nonlocal hands_done
        sim = HandSimulator(level=level, rng=random.Random(deal_seed))
        team_set_traj: List[List[dict]] = [[], []]
        team_ora_traj: List[List[Tuple[np.ndarray, float, float]]] = [[], []]
        steps = 0
        b_early = False
        b_mid = False
        b_late = False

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
            is_cur = (mode == "selfplay") or (team == cur_team)

            if is_cur:
                q_cur = numpy_batch_q_values(feats, cur_weights)
                chosen, act_mode = sample_exploratory_action(
                    q_cur, cands, len(hand), rng, eps_boltz, boltz_temp, eps_rand
                )

                o_now = extract_oracle_state_features(
                    eval_seat=seat,
                    hands=sim.hands,
                    level=sim.level,
                    current_turn=seat,
                    last_combo=sim.last_combo,
                    last_combo_seat=sim.last_combo_seat,
                    played_cards_len=len(sim.played_cards),
                    finish_order=sim.finish_order,
                )
                v_ora_now = float(np.clip(numpy_oracle_values(o_now[None, :], oracle_weights)[0], -4.0, 4.0))

                greedy_idx = int(np.argmax(q_cur))
                if act_mode in ("win", "greedy"):
                    eff_lam = td_lambda
                elif act_mode == "rand":
                    eff_lam = 0.0
                else:
                    q_gap = max(0.0, float(q_cur[greedy_idx] - q_cur[chosen]))
                    eff_lam = td_lambda * math.exp(-q_gap / 0.35)

                team_ora_traj[team].append((o_now, v_ora_now, eff_lam))

                keep, ch_local = pack_menu_indices(q_cur, cands, chosen, max_m=MENU_MAX)
                m_len = len(keep)
                sx = np.zeros((MENU_MAX, FEATURE_DIM), dtype=np.float16)
                sm = np.zeros((MENU_MAX,), dtype=np.bool_)
                sx[:m_len] = feats[keep].astype(np.float16)
                sm[:m_len] = True

                o_menu = np.zeros((MENU_MAX,), dtype=np.float32)
                has_o = False
                o_vals_local: Optional[np.ndarray] = None
                if len(cands) >= 2 and act_mode != "win" and (rng.random() < oracle_menu_prob or len(hand) <= 6):
                    o_vals_local = compute_menu_oracle_values(sim, cands, keep, oracle_weights)
                    o_menu[:m_len] = o_vals_local
                    has_o = True

                if do_branch and act_mode != "win" and len(cands) >= 2:
                    hlen = len(hand)
                    trigger = False
                    if (not b_early) and (16 <= hlen <= 26) and rng.random() < 0.25:
                        b_early = True
                        trigger = True
                    elif (not b_mid) and (8 <= hlen <= 15) and rng.random() < 0.32:
                        b_mid = True
                        trigger = True
                    elif (not b_late) and (2 <= hlen <= 7) and rng.random() < 0.42:
                        b_late = True
                        trigger = True

                    if trigger:
                        k_global = select_contrast_indices(q_cur, cands, o_vals_local, keep, rng, k_max=CONTRAST_K)
                        crn_keep = list(keep)
                        k_global_set = set(k_global)
                        replace_pos = MENU_MAX - 1
                        for g_idx in k_global:
                            if g_idx not in crn_keep:
                                if len(crn_keep) < MENU_MAX:
                                    crn_keep.append(g_idx)
                                else:
                                    while replace_pos >= 0 and crn_keep[replace_pos] in k_global_set:
                                        replace_pos -= 1
                                    crn_keep[replace_pos] = g_idx
                                    replace_pos -= 1
                        c_sx = np.zeros((MENU_MAX, FEATURE_DIM), dtype=np.float16)
                        c_sm = np.zeros((MENU_MAX,), dtype=np.bool_)
                        c_sx[: len(crn_keep)] = feats[crn_keep].astype(np.float16)
                        c_sm[: len(crn_keep)] = True

                        slots = np.zeros((CONTRAST_K,), dtype=np.int64)
                        gg = np.zeros((CONTRAST_K,), dtype=np.float32)
                        gc = np.zeros((CONTRAST_K,), dtype=np.int64)
                        gv = np.zeros((CONTRAST_K,), dtype=np.bool_)
                        valid_cnt = 0
                        for slot_i, g_idx in enumerate(k_global):
                            res = rollout_from_action(
                                sim, cands[g_idx], team, mode, cur_team, cur_weights, opp_weights
                            )
                            if res is not None:
                                slots[slot_i] = crn_keep.index(g_idx)
                                gg[slot_i] = res[0]
                                gc[slot_i] = res[1]
                                gv[slot_i] = True
                                valid_cnt += 1
                        if valid_cnt >= 2:
                            crn_X.append(c_sx)
                            crn_M.append(c_sm)
                            crn_SLOTS.append(slots)
                            crn_G.append(gg)
                            crn_C.append(gc)
                            crn_VALID.append(gv)

                team_set_traj[team].append(
                    {
                        "sx": sx,
                        "sm": sm,
                        "ch": ch_local,
                        "v_ora": v_ora_now,
                        "eff_lam": eff_lam,
                        "o_menu": o_menu,
                        "has_o": has_o,
                    }
                )
                sim.step(cands[chosen])
            else:
                if mode == "heuristic":
                    sc = heuristic_score_batch(feats)
                    chosen = int(np.argmax(sc))
                else:
                    assert opp_weights is not None
                    sc = numpy_batch_q_values(feats, opp_weights)
                    chosen, _ = sample_exploratory_action(
                        sc, cands, len(hand), rng, eps_boltz=0.015, boltz_temp=0.14, eps_rand=0.0
                    )
                sim.step(cands[chosen])
            steps += 1

        if not sim.done:
            return
        hands_done += 1

        if mode == "pfsp":
            val_cur, _ = sim.team_outcome(cur_team)
            st = opp_stats.setdefault(opp_name, [0, 0])
            if val_cur > 0:
                st[0] += 1
            st[1] += 1

        teams_to_rec = (0, 1) if mode == "selfplay" else (cur_team,)
        for tm in teams_to_rec:
            _, mc_cls = sim.team_outcome(tm)
            mc_val = WIN_FIRST_PAYOFFS[mc_cls]
            o_traj = team_ora_traj[tm]
            s_traj = team_set_traj[tm]
            n_t = len(s_traj)
            if n_t == 0:
                continue

            td_targets = [0.0] * n_t
            g_lam = mc_val
            for idx in range(n_t - 1, -1, -1):
                td_targets[idx] = g_lam
                if idx > 0:
                    v_next_ora = s_traj[idx]["v_ora"]
                    lam_i = s_traj[idx]["eff_lam"]
                    g_lam = (1.0 - lam_i) * v_next_ora + lam_i * g_lam

            for idx in range(n_t):
                ora_X.append(o_traj[idx][0])
                ora_Y_td.append(td_targets[idx])
                ora_Y_mc.append(mc_val)
                ora_C.append(mc_cls)

                st_d = s_traj[idx]
                set_X.append(st_d["sx"])
                set_M.append(st_d["sm"])
                set_CH.append(st_d["ch"])
                set_Y_td.append(td_targets[idx])
                set_Y_mc.append(mc_val)
                set_C.append(mc_cls)
                set_SV_ora.append(st_d["v_ora"])
                set_O_menu.append(st_d["o_menu"])
                set_has_O.append(st_d["has_o"])

    h_idx = 0
    while h_idx < n_hands:
        r = rng.random()
        deal_seed = seed * 100000 + h_idx
        level = 2 + (deal_seed % 13)
        do_b = rng.random() < branch_prob

        if r < 0.35:
            run_one_hand(deal_seed, level, "selfplay", 0, None, "selfplay", do_b)
            h_idx += 1
        elif r < 0.94 and pfsp_pool:
            opp_name, opp_w = sample_pfsp_opp()
            run_one_hand(deal_seed, level, "pfsp", 0, opp_w, opp_name, do_b)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "pfsp", 1, opp_w, opp_name, do_b)
                h_idx += 1
        else:
            run_one_hand(deal_seed, level, "heuristic", 0, None, "heuristic", do_b)
            h_idx += 1
            if h_idx < n_hands:
                run_one_hand(deal_seed, level, "heuristic", 1, None, "heuristic", do_b)
                h_idx += 1

    return (
        np.asarray(ora_X, dtype=np.float32) if ora_X else np.empty((0, ORACLE_DIM), dtype=np.float32),
        np.asarray(ora_Y_td, dtype=np.float32),
        np.asarray(ora_Y_mc, dtype=np.float32),
        np.asarray(ora_C, dtype=np.int64),
        np.asarray(set_X, dtype=np.float16) if set_X else np.empty((0, MENU_MAX, FEATURE_DIM), dtype=np.float16),
        np.asarray(set_M, dtype=np.bool_) if set_M else np.empty((0, MENU_MAX), dtype=np.bool_),
        np.asarray(set_CH, dtype=np.int64),
        np.asarray(set_Y_td, dtype=np.float32),
        np.asarray(set_Y_mc, dtype=np.float32),
        np.asarray(set_C, dtype=np.int64),
        np.asarray(set_SV_ora, dtype=np.float32),
        np.asarray(set_O_menu, dtype=np.float32) if set_O_menu else np.empty((0, MENU_MAX), dtype=np.float32),
        np.asarray(set_has_O, dtype=np.bool_),
        np.asarray(crn_X, dtype=np.float16) if crn_X else np.empty((0, MENU_MAX, FEATURE_DIM), dtype=np.float16),
        np.asarray(crn_M, dtype=np.bool_) if crn_M else np.empty((0, MENU_MAX), dtype=np.bool_),
        np.asarray(crn_SLOTS, dtype=np.int64) if crn_SLOTS else np.empty((0, CONTRAST_K), dtype=np.int64),
        np.asarray(crn_G, dtype=np.float32) if crn_G else np.empty((0, CONTRAST_K), dtype=np.float32),
        np.asarray(crn_C, dtype=np.int64) if crn_C else np.empty((0, CONTRAST_K), dtype=np.int64),
        np.asarray(crn_VALID, dtype=np.bool_) if crn_VALID else np.empty((0, CONTRAST_K), dtype=np.bool_),
        opp_stats,
        hands_done,
    )


def _worker_eval_pair(args):
    n_pairs, opp_policy, weights, opp_weights, seed_start = args
    wins = 0
    total_gain = 0.0
    double_wins = 0
    total_games = 0
    lv_wins = [0] * 13
    lv_games = [0] * 13

    for i in range(n_pairs):
        deal_seed = seed_start + i
        lv_idx = deal_seed % 13
        level = 2 + lv_idx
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
                lv_games[lv_idx] += 1
                if val > 0:
                    wins += 1
                    lv_wins[lv_idx] += 1
                if cls == 0:
                    double_wins += 1
    return wins, total_gain, double_wins, total_games, lv_wins, lv_games


def evaluate_model(
    executor: ProcessPoolExecutor,
    n_workers: int,
    weights: dict,
    opp_policy: str,
    total_pairs: int = 200,
    seed_base: int = 900000,
    opp_weights: Optional[dict] = None,
    return_per_level: bool = False,
):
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
    lv_w = [0] * 13
    lv_g = [0] * 13
    for w, g, d, n, lw, lg in executor.map(_worker_eval_pair, tasks):
        wins += w
        gain += g
        dwins += d
        games += n
        for k in range(13):
            lv_w[k] += lw[k]
            lv_g[k] += lg[k]

    wr = wins / max(1, games)
    avg_g = gain / max(1, games)
    dw = dwins / max(1, games)
    if return_per_level:
        per_lv = [lv_w[k] / max(1, lv_g[k]) for k in range(13)]
        return wr, avg_g, dw, games, per_lv
    return wr, avg_g, dw, games


class OracleReplayBuffer:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self.X = np.empty((max_size, ORACLE_DIM), dtype=np.float32)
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


class SetReplayBuffer:
    """Compact FIFO circular buffer storing full 224D legal-action menus in float16."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.X = np.empty((max_size, MENU_MAX, FEATURE_DIM), dtype=np.float16)
        self.M = np.empty((max_size, MENU_MAX), dtype=np.bool_)
        self.CH = np.empty(max_size, dtype=np.int64)
        self.Y_td = np.empty(max_size, dtype=np.float32)
        self.Y_mc = np.empty(max_size, dtype=np.float32)
        self.C = np.empty(max_size, dtype=np.int64)
        self.SV_ora = np.empty(max_size, dtype=np.float32)
        self.O_menu = np.empty((max_size, MENU_MAX), dtype=np.float32)
        self.has_O = np.empty(max_size, dtype=np.bool_)
        self.size = 0
        self.ptr = 0

    def add(self, X, M, CH, Y_td, Y_mc, C, SV_ora, O_menu, has_O) -> None:
        n = len(X)
        if n == 0:
            return
        X16 = X.astype(np.float16, copy=False)
        if n >= self.max_size:
            self.X[:] = X16[-self.max_size :]
            self.M[:] = M[-self.max_size :]
            self.CH[:] = CH[-self.max_size :]
            self.Y_td[:] = Y_td[-self.max_size :]
            self.Y_mc[:] = Y_mc[-self.max_size :]
            self.C[:] = C[-self.max_size :]
            self.SV_ora[:] = SV_ora[-self.max_size :]
            self.O_menu[:] = O_menu[-self.max_size :]
            self.has_O[:] = has_O[-self.max_size :]
            self.size = self.max_size
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.X[self.ptr : end] = X16
            self.M[self.ptr : end] = M
            self.CH[self.ptr : end] = CH
            self.Y_td[self.ptr : end] = Y_td
            self.Y_mc[self.ptr : end] = Y_mc
            self.C[self.ptr : end] = C
            self.SV_ora[self.ptr : end] = SV_ora
            self.O_menu[self.ptr : end] = O_menu
            self.has_O[self.ptr : end] = has_O
        else:
            first = self.max_size - self.ptr
            self.X[self.ptr :] = X16[:first]
            self.M[self.ptr :] = M[:first]
            self.CH[self.ptr :] = CH[:first]
            self.Y_td[self.ptr :] = Y_td[:first]
            self.Y_mc[self.ptr :] = Y_mc[:first]
            self.C[self.ptr :] = C[:first]
            self.SV_ora[self.ptr :] = SV_ora[:first]
            self.O_menu[self.ptr :] = O_menu[:first]
            self.has_O[self.ptr :] = has_O[:first]
            rest = n - first
            self.X[:rest] = X16[first:]
            self.M[:rest] = M[first:]
            self.CH[:rest] = CH[first:]
            self.Y_td[:rest] = Y_td[first:]
            self.Y_mc[:rest] = Y_mc[first:]
            self.C[:rest] = C[first:]
            self.SV_ora[:rest] = SV_ora[first:]
            self.O_menu[:rest] = O_menu[first:]
            self.has_O[:rest] = has_O[first:]
        self.ptr = end % self.max_size
        self.size = min(self.max_size, self.size + n)


class MenuCRNBuffer:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self.X = np.empty((max_size, MENU_MAX, FEATURE_DIM), dtype=np.float16)
        self.M = np.empty((max_size, MENU_MAX), dtype=np.bool_)
        self.SLOTS = np.empty((max_size, CONTRAST_K), dtype=np.int64)
        self.G = np.empty((max_size, CONTRAST_K), dtype=np.float32)
        self.C = np.empty((max_size, CONTRAST_K), dtype=np.int64)
        self.VALID = np.empty((max_size, CONTRAST_K), dtype=np.bool_)
        self.size = 0
        self.ptr = 0

    def add(self, X, M, SLOTS, G, C, VALID) -> None:
        n = len(X)
        if n == 0:
            return
        X16 = X.astype(np.float16, copy=False)
        if n >= self.max_size:
            self.X[:] = X16[-self.max_size :]
            self.M[:] = M[-self.max_size :]
            self.SLOTS[:] = SLOTS[-self.max_size :]
            self.G[:] = G[-self.max_size :]
            self.C[:] = C[-self.max_size :]
            self.VALID[:] = VALID[-self.max_size :]
            self.size = self.max_size
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.X[self.ptr : end] = X16
            self.M[self.ptr : end] = M
            self.SLOTS[self.ptr : end] = SLOTS
            self.G[self.ptr : end] = G
            self.C[self.ptr : end] = C
            self.VALID[self.ptr : end] = VALID
        else:
            first = self.max_size - self.ptr
            self.X[self.ptr :] = X16[:first]
            self.M[self.ptr :] = M[:first]
            self.SLOTS[self.ptr :] = SLOTS[:first]
            self.G[self.ptr :] = G[:first]
            self.C[self.ptr :] = C[:first]
            self.VALID[self.ptr :] = VALID[:first]
            rest = n - first
            self.X[:rest] = X16[first:]
            self.M[:rest] = M[first:]
            self.SLOTS[:rest] = SLOTS[first:]
            self.G[:rest] = G[first:]
            self.C[:rest] = C[first:]
            self.VALID[:rest] = VALID[first:]
        self.ptr = end % self.max_size
        self.size = min(self.max_size, self.size + n)


class PFSPLeague:
    """
    AlphaStar-style Prioritized Fictitious Self-Play opponent league.
    Always keeps Frozen DanZero-v5 anchored (with >= 20% PFSP floor) alongside
    the strongest diverse DanZero-v6 checkpoints, weighting harder opponents by (1 - wr)^2.
    """

    def __init__(self, frozen_v5_weights: dict, max_v6_opponents: int = 12):
        self.max_v6_opponents = max_v6_opponents
        self.opponents: List[Tuple[str, dict]] = [("frozen_v5", frozen_v5_weights)]
        self.win_rates: Dict[str, float] = {"frozen_v5": 0.50}

    def add_v6_checkpoint(self, name: str, weights: dict, init_wr: float = 0.50) -> None:
        self.opponents.append((name, weights))
        self.win_rates[name] = init_wr
        # Keep frozen_v5 at index 0; if pool exceeds cap, drop easiest historical v6 checkpoint
        while len(self.opponents) > 1 + self.max_v6_opponents:
            easiest_idx = max(
                range(1, len(self.opponents) - 2),
                key=lambda idx: self.win_rates.get(self.opponents[idx][0], 0.5),
            )
            rm_name, _ = self.opponents.pop(easiest_idx)
            self.win_rates.pop(rm_name, None)

    def update_stats(self, stats: Dict[str, List[int]], alpha: float = 0.25) -> None:
        for name, (w, g) in stats.items():
            if g <= 0 or name not in self.win_rates:
                continue
            obs = w / float(g)
            self.win_rates[name] = (1.0 - alpha) * self.win_rates[name] + alpha * obs

    def get_pool_and_probs(self) -> Tuple[List[Tuple[str, dict]], List[float]]:
        if len(self.opponents) == 1:
            return list(self.opponents), [1.0]
        raw = []
        for nm, _ in self.opponents:
            wr = min(0.85, max(0.15, self.win_rates.get(nm, 0.50)))
            raw.append((1.0 - wr) ** 2)
        tot = sum(raw)
        probs = [x / tot for x in raw]
        # Guarantee Frozen DanZero-v5 keeps >= 22% PFSP floor so v6 stays razor-sharp against v5
        if probs[0] < 0.22:
            rest_sum = sum(probs[1:])
            scale = (1.0 - 0.22) / max(1e-9, rest_sum)
            probs = [0.22] + [p * scale for p in probs[1:]]
        return list(self.opponents), probs

    def summary_str(self) -> str:
        _, probs = self.get_pool_and_probs()
        v5_wr = self.win_rates.get("frozen_v5", 0.5) * 100.0
        v5_p = probs[0] * 100.0
        return f"pool={len(self.opponents)} v5_emaWR={v5_wr:.1f}%(p={v5_p:.0f}%)"


def train_world_value_net(
    ema_oracle: PerfectOracleCritic,
    oracle_buf: OracleReplayBuffer,
    oracle_mean: np.ndarray,
    oracle_std: np.ndarray,
    device: torch.device,
    hidden_dim: int = 192,
    steps: int = 600,
    batch_size: int = 2048,
) -> Tuple[WorldValueNet, float, float]:
    """
    Distill compact 120 -> 192 -> 192 -> 1 WorldValueNet from 512D ema_oracle + true outcomes in oracle_buf,
    with 3x weighting on endgame states (active cards <= 28) so PIMC alpha-beta leaf evaluation is ultra-accurate!
    """
    world_net = WorldValueNet(input_dim=ORACLE_DIM, hidden_dim=hidden_dim, dropout=0.04).to(device)
    opt = torch.optim.AdamW(world_net.parameters(), lr=1.5e-3, weight_decay=2.0e-4)
    n = oracle_buf.size
    if n < 64:
        world_net.eval()
        return world_net, 0.0, 0.0

    # Recover playedCards/108 (index 116) to identify endgame states for focused leaf-eval accuracy!
    played_frac = oracle_buf.X[:n, 116] * oracle_std[116] + oracle_mean[116]
    # activeCards = 108 * (1 - played_frac). Endgame <= 28 cards -> played_frac >= 0.74
    weights_np = np.where(played_frac >= 0.74, 3.0, np.where(played_frac >= 0.60, 1.8, 1.0)).astype(np.float32)

    ema_oracle.eval()
    world_net.train()
    bs = min(batch_size, n)

    for s_i in range(steps):
        prog = s_i / max(1.0, float(steps - 1))
        lr = 1.5e-4 + 0.5 * (1.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = np.random.randint(0, n, size=bs)
        bx = torch.from_numpy(oracle_buf.X[idx]).to(device)
        by_mc = torch.from_numpy(oracle_buf.Y_mc[idx]).to(device)
        bw = torch.from_numpy(weights_np[idx]).to(device)

        with torch.no_grad():
            ora_v, _ = ema_oracle(bx)
            ora_v = ora_v.clamp(-4.0, 4.0)
        tgt = 0.75 * ora_v + 0.25 * by_mc
        pred = world_net(bx)
        loss = (F.mse_loss(pred, tgt, reduction="none") * bw).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(world_net.parameters(), 2.0)
        opt.step()

    # Evaluate final distillation MSE (all states & endgame <= 28 active cards)
    world_net.eval()
    eval_n = min(16384, n)
    eval_idx = np.random.choice(n, size=eval_n, replace=False)
    with torch.no_grad():
        ex = torch.from_numpy(oracle_buf.X[eval_idx]).to(device)
        ev_ora, _ = ema_oracle(ex)
        ev_ora = ev_ora.clamp(-4.0, 4.0)
        ev_w = world_net(ex)
        all_mse = float(F.mse_loss(ev_w, ev_ora).item())
        eg_mask = torch.from_numpy(played_frac[eval_idx] >= 0.74).to(device)
        eg_mse = float(F.mse_loss(ev_w[eg_mask], ev_ora[eg_mask]).item()) if eg_mask.any() else all_mse

    return world_net, all_mse, eg_mse


def round_nested(arr: np.ndarray, decimals: int = 4):
    return np.round(arr.astype(np.float64), decimals).tolist()


def average_state_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    avg: Dict[str, torch.Tensor] = {}
    inv_k = 1.0 / float(len(dicts))
    for k in dicts[0]:
        acc = dicts[0][k].float().clone()
        for d in dicts[1:]:
            acc.add_(d[k].float())
        avg[k] = (acc * inv_k).to(dicts[0][k].dtype)
    return avg


def build_v6_export_payload(
    final_w: dict,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    total_episodes: int,
    total_samples: int,
    hidden_dim: int,
    attn_dim: int,
    attn_heads: int,
    history: List[dict],
    n_h: int,
    wr_g: float,
    wr_h: float,
    gain_h: float,
    dw_h: float,
    wr_v5: float,
    gain_v5: float,
) -> dict:
    def pack_l(layer: dict) -> dict:
        return {
            "weight": round_nested(layer["weight"], 4),
            "bias": round_nested(layer["bias"], 4),
        }

    layers = {
        "fc1": pack_l(final_w["fc1"]),
        "fc2": pack_l(final_w["fc2"]),
        "attnNorm": pack_l(final_w["attn_norm"]),
        "attnQ": pack_l(final_w["attn_q"]),
        "attnK": pack_l(final_w["attn_k"]),
        "attnV": pack_l(final_w["attn_v"]),
        "attnOut": pack_l(final_w["attn_out"]),
        "ctxProj": pack_l(final_w["ctx_proj"]),
        "fc3": pack_l(final_w["fc3"]),
        "valueHead": pack_l(final_w["value_head"]),
        "outcomeHead": pack_l(final_w["outcome_head"]),
        "stateFc": pack_l(final_w["state_fc"]),
        "stateHead": pack_l(final_w["state_head"]),
    }

    payload: dict = {
        "version": "6.0.0",
        "architecture": (
            f"DanZero-v6 Multi-Head Cross-Action Attention ResNet "
            f"({FEATURE_DIM} -> {hidden_dim}x2 -> [MHA {attn_heads}x{attn_dim // attn_heads}] -> [CtxPool] -> {hidden_dim} -> Q+6Cls+V)"
        ),
        "inputDim": FEATURE_DIM,
        "hiddenDim": hidden_dim,
        "attnDim": attn_dim,
        "attnHeads": attn_heads,
        "trainedEpisodes": int(total_episodes),
        "trainingSamples": int(total_samples),
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "gamesPlayed": int(n_h),
            "winRateVsGreedy": round(wr_g, 4),
            "winRateVsHeuristic": round(wr_h, 4),
            "avgLevelGainVsHeuristic": round(gain_h, 4),
            "doubleWinRateVsHeuristic": round(dw_h, 4),
            "winRateVsV5": round(wr_v5, 4),
            "avgLevelGainVsV5": round(gain_v5, 4),
        },
        "trainingHistory": history,
        "featureMean": round_nested(feature_mean, 4),
        "featureStd": round_nested(feature_std, 4),
        "layers": layers,
    }

    if "world" in final_w and final_w["world"] is not None:
        ww = final_w["world"]
        payload["worldInputDim"] = ORACLE_DIM
        payload["worldFeatureMean"] = round_nested(ww["mean"], 4)
        payload["worldFeatureStd"] = round_nested(ww["std"], 4)
        layers["worldFc1"] = pack_l(ww["fc1"])
        layers["worldFc2"] = pack_l(ww["fc2"])
        layers["worldHead"] = pack_l(ww["value_head"])

    return payload


def parse_args() -> argparse.Namespace:
    ml_dir = Path(__file__).resolve().parent
    default_v5 = ml_dir / "checkpoints" / "weights_v5_frozen.json"
    default_export = ml_dir / "checkpoints" / "weights_v6_best.json"

    p = argparse.ArgumentParser(description="DanZero-v6 PFSP + CTDE Multi-Head Cross-Action Attention Trainer")
    p.add_argument("--frozen-v5", type=str, default=str(default_v5))
    p.add_argument("--hidden-dim", type=int, default=384)
    p.add_argument("--attn-dim", type=int, default=192)
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--world-hidden", type=int, default=192)
    p.add_argument("--distill-hands", type=int, default=12000)
    p.add_argument("--distill-epochs", type=int, default=12)
    p.add_argument("--rounds", type=int, default=90)
    p.add_argument("--hands-per-round", type=int, default=3200)
    p.add_argument("--oracle-menu-prob", type=float, default=0.50)
    p.add_argument("--branch-prob", type=float, default=0.45)
    p.add_argument("--set-buffer-size", type=int, default=220_000)
    p.add_argument("--oracle-buffer-size", type=int, default=800_000)
    p.add_argument("--crn-buffer-size", type=int, default=36_000)
    p.add_argument("--lr-max", type=float, default=2.0e-4)
    p.add_argument("--lr-min", type=float, default=2.5e-5)
    p.add_argument("--eps-start", type=float, default=0.08)
    p.add_argument("--eps-end", type=float, default=0.025)
    p.add_argument("--ema-tau", type=float, default=0.005)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--steps-per-round", type=int, default=200)
    p.add_argument("--oracle-steps-per-round", type=int, default=60)
    p.add_argument("--val-every", type=int, default=3)
    p.add_argument("--deep-val-every", type=int, default=6)
    p.add_argument("--val-pairs-v5", type=int, default=500)
    p.add_argument("--deep-val-pairs-v5", type=int, default=1000)
    p.add_argument("--val-pairs-heur", type=int, default=200)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=6001)
    p.add_argument("--resume-ckpt", type=str, default="", help="Resume Phase 2 from saved phase1_v6.pt or latest_v6.pt")
    p.add_argument("--reset-round", action="store_true", help="When resuming, start cosine schedule fresh from round 0 for extra rounds")
    p.add_argument("--export-path", type=str, default=str(default_export))
    p.add_argument("--pilot", action="store_true", help="Fast end-to-end smoke test")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.pilot:
        args.distill_hands = 120
        args.distill_epochs = 2
        args.rounds = 2
        args.hands_per_round = 120
        args.set_buffer_size = 10_000
        args.oracle_buffer_size = 20_000
        args.crn_buffer_size = 2_000
        args.steps_per_round = 20
        args.oracle_steps_per_round = 10
        args.val_every = 1
        args.deep_val_every = 2
        args.val_pairs_v5 = 20
        args.deep_val_pairs_v5 = 30
        args.val_pairs_heur = 20
        args.workers = 4

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    n_workers = args.workers if args.workers > 0 else min(12, max(4, (os.cpu_count() or 8) - 2))
    hidden_dim = args.hidden_dim
    attn_dim = args.attn_dim
    attn_heads = args.attn_heads

    ml_dir = Path(__file__).resolve().parent
    ckpt_dir = ml_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_path = Path(args.export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)

    frozen_v5_path = Path(args.frozen_v5)
    if not frozen_v5_path.exists():
        raise FileNotFoundError(f"Frozen DanZero-v5 weights not found at {frozen_v5_path}")
    frozen_v5_weights = json_to_numpy_weights(frozen_v5_path)

    model = DanZeroV6Net(
        input_dim=FEATURE_DIM,
        hidden_dim=hidden_dim,
        attn_dim=attn_dim,
        attn_heads=attn_heads,
        state_hidden=128,
        dropout=0.05,
        attn_dropout=0.05,
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    oracle = PerfectOracleCritic(input_dim=ORACLE_DIM, hidden_dim=512, dropout=0.15).to(device)
    ema_oracle = copy.deepcopy(oracle).to(device)
    ema_oracle.eval()

    payoffs_t = torch.tensor(WIN_FIRST_PAYOFFS, dtype=torch.float32, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[DanZero-v6 PFSP+CTDE] {FEATURE_DIM}D MHA({attn_heads}x{attn_dim // attn_heads}={attn_dim}) ResNet "
        f"(H={hidden_dim}, {n_params:,} params) + 512D Oracle + {args.world_hidden}D WorldValue | "
        f"workers={n_workers} | device={device} | distill={args.distill_hands}h | "
        f"rounds={args.rounds}x{args.hands_per_round}h (target={args.distill_hands + args.rounds * args.hands_per_round:,}h)",
        flush=True,
    )

    oracle_buf = OracleReplayBuffer(max_size=args.oracle_buffer_size)
    set_buf: Optional[SetReplayBuffer] = None
    crn_buf: Optional[MenuCRNBuffer] = None

    total_episodes = 0
    total_samples = 0
    history: List[dict] = []

    def rss_gb() -> float:
        # macOS ru_maxrss is in bytes
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # =========================================================================
        # PHASE 1: Frozen DanZero-v5 Distillation + Perfect-Info Oracle Warmstart
        # (or seamless resume from phase1_v6.pt / latest_v6.pt / best_v6.pt)
        # =========================================================================
        start_round = 0
        seed_set_tuple = None
        resume_ckpt_path = Path(args.resume_ckpt) if args.resume_ckpt else None
        if resume_ckpt_path is not None and resume_ckpt_path.exists():
            ck = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"])
            ema_model.load_state_dict(ck.get("ema_state_dict", ck["state_dict"]))
            oracle.load_state_dict(ck["oracle_state_dict"])
            ema_oracle.load_state_dict(ck.get("ema_oracle_state_dict", ck["oracle_state_dict"]))
            feature_mean = np.asarray(ck["feature_mean"], dtype=np.float32)
            feature_std = np.asarray(ck["feature_std"], dtype=np.float32)
            inv_std = (1.0 / np.where(feature_std > 1e-6, feature_std, 1.0)).astype(np.float32)
            oracle_mean = np.asarray(ck["oracle_mean"], dtype=np.float32)
            oracle_std = np.asarray(ck["oracle_std"], dtype=np.float32)
            oracle_inv_std = (1.0 / np.where(oracle_std > 1e-6, oracle_std, 1.0)).astype(np.float32)
            total_episodes = int(ck.get("episode", 0))
            total_samples = int(ck.get("samples", 0))
            start_round = 0 if args.reset_round else int(ck.get("next_round", 0))
            history = list(ck.get("history", []))
            val_wr_v5 = float(ck.get("val_wr_v5", 0.5))
            val_gain_v5 = float(ck.get("val_gain_v5", 0.0))
            val_wr_h = float(ck.get("val_wr_h", 0.72))
            val_gain_h = float(ck.get("val_gain_h", 1.4))
            ema_model.eval()
            ema_oracle.eval()
            init_w = ema_model.export_numpy_weights(feature_mean, feature_std)
            print(
                f"[Resumed {resume_ckpt_path.name}] ep={total_episodes:,} start_round={start_round}/{args.rounds} | "
                f"vsV5={val_wr_v5*100:.2f}%({val_gain_v5:+.3f}) | vsHeur={val_wr_h*100:.2f}%({val_gain_h:+.3f})",
                flush=True,
            )
        else:
            p1_t0 = time.time()
            per_w = args.distill_hands // n_workers
            rem_w = args.distill_hands % n_workers
            d_tasks = [
                (per_w + (1 if w < rem_w else 0), frozen_v5_weights, 610000 + w)
                for w in range(n_workers)
            ]

            d_sx, d_sm, d_sq, d_ch, d_mc, d_cls = [], [], [], [], [], []
            d_ox, d_oy, d_oc = [], [], []
            f_sum = np.zeros(FEATURE_DIM, dtype=np.float64)
            f_sq = np.zeros(FEATURE_DIM, dtype=np.float64)
            f_cnt = 0
            for sx, sm, sq, ch, mc, cls, ox, oy, oc, h_cnt in executor.map(_worker_distill_v5, d_tasks):
                if len(sx) > 0:
                    # Streaming float64 mean/std accumulation without creating huge SX[SM] copy!
                    vf = sx[sm].astype(np.float64)
                    f_sum += vf.sum(axis=0)
                    f_sq += (vf * vf).sum(axis=0)
                    f_cnt += len(vf)
                    del vf
                    d_sx.append(sx); d_sm.append(sm); d_sq.append(sq)
                    d_ch.append(ch); d_mc.append(mc); d_cls.append(cls)
                if len(ox) > 0:
                    d_ox.append(ox); d_oy.append(oy); d_oc.append(oc)
                total_episodes += h_cnt

            feature_mean = (f_sum / max(1, f_cnt)).astype(np.float32)
            f_var = np.maximum(0.0, (f_sq / max(1, f_cnt)) - feature_mean.astype(np.float64) ** 2)
            feature_std = np.maximum(np.sqrt(f_var), 0.20).astype(np.float32)
            inv_std = (1.0 / feature_std).astype(np.float32)

            OX = np.concatenate(d_ox, axis=0)
            OY = np.concatenate(d_oy, axis=0)
            OC = np.concatenate(d_oc, axis=0)
            del d_ox, d_oy, d_oc

            oracle_mean = OX.mean(axis=0).astype(np.float32)
            oracle_std = np.maximum(OX.std(axis=0), 0.20).astype(np.float32)
            oracle_inv_std = (1.0 / oracle_std).astype(np.float32)

            OX_norm = (OX - oracle_mean) * oracle_inv_std
            oracle_buf.add(OX_norm, OY, OY, OC)

            # 1A. Warmstart 512D PerfectOracleCritic on all v5 4-hand states
            ora_opt_ws = torch.optim.AdamW(oracle.parameters(), lr=1.2e-3, weight_decay=1.5e-3)
            t_ox = torch.from_numpy(OX_norm).to(device)
            t_oy = torch.from_numpy(OY).to(device)
            t_oc = torch.from_numpy(OC).to(device)
            oracle.train()
            ora_bs = 2048
            ora_last_v = 0.0
            for _ep in range(7 if not args.pilot else 2):
                perm = torch.randperm(len(t_ox), device=device)
                vsum, nb = 0.0, 0
                for st in range(0, len(t_ox), ora_bs):
                    idx = perm[st : st + ora_bs]
                    pv, pl = oracle(t_ox[idx])
                    lv = F.mse_loss(pv, t_oy[idx])
                    lc = F.cross_entropy(pl, t_oc[idx], label_smoothing=0.01)
                    loss = lv + 0.45 * lc
                    ora_opt_ws.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(oracle.parameters(), 2.0)
                    ora_opt_ws.step()
                    vsum += float(lv.item())
                    nb += 1
                ora_last_v = vsum / max(1, nb)
            ema_oracle.load_state_dict(oracle.state_dict())
            ema_oracle.eval()
            del t_ox, t_oy, t_oc, OX, OY, OC, OX_norm

            # 1B. Memory-lean in-place normalization & concatenation into single float16 array!
            n_ws = sum(len(a) for a in d_sx)
            total_samples += n_ws
            SX_norm = np.empty((n_ws, MENU_MAX, FEATURE_DIM), dtype=np.float16)
            SM = np.empty((n_ws, MENU_MAX), dtype=np.bool_)
            SQ = np.empty((n_ws, MENU_MAX), dtype=np.float32)
            SCH = np.empty((n_ws,), dtype=np.int64)
            SMC = np.empty((n_ws,), dtype=np.float32)
            SCLS = np.empty((n_ws,), dtype=np.int64)
            pos = 0
            for ci in range(len(d_sx)):
                chunk = d_sx[ci]
                c_len = len(chunk)
                # Normalize in small slices so peak float32 temp stays < 50 MB!
                for sl in range(0, c_len, 2048):
                    sub = chunk[sl : sl + 2048].astype(np.float32)
                    sub -= feature_mean
                    sub *= inv_std
                    SX_norm[pos + sl : pos + sl + len(sub)] = sub.astype(np.float16)
                SM[pos : pos + c_len] = d_sm[ci]
                SQ[pos : pos + c_len] = d_sq[ci]
                SCH[pos : pos + c_len] = d_ch[ci]
                SMC[pos : pos + c_len] = d_mc[ci]
                SCLS[pos : pos + c_len] = d_cls[ci]
                d_sx[ci] = None  # free immediately as we copy!
                pos += c_len
            del d_sx, d_sm, d_sq, d_ch, d_mc, d_cls

            ws_opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3.0e-4)
            model.train()
            ws_bs = 768
            last_v, last_c = 0.0, 0.0
            for ep_i in range(args.distill_epochs):
                ep_p = ep_i / max(1.0, float(args.distill_epochs - 1))
                ws_lr = 1.5e-4 + 0.5 * (1.2e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * ep_p))
                for pg in ws_opt.param_groups:
                    pg["lr"] = ws_lr
                perm = np.random.permutation(n_ws)
                vsum, csum, nb = 0.0, 0.0, 0
                for st in range(0, n_ws, ws_bs):
                    idx = perm[st : st + ws_bs]
                    bx = torch.from_numpy(SX_norm[idx].astype(np.float32)).to(device)
                    bm = torch.from_numpy(SM[idx]).to(device)
                    bq_v5 = torch.from_numpy(SQ[idx]).to(device)
                    bch = torch.from_numpy(SCH[idx]).to(device)
                    bmc = torch.from_numpy(SMC[idx]).to(device)
                    bcls = torch.from_numpy(SCLS[idx]).to(device)

                    q_pred, logits, sv_pred = model.forward_set(bx, bm)
                    mf = bm.float()
                    mtot = mf.sum().clamp_min(1.0)
                    mcnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)

                    loss_distill_q = (F.mse_loss(q_pred, bq_v5, reduction="none") * mf).sum() / mtot
                    qp_adv = q_pred - (q_pred * mf).sum(dim=-1, keepdim=True) / mcnt
                    qv5_adv = bq_v5 - (bq_v5 * mf).sum(dim=-1, keepdim=True) / mcnt
                    loss_distill_adv = (F.mse_loss(qp_adv, qv5_adv, reduction="none") * mf).sum() / mtot

                    neg_inf = torch.full_like(q_pred, -1e9)
                    tgt_dist = F.softmax(torch.where(bm, bq_v5, neg_inf) / 0.25, dim=-1)
                    pred_log = F.log_softmax(torch.where(bm, q_pred, neg_inf) / 0.25, dim=-1)
                    loss_kl = -(tgt_dist * torch.where(bm, pred_log, torch.zeros_like(pred_log))).sum(dim=-1).mean()

                    ar = torch.arange(len(idx), device=device)
                    ch_q = q_pred[ar, bch]
                    ch_lg = logits[ar, bch]
                    loss_mc = F.mse_loss(ch_q, bmc)
                    loss_sv = F.mse_loss(sv_pred, bmc)
                    loss_c = F.cross_entropy(ch_lg, bcls, label_smoothing=0.01)

                    loss = (
                        0.60 * loss_distill_q
                        + 1.25 * loss_distill_adv
                        + 0.65 * loss_kl
                        + 0.70 * loss_mc
                        + 0.55 * loss_sv
                        + 0.45 * loss_c
                    )
                    ws_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    ws_opt.step()
                    vsum += float(loss_mc.item())
                    csum += float(loss_c.item())
                    nb += 1
                last_v = vsum / max(1, nb)
                last_c = csum / max(1, nb)

            seed_keep = min(n_ws, 60_000)
            seed_set_tuple = (
                SX_norm[-seed_keep:].copy(),
                SM[-seed_keep:].copy(),
                SCH[-seed_keep:].copy(),
                SMC[-seed_keep:].copy(),
                SCLS[-seed_keep:].copy(),
            )
            del SX_norm, SM, SQ, SCH, SMC, SCLS
            ema_model.load_state_dict(model.state_dict())
            ema_model.eval()
            init_w = ema_model.export_numpy_weights(feature_mean, feature_std)

            val_wr_v5, val_gain_v5, _, val_n_v5 = evaluate_model(
                executor, n_workers, init_w, "neural",
                total_pairs=args.val_pairs_v5, seed_base=7010000, opp_weights=frozen_v5_weights
            )
            val_wr_h, val_gain_h, _, val_n_h = evaluate_model(
                executor, n_workers, init_w, "heuristic",
                total_pairs=args.val_pairs_heur, seed_base=7020000
            )
            print(
                f"[Phase 1 Distill+Oracle] ep={total_episodes:6d} menus={n_ws:,} | oraMSE={ora_last_v:.3f} mcL={last_v:.3f} | "
                f"vsV5({val_n_v5}g): WR={val_wr_v5*100:5.2f}%({val_gain_v5:+.3f}) | "
                f"vsHeur({val_n_h}g): WR={val_wr_h*100:5.2f}%({val_gain_h:+.3f}) | "
                f"peakRSS={rss_gb():.2f}GB | {time.time()-p1_t0:.1f}s",
                flush=True,
            )
            history.append({
                "episode": int(total_episodes),
                "valueLoss": round(last_v, 4),
                "outcomeLoss": round(last_c, 4),
                "winRateVsHeuristic": round(val_wr_h, 4),
                "avgLevelGainVsHeuristic": round(val_gain_h, 4),
            })
            if not args.pilot:
                torch.save(
                    {
                        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "ema_state_dict": {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
                        "oracle_state_dict": {k: v.detach().cpu().clone() for k, v in oracle.state_dict().items()},
                        "ema_oracle_state_dict": {k: v.detach().cpu().clone() for k, v in ema_oracle.state_dict().items()},
                        "feature_mean": feature_mean,
                        "feature_std": feature_std,
                        "oracle_mean": oracle_mean,
                        "oracle_std": oracle_std,
                        "episode": total_episodes,
                        "samples": total_samples,
                        "next_round": 0,
                        "history": history,
                        "val_wr_v5": val_wr_v5,
                        "val_gain_v5": val_gain_v5,
                        "val_wr_h": val_wr_h,
                        "val_gain_h": val_gain_h,
                    },
                    ckpt_dir / "phase1_v6.pt",
                )

        # Allocate Phase 2 replay buffers ONLY AFTER Phase 1 large arrays are freed!
        set_buf = SetReplayBuffer(max_size=args.set_buffer_size)
        crn_buf = MenuCRNBuffer(max_size=args.crn_buffer_size)
        if seed_set_tuple is not None:
            s_x, s_m, s_ch, s_mc, s_cls = seed_set_tuple
            sk = len(s_x)
            set_buf.add(
                s_x, s_m, s_ch, s_mc, s_mc, s_cls, s_mc,
                np.zeros((sk, MENU_MAX), dtype=np.float32),
                np.zeros((sk,), dtype=np.bool_),
            )
            del seed_set_tuple, s_x, s_m, s_ch, s_mc, s_cls

        # =========================================================================
        # PHASE 2: Overnight PFSP League + PerfectDou CTDE + CRN RL
        # =========================================================================
        def composite_score(wr_v5: float, gain_v5: float, wr_h: float, gain_h: float) -> float:
            # Win-Rate-First + Level-Gain Pareto objective vs Frozen DanZero-v5 & Strong Heuristic
            return 7.0 * (wr_v5 - 0.5) + 0.55 * gain_v5 + 1.8 * (wr_h - 0.5) + 0.15 * gain_h

        best_score = composite_score(val_wr_v5, val_gain_v5, val_wr_h, val_gain_h)
        best_wr_v5 = val_wr_v5
        best_gain_v5 = val_gain_v5
        best_wr_h = val_wr_h
        best_gain_h = val_gain_h
        best_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        best_w = init_w
        best_deep_score = -1e9
        best_deep_sd: Optional[Dict[str, torch.Tensor]] = None

        league = PFSPLeague(frozen_v5_weights=frozen_v5_weights, max_v6_opponents=12)
        league.add_v6_checkpoint("v6_init", init_w, init_wr=0.50)
        top_ckpts: List[Tuple[float, Dict[str, torch.Tensor]]] = [(best_score, best_sd)]

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_max, weight_decay=3.0e-4)
        ora_opt = torch.optim.AdamW(oracle.parameters(), lr=4.5e-4, weight_decay=1.5e-3)
        last_ema_score = best_score

        for it in range(start_round, args.rounds):
            it_t0 = time.time()
            prog = it / max(1.0, float(args.rounds - 1))
            eps_b = args.eps_start - (args.eps_start - args.eps_end) * prog
            temp_b = 0.18 - 0.10 * prog
            eps_r = max(0.002, 0.15 * eps_b)
            td_lam = 0.85

            # 2-round smooth warmup into cosine decay
            if it < 2 and args.rounds > 4:
                lr = args.lr_max * (0.40 + 0.30 * it)
            else:
                cos_p = max(0.0, (it - 2) / max(1.0, float(args.rounds - 3)))
                lr = args.lr_min + 0.5 * (args.lr_max - args.lr_min) * (1.0 + math.cos(math.pi * cos_p))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Smooth Oracle LR decay too so Oracle stays sharp over long overnight runs
            ora_lr = 1.5e-4 + 0.5 * (4.5e-4 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
            for pg in ora_opt.param_groups:
                pg["lr"] = ora_lr

            ora_ramp = min(1.0, 0.70 + 0.10 * it)

            ema_w = ema_model.export_numpy_weights(feature_mean, feature_std)
            rollout_w = ema_w if last_ema_score >= best_score - 0.25 else best_w
            ora_w = ema_oracle.export_numpy_weights(oracle_mean, oracle_std)
            pfsp_pool, pfsp_probs = league.get_pool_and_probs()

            per_w = args.hands_per_round // n_workers
            rem_w = args.hands_per_round % n_workers
            tasks = [
                (
                    per_w + (1 if w < rem_w else 0),
                    rollout_w,
                    ora_w,
                    pfsp_pool,
                    pfsp_probs,
                    eps_b,
                    temp_b,
                    eps_r,
                    td_lam,
                    args.oracle_menu_prob,
                    args.branch_prob,
                    (args.seed * 100000) + it * 1000 + w,
                )
                for w in range(n_workers)
            ]

            round_opp_stats: Dict[str, List[int]] = {}
            r_hands = 0
            ora_val_mse = 0.0
            ora_val_checked = False

            # Stream every worker's chunk directly into circular replay buffers (ZERO np.concatenate RAM spike!)
            for tup in executor.map(_worker_pfsp_ctde_league, tasks):
                (
                    ox, oytd, oymc, oc,
                    sx, sm, sch, sytd, symc, sc, ssv, som, sho,
                    cx, cm, csl, cg, cc, cv, o_stats, hc
                ) = tup
                if len(ox) > 0:
                    ox_n = (ox - oracle_mean) * oracle_inv_std
                    if not ora_val_checked:
                        with torch.no_grad():
                            ema_oracle.eval()
                            sub_n = min(4096, len(ox_n))
                            p_chk, _ = ema_oracle(torch.from_numpy(ox_n[:sub_n]).to(device))
                            ora_val_mse = float(F.mse_loss(p_chk, torch.from_numpy(oymc[:sub_n]).to(device)).item())
                        ora_val_checked = True
                    oracle_buf.add(ox_n, oytd, oymc, oc)
                if len(sx) > 0:
                    sx_n = np.empty_like(sx)
                    for sl in range(0, len(sx), 2048):
                        sub = sx[sl : sl + 2048].astype(np.float32)
                        sub -= feature_mean
                        sub *= inv_std
                        sx_n[sl : sl + len(sub)] = sub.astype(np.float16)
                    total_samples += len(sx_n)
                    set_buf.add(sx_n, sm, sch, sytd, symc, sc, ssv, som, sho)
                if len(cx) > 0:
                    cx_n = np.empty_like(cx)
                    for sl in range(0, len(cx), 2048):
                        sub = cx[sl : sl + 2048].astype(np.float32)
                        sub -= feature_mean
                        sub *= inv_std
                        cx_n[sl : sl + len(sub)] = sub.astype(np.float16)
                    crn_buf.add(cx_n, cm, csl, cg, cc, cv)
                for k_nm, (w_cnt, g_cnt) in o_stats.items():
                    acc_st = round_opp_stats.setdefault(k_nm, [0, 0])
                    acc_st[0] += w_cnt
                    acc_st[1] += g_cnt
                r_hands += hc

            league.update_stats(round_opp_stats)
            total_episodes += r_hands

            sim_dt = time.time() - it_t0

            # Step 2A: Continuously update 512D PerfectOracleCritic on MPS GPU
            oracle.train()
            ob_n = oracle_buf.size
            ora_v_sum, ora_nb = 0.0, 0
            for _ in range(args.oracle_steps_per_round):
                idx = np.random.randint(0, ob_n, size=min(2048, ob_n))
                bx = torch.from_numpy(oracle_buf.X[idx]).to(device)
                by = torch.from_numpy(0.45 * oracle_buf.Y_td[idx] + 0.55 * oracle_buf.Y_mc[idx]).to(device)
                bc = torch.from_numpy(oracle_buf.C[idx]).to(device)
                pv, pl = oracle(bx)
                lv = F.mse_loss(pv, by)
                lc = F.cross_entropy(pl, bc, label_smoothing=0.01)
                loss = lv + 0.45 * lc
                ora_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(oracle.parameters(), 1.5)
                ora_opt.step()
                with torch.no_grad():
                    for pe, po in zip(ema_oracle.parameters(), oracle.parameters()):
                        pe.lerp_(po, 0.025)
                ora_v_sum += float(lv.item())
                ora_nb += 1
            ora_loss_avg = ora_v_sum / max(1, ora_nb)

            # Step 2B: Update DanZeroV6Net (Multi-Head Cross-Action Self-Attention ResNet + V(s))
            model.train()
            sb_n = set_buf.size
            cb_n = crn_buf.size
            bs = min(args.batch_size, sb_n)
            c_bs = min(128, cb_n)
            v_sum, oadv_sum, crn_sum, sv_sum, nb = 0.0, 0.0, 0.0, 0.0, 0
            tau = args.ema_tau

            for _step in range(args.steps_per_round):
                idx = np.random.randint(0, sb_n, size=bs)
                bx = torch.from_numpy(set_buf.X[idx].astype(np.float32)).to(device)
                bm = torch.from_numpy(set_buf.M[idx]).to(device)
                bch = torch.from_numpy(set_buf.CH[idx]).to(device)
                by_td = torch.from_numpy(set_buf.Y_td[idx]).to(device)
                by_mc = torch.from_numpy(set_buf.Y_mc[idx]).to(device)
                bc = torch.from_numpy(set_buf.C[idx]).to(device)
                bsv_ora = torch.from_numpy(set_buf.SV_ora[idx]).to(device)
                bo_menu = torch.from_numpy(set_buf.O_menu[idx]).to(device)
                bhas_o = torch.from_numpy(set_buf.has_O[idx]).to(device)

                q_pred, logits, sv_pred = model.forward_set(bx, bm)
                ar = torch.arange(bs, device=device)
                ch_q = q_pred[ar, bch]
                ch_lg = logits[ar, bch]

                # 1. Chosen-action Oracle-bootstrapped TD + MC value & outcome loss
                y_tgt = 0.55 * by_td + 0.45 * by_mc
                loss_v = F.mse_loss(ch_q, y_tgt)
                loss_c = F.cross_entropy(ch_lg, bc, label_smoothing=0.01)
                probs = F.softmax(ch_lg, dim=-1)
                exp_cls = (probs * payoffs_t).sum(dim=-1)
                loss_cons = 0.04 * F.mse_loss(ch_q, exp_cls.detach()) + 0.08 * F.mse_loss(exp_cls, ch_q.detach())

                # 2. Dedicated State-Value V(s) head supervised by low-variance Oracle + MC blend
                loss_sv = F.mse_loss(sv_pred, 0.55 * bsv_ora + 0.45 * by_mc)

                # 3. Unbiased PerfectDou CTDE Dense Full-Menu Counterfactual Oracle Advantage Loss
                #    (MSE on Q & zero-mean advantages is Bayes-unbiased; gentle T=0.70 soft-rank avoids Jensen bias!)
                loss_oadv = torch.zeros((), device=device)
                loss_omse = torch.zeros((), device=device)
                loss_orank = torch.zeros((), device=device)
                if bhas_o.any():
                    oq = q_pred[bhas_o]
                    om = bm[bhas_o]
                    ot = bo_menu[bhas_o]
                    mf = om.float()
                    mcnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    mtot = mf.sum().clamp_min(1.0)
                    loss_omse = (F.mse_loss(oq, ot, reduction="none") * mf).sum() / mtot
                    oq_adv = oq - (oq * mf).sum(dim=-1, keepdim=True) / mcnt
                    ot_adv = ot - (ot * mf).sum(dim=-1, keepdim=True) / mcnt
                    loss_oadv = (F.mse_loss(oq_adv, ot_adv, reduction="none") * mf).sum() / mtot
                    ni = torch.full_like(oq, -1e9)
                    tgt_p = F.softmax(torch.where(om, ot, ni) / 0.70, dim=-1)
                    log_p = F.log_softmax(torch.where(om, oq, ni) / 0.70, dim=-1)
                    loss_orank = -(tgt_p * torch.where(om, log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()

                loss = (
                    loss_v
                    + 0.45 * loss_c
                    + loss_cons
                    + 0.45 * loss_sv
                    + (0.35 * ora_ramp) * loss_omse
                    + (1.15 * ora_ramp) * loss_oadv
                    + (0.10 * ora_ramp) * loss_orank
                )

                # 4. Exact-Deal CRN 4-Way Unbiased Rollout Counterfactual Anchor (inside full menu!)
                if cb_n >= 32:
                    cidx = np.random.randint(0, cb_n, size=c_bs)
                    cx = torch.from_numpy(crn_buf.X[cidx].astype(np.float32)).to(device)
                    cm = torch.from_numpy(crn_buf.M[cidx]).to(device)
                    csl = torch.from_numpy(crn_buf.SLOTS[cidx]).to(device)
                    cg = torch.from_numpy(crn_buf.G[cidx]).to(device)
                    cc = torch.from_numpy(crn_buf.C[cidx]).to(device)
                    cv = torch.from_numpy(crn_buf.VALID[cidx]).to(device)

                    cq_all, clg_all, _ = model.forward_set(cx, cm)
                    cq = torch.gather(cq_all, 1, csl)
                    clg = torch.gather(clg_all, 1, csl.unsqueeze(-1).expand(-1, -1, 6))

                    vf = cv.float()
                    vcnt = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    vtot = vf.sum().clamp_min(1.0)

                    loss_crn_v = (F.mse_loss(cq, cg, reduction="none") * vf).sum() / vtot
                    cq_adv = cq - (cq * vf).sum(dim=-1, keepdim=True) / vcnt
                    cg_adv = cg - (cg * vf).sum(dim=-1, keepdim=True) / vcnt
                    loss_crn_adv = (F.mse_loss(cq_adv, cg_adv, reduction="none") * vf).sum() / vtot
                    loss_crn_c = F.cross_entropy(clg[cv], cc[cv], label_smoothing=0.01)

                    loss = loss + 0.50 * loss_crn_v + 1.05 * loss_crn_adv + 0.20 * loss_crn_c
                    crn_sum += float(loss_crn_adv.item())

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()

                with torch.no_grad():
                    for pe, po in zip(ema_model.parameters(), model.parameters()):
                        pe.lerp_(po, tau)

                v_sum += float(loss_v.item())
                oadv_sum += float(loss_oadv.item())
                sv_sum += float(loss_sv.item())
                nb += 1

            last_v = v_sum / max(1, nb)
            last_oadv = oadv_sum / max(1, nb)
            last_crn = crn_sum / max(1, nb)
            last_sv = sv_sum / max(1, nb)

            should_val = ((it + 1) % args.val_every == 0) or (it == args.rounds - 1)
            if not should_val:
                print(
                    f"Round {it+1:3d}/{args.rounds:3d} | ep={total_episodes:7d} | sBuf={sb_n:6d} cBuf={cb_n:5d} | "
                    f"lr={lr:.2e} | oraVal={ora_val_mse:.3f} oraL={ora_loss_avg:.3f} vL={last_v:.3f} "
                    f"oAdv={last_oadv:.3f} crn={last_crn:.3f} | {league.summary_str()} | "
                    f"sim={sim_dt:.1f}s tot={time.time()-it_t0:.1f}s",
                    flush=True,
                )
                continue

            model.eval()
            ema_model.eval()
            ema_cand_w = ema_model.export_numpy_weights(feature_mean, feature_std)
            onl_cand_w = model.export_numpy_weights(feature_mean, feature_std)

            ema_wr_v5, ema_gain_v5, _, _ = evaluate_model(
                executor, n_workers, ema_cand_w, "neural",
                total_pairs=args.val_pairs_v5, seed_base=7010000, opp_weights=frozen_v5_weights
            )
            onl_wr_v5, onl_gain_v5, _, _ = evaluate_model(
                executor, n_workers, onl_cand_w, "neural",
                total_pairs=args.val_pairs_v5, seed_base=7010000, opp_weights=frozen_v5_weights
            )
            ema_wr_h, ema_gain_h, _, _ = evaluate_model(
                executor, n_workers, ema_cand_w, "heuristic",
                total_pairs=args.val_pairs_heur, seed_base=7020000
            )
            onl_wr_h, onl_gain_h, _, _ = evaluate_model(
                executor, n_workers, onl_cand_w, "heuristic",
                total_pairs=args.val_pairs_heur, seed_base=7020000
            )

            sc_ema = composite_score(ema_wr_v5, ema_gain_v5, ema_wr_h, ema_gain_h)
            sc_onl = composite_score(onl_wr_v5, onl_gain_v5, onl_wr_h, onl_gain_h)
            last_ema_score = sc_ema

            if sc_ema >= sc_onl:
                src, p_sc = "EMA", sc_ema
                p_wr_v5, p_g_v5, p_wr_h, p_g_h = ema_wr_v5, ema_gain_v5, ema_wr_h, ema_gain_h
                p_w = ema_cand_w
                p_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            else:
                src, p_sc = "ONL", sc_onl
                p_wr_v5, p_g_v5, p_wr_h, p_g_h = onl_wr_v5, onl_gain_v5, onl_wr_h, onl_gain_h
                p_w = onl_cand_w
                p_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            top_ckpts.append((p_sc, p_sd))
            top_ckpts.sort(key=lambda x: x[0], reverse=True)
            if len(top_ckpts) > 6:
                top_ckpts.pop()

            is_new_best = p_sc > best_score
            if is_new_best:
                best_score = p_sc
                best_wr_v5, best_gain_v5 = p_wr_v5, p_g_v5
                best_wr_h, best_gain_h = p_wr_h, p_g_h
                best_sd = p_sd
                best_w = p_w
                if not args.pilot:
                    torch.save(
                        {
                            "state_dict": best_sd,
                            "oracle_state_dict": {k: v.detach().cpu().clone() for k, v in ema_oracle.state_dict().items()},
                            "feature_mean": feature_mean,
                            "feature_std": feature_std,
                            "oracle_mean": oracle_mean,
                            "oracle_std": oracle_std,
                            "episode": total_episodes,
                            "samples": total_samples,
                            "next_round": it + 1,
                            "val_wr_v5": p_wr_v5,
                            "val_gain_v5": p_g_v5,
                            "val_wr_h": p_wr_h,
                            "val_gain_h": p_g_h,
                        },
                        ckpt_dir / "best_v6.pt",
                    )
                league.add_v6_checkpoint(f"v6_r{it+1}", p_w, init_wr=0.50)
                tag = f"*NEW BEST ({src})*"
            else:
                tag = f"(kept best | {src})"
                if sc_onl < best_score - 0.55:
                    with torch.no_grad():
                        for k, p in model.state_dict().items():
                            p.copy_(0.5 * p + 0.5 * best_sd[k].to(device))
                    tag = f"(soft-anchor ONL->best | {src})"

            print(
                f"Round {it+1:3d}/{args.rounds:3d} | ep={total_episodes:7d} | lr={lr:.2e} | "
                f"oraVal={ora_val_mse:.3f} vL={last_v:.3f} oAdv={last_oadv:.3f} | "
                f"vsV5({args.val_pairs_v5*2}g): EMA={ema_wr_v5*100:5.2f}%({ema_gain_v5:+.2f}) "
                f"ONL={onl_wr_v5*100:5.2f}%({onl_gain_v5:+.2f}) | "
                f"Heur({args.val_pairs_heur*2}g): EMA={ema_wr_h*100:5.2f}%({ema_gain_h:+.2f}) | "
                f"{league.summary_str()} | tot={time.time()-it_t0:.1f}s {tag}",
                flush=True,
            )
            history.append({
                "episode": int(total_episodes),
                "valueLoss": round(last_v, 4),
                "outcomeLoss": round(last_sv, 4),
                "winRateVsHeuristic": round(p_wr_h, 4),
                "avgLevelGainVsHeuristic": round(p_g_h, 4),
            })

            # Deep 2,000-game (1,000-pair) unseen duplicate checkpoint validation vs Frozen DanZero-v5!
            do_deep_val = ((it + 1) % args.deep_val_every == 0) or (it == args.rounds - 1)
            if do_deep_val:
                deep_q_w = quantize_numpy_weights(best_w, decimals=4)
                d_wr_v5, d_g_v5, d_dw_v5, d_n_v5, per_lv = evaluate_model(
                    executor, n_workers, deep_q_w, "neural",
                    total_pairs=args.deep_val_pairs_v5, seed_base=7100000, opp_weights=frozen_v5_weights,
                    return_per_level=True,
                )
                d_wr_h, d_g_h, d_dw_h, d_n_h = evaluate_model(
                    executor, n_workers, deep_q_w, "heuristic",
                    total_pairs=300 if not args.pilot else 20, seed_base=7200000
                )
                d_wr_g, _d_g_g, _d_dw_g, d_n_g = evaluate_model(
                    executor, n_workers, deep_q_w, "greedy",
                    total_pairs=200 if not args.pilot else 20, seed_base=7300000
                )
                lv_min = min(per_lv) * 100.0
                lv_min_name = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"][int(np.argmin(per_lv))]
                d_sc = 7.0 * (d_wr_v5 - 0.5) + 0.55 * d_g_v5 + 1.2 * (d_wr_h - 0.5)
                print(
                    f"  [DEEP VAL QUANTIZED @ r{it+1}] vs Frozen v5 ({d_n_v5}g): "
                    f"WR={d_wr_v5*100:.2f}% AvgGain={d_g_v5:+.3f} 1-2={d_dw_v5*100:.2f}% minLv=Lv{lv_min_name}({lv_min:.1f}%) | "
                    f"Heur({d_n_h}g)={d_wr_h*100:.2f}%({d_g_h:+.2f}) Greedy({d_n_g}g)={d_wr_g*100:.2f}%",
                    flush=True,
                )
                if d_sc > best_deep_score and not args.pilot:
                    best_deep_score = d_sc
                    best_deep_sd = copy.deepcopy(best_sd)
                    tmp_w = copy.deepcopy(deep_q_w)
                    wn, w_all_mse, w_eg_mse = train_world_value_net(
                        ema_oracle, oracle_buf, oracle_mean, oracle_std, device,
                        hidden_dim=args.world_hidden, steps=400
                    )
                    tmp_w["world"] = quantize_numpy_weights(
                        {"mean": feature_mean, "std": feature_std, "fc1": best_w["fc1"], "fc2": best_w["fc2"],
                         "fc3": best_w["fc3"], "value_head": best_w["value_head"], "outcome_head": best_w["outcome_head"],
                         "world": wn.export_numpy_weights(oracle_mean, oracle_std)},
                        decimals=4,
                    )["world"]
                    interim_payload = build_v6_export_payload(
                        final_w=tmp_w,
                        feature_mean=feature_mean,
                        feature_std=feature_std,
                        total_episodes=total_episodes,
                        total_samples=total_samples,
                        hidden_dim=hidden_dim,
                        attn_dim=attn_dim,
                        attn_heads=attn_heads,
                        history=history[-25:],
                        n_h=d_n_h,
                        wr_g=d_wr_g,
                        wr_h=d_wr_h,
                        gain_h=d_g_h,
                        dw_h=d_dw_h,
                        wr_v5=d_wr_v5,
                        gain_v5=d_g_v5,
                    )
                    tmp_out = export_path.with_suffix(".tmp.json")
                    with open(tmp_out, "w", encoding="utf-8") as fp:
                        json.dump(interim_payload, fp, separators=(",", ":"))
                    tmp_out.replace(export_path)
                    sz_mb = export_path.stat().st_size / (1024.0 * 1024.0)
                    print(
                        f"  [CHECKPOINT EXPORT] {export_path.name} ({sz_mb:.2f} MB) | "
                        f"worldMSE(all={w_all_mse:.3f}, eg={w_eg_mse:.3f})",
                        flush=True,
                    )

            if not args.pilot:
                torch.save(
                    {
                        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "ema_state_dict": {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
                        "oracle_state_dict": {k: v.detach().cpu().clone() for k, v in oracle.state_dict().items()},
                        "ema_oracle_state_dict": {k: v.detach().cpu().clone() for k, v in ema_oracle.state_dict().items()},
                        "feature_mean": feature_mean,
                        "feature_std": feature_std,
                        "oracle_mean": oracle_mean,
                        "oracle_std": oracle_std,
                        "episode": total_episodes,
                        "samples": total_samples,
                        "next_round": it + 1,
                        "history": history,
                        "val_wr_v5": best_wr_v5,
                        "val_gain_v5": best_gain_v5,
                        "val_wr_h": best_wr_h,
                        "val_gain_h": best_gain_h,
                    },
                    ckpt_dir / "latest_v6.pt",
                )

        # Checkpoint SWA check across top checkpoints on validation
        if best_deep_sd is not None:
            model.load_state_dict(best_deep_sd)
            model.eval()
            bd_w = model.export_numpy_weights(feature_mean, feature_std)
            bd_wr_v5, bd_g_v5, _, _ = evaluate_model(
                executor, n_workers, bd_w, "neural",
                total_pairs=args.deep_val_pairs_v5, seed_base=7100000, opp_weights=frozen_v5_weights
            )
            cur_wr_v5, cur_g_v5, _, _ = evaluate_model(
                executor, n_workers, best_w, "neural",
                total_pairs=args.deep_val_pairs_v5, seed_base=7100000, opp_weights=frozen_v5_weights
            )
            if 7.0 * (bd_wr_v5 - 0.5) + 0.55 * bd_g_v5 > 7.0 * (cur_wr_v5 - 0.5) + 0.55 * cur_g_v5:
                print(
                    f"[Select Deep-Val Best] deepBest={bd_wr_v5*100:.2f}%({bd_g_v5:+.3f}) > "
                    f"fastBest={cur_wr_v5*100:.2f}%({cur_g_v5:+.3f})",
                    flush=True,
                )
                best_sd = best_deep_sd
                best_w = bd_w

        if len(top_ckpts) >= 2:
            cur_deep_wr, cur_deep_g, _, _ = evaluate_model(
                executor, n_workers, best_w, "neural",
                total_pairs=args.deep_val_pairs_v5, seed_base=7100000, opp_weights=frozen_v5_weights
            )
            cur_deep_sc = 7.0 * (cur_deep_wr - 0.5) + 0.55 * cur_deep_g
            for k_swa in sorted({k for k in (2, 3, len(top_ckpts)) if 2 <= k <= len(top_ckpts)}):
                swa_sd = average_state_dicts([sd for _, sd in top_ckpts[:k_swa]])
                model.load_state_dict(swa_sd)
                model.eval()
                swa_w = model.export_numpy_weights(feature_mean, feature_std)
                swa_wr_v5, swa_g_v5, _, _ = evaluate_model(
                    executor, n_workers, swa_w, "neural",
                    total_pairs=args.deep_val_pairs_v5, seed_base=7100000, opp_weights=frozen_v5_weights
                )
                swa_sc = 7.0 * (swa_wr_v5 - 0.5) + 0.55 * swa_g_v5
                print(
                    f"[SWA top-{k_swa} (2000g deep-val)] vsV5={swa_wr_v5*100:5.2f}%({swa_g_v5:+.3f}) | "
                    f"sc={swa_sc:+.3f} (cur={cur_deep_sc:+.3f})",
                    flush=True,
                )
                if swa_sc > cur_deep_sc:
                    cur_deep_sc = swa_sc
                    best_sd = swa_sd
                    best_w = swa_w

        # =========================================================================
        # DISTILL FINAL COMPACT 4-HAND WORLD VALUE NET & FINAL QUANTIZED EVAL
        # =========================================================================
        world_steps = 800 if not args.pilot else 30
        world_net, w_all_mse, w_eg_mse = train_world_value_net(
            ema_oracle, oracle_buf, oracle_mean, oracle_std, device,
            hidden_dim=args.world_hidden, steps=world_steps
        )
        print(
            f"[WorldValueNet Distilled] 120 -> {args.world_hidden} -> {args.world_hidden} -> 1 | "
            f"MSE(all={w_all_mse:.4f}, endgame<=28={w_eg_mse:.4f})",
            flush=True,
        )

        model.load_state_dict(best_sd)
        model.eval()
        raw_export_w = model.export_numpy_weights(feature_mean, feature_std)
        raw_export_w["world"] = world_net.export_numpy_weights(oracle_mean, oracle_std)
        final_w = quantize_numpy_weights(raw_export_w, decimals=4)

        hp_v5 = 1000 if not args.pilot else 30
        hp_h = 300 if not args.pilot else 30
        hp_g = 200 if not args.pilot else 20

        wr_v5, gain_v5, dw_v5, n_v5, per_lv_v5 = evaluate_model(
            executor, n_workers, final_w, "neural",
            total_pairs=hp_v5, seed_base=8500000, opp_weights=frozen_v5_weights,
            return_per_level=True,
        )
        wr_h, gain_h, dw_h, n_h = evaluate_model(
            executor, n_workers, final_w, "heuristic",
            total_pairs=hp_h, seed_base=8600000
        )
        wr_g, gain_g, dw_g, n_g = evaluate_model(
            executor, n_workers, final_w, "greedy",
            total_pairs=hp_g, seed_base=8700000
        )
        lv_names = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
        lv_str = " ".join(f"Lv{nm}:{wr*100:.1f}%" for nm, wr in zip(lv_names, per_lv_v5))
        print(
            f"\n[HELD-OUT QUANTIZED DanZero-v6 (DISJOINT SEEDS)]\n"
            f"  vs Frozen DanZero-v5 ({n_v5}g): WR={wr_v5*100:.2f}%, AvgGain={gain_v5:+.3f}, 1-2={dw_v5*100:.2f}%\n"
            f"  Per-level vs v5: {lv_str}\n"
            f"  vs Strong Heuristic  ({n_h}g): WR={wr_h*100:.2f}%, AvgGain={gain_h:+.3f}, 1-2={dw_h*100:.2f}%\n"
            f"  vs Greedy            ({n_g}g): WR={wr_g*100:.2f}%, AvgGain={gain_g:+.3f}, 1-2={dw_g*100:.2f}%",
            flush=True,
        )

    payload = build_v6_export_payload(
        final_w=final_w,
        feature_mean=feature_mean,
        feature_std=feature_std,
        total_episodes=total_episodes,
        total_samples=total_samples,
        hidden_dim=hidden_dim,
        attn_dim=attn_dim,
        attn_heads=attn_heads,
        history=history[-25:],
        n_h=n_h,
        wr_g=wr_g,
        wr_h=wr_h,
        gain_h=gain_h,
        dw_h=dw_h,
        wr_v5=wr_v5,
        gain_v5=gain_v5,
    )
    out_file = export_path if not args.pilot else ckpt_dir / "weights_v6_pilot.json"
    with open(out_file, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, separators=(",", ":"))
    size_mb = out_file.stat().st_size / (1024.0 * 1024.0)
    print(f"[SAVED] {out_file} ({size_mb:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
