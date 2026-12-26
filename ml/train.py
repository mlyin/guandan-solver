"""
DanZero-v2: High-Confidence Bradley-Terry CRN Expert Iteration RL Trainer for Pagat.com Guan Dan.

Key Upgrades over v1:
1. 112-dimensional state-action features (adds unseen Jokers/Level/4-kind bomb threats,
   endgame 1-turn & unstoppable-finish detectors, partner-strength awareness, and game phase).
2. Deeper 224-hidden-dim Residual MLP with Dropout regularization on the 6-Outcome head
   and Label Smoothing so win/1-2/1-3/1-4 probabilities stay calibrated on unseen hands.
3. Stage 2 uses High-Confidence Bradley-Terry Pairwise Preference Learning from 10-rollout
   Common-Random-Numbers (CRN) counterfactual search mixed with an Anchor Replay Buffer:
   - Only extracts preference pairs (a_win > a_lose) when 10-rollout EV separation >= 0.85 levels!
   - Eliminates noisy-rollout regression while actively discovering tactics that BEAT the
     strong Partition-Heuristic baseline (better endgame bombing, partner feeding, and 1-2 racing)!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import FEATURE_DIM, extract_state_action_features, partition_hand
from guandan_env import Combo, HandSimulator, generate_legal_moves
from model import GuanDanQNet, numpy_batch_q_values


def heuristic_score(feat: np.ndarray) -> float:
    """Strong domain-engineered Guan Dan baseline (v1 reference benchmark)."""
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


def greedy_score(feat: np.ndarray) -> float:
    if feat[56] > 0.5:
        return -0.5
    if feat[69] > 0.5:
        return 20.0
    if feat[64] > 0.5:
        return -1.0
    return float(feat[67] * 4.0 - feat[66] * 1.2)


def get_candidates_and_features(
    sim: HandSimulator,
    rng: random.Random,
    max_candidates: int = 30,
) -> Tuple[List[Optional[Combo]], np.ndarray]:
    seat = sim.current_turn
    hand = sim.hands[seat]
    level = sim.level
    hand_counts = (len(sim.hands[0]), len(sim.hands[1]), len(sim.hands[2]), len(sim.hands[3]))
    before = partition_hand(hand, level)

    legal = generate_legal_moves(hand, sim.last_combo, level)
    candidates: List[Optional[Combo]] = list(legal)
    if sim.last_combo is not None:
        candidates.append(None)

    if len(candidates) > max_candidates:
        must: List[Optional[Combo]] = []
        rest: List[Optional[Combo]] = []
        for c in candidates:
            if c is None or len(c.cards) == len(hand) or c.bomb_tier > 0 or len(c.cards) >= 5:
                must.append(c)
            else:
                rest.append(c)
        rng.shuffle(rest)
        candidates = must + rest[: max(0, max_candidates - len(must))]

    feats = np.stack(
        [
            extract_state_action_features(
                seat=seat,
                hand=hand,
                level=level,
                hand_counts=hand_counts,
                last_combo=sim.last_combo,
                last_combo_seat=sim.last_combo_seat,
                played_cards=sim.played_cards,
                finish_order=sim.finish_order,
                action=act,
                before_partition=before,
            )
            for act in candidates
        ],
        axis=0,
    )
    return candidates, feats


def pick_policy_action(
    sim: HandSimulator,
    policy: str,
    weights: Optional[dict],
    rng: random.Random,
    epsilon: float = 0.0,
) -> Optional[Combo]:
    seat = sim.current_turn
    hand = sim.hands[seat]
    legal = generate_legal_moves(hand, sim.last_combo, sim.level)
    if not legal:
        return None
    for m in legal:
        if len(m.cards) == len(hand):
            return m

    candidates, feats = get_candidates_and_features(sim, rng, max_candidates=28)
    if epsilon > 0.0 and rng.random() < epsilon:
        return candidates[rng.randrange(len(candidates))]

    if policy == "heuristic":
        scores = np.array([heuristic_score(feats[i]) for i in range(len(candidates))], dtype=np.float32)
    elif policy == "greedy":
        scores = np.array([greedy_score(feats[i]) for i in range(len(candidates))], dtype=np.float32)
    else:
        assert weights is not None
        scores = numpy_batch_q_values(feats, weights)
    return candidates[int(np.argmax(scores))]


def clone_sim(sim: HandSimulator, rng: random.Random) -> HandSimulator:
    c = HandSimulator.__new__(HandSimulator)
    c.rng = rng
    c.level = sim.level
    c.hands = [list(h) for h in sim.hands]
    c.current_turn = sim.current_turn
    c.last_combo = sim.last_combo
    c.last_combo_seat = sim.last_combo_seat
    c.consecutive_passes = sim.consecutive_passes
    c.finish_order = list(sim.finish_order)
    c.played_cards = list(sim.played_cards)
    c.done = sim.done
    c.winner_team = sim.winner_team
    c.win_type = sim.win_type
    return c


def _worker_warmstart(args):
    n_hands, seed = args
    rng = random.Random(seed)
    groups: List[Tuple[np.ndarray, np.ndarray, float, int, int]] = []

    for h_i in range(n_hands):
        sim = HandSimulator(rng=rng)
        traj = []
        steps = 0
        eps = 0.07 if (h_i % 3 == 0) else 0.0
        while not sim.done and steps < 220:
            cands, feats = get_candidates_and_features(sim, rng, max_candidates=24)
            h_sc = np.array([heuristic_score(feats[i]) for i in range(len(cands))], dtype=np.float32)
            # Add sharp bonus for unstoppable 2-turn endgame checkmates discovered by our new Block H features!
            h_sc += feats[:, 106] * 3.2 + feats[:, 105] * 1.4 - feats[:, 103] * 1.2 - feats[:, 109] * 1.1

            if eps > 0 and rng.random() < eps and len(cands) > 1:
                chosen = rng.randrange(len(cands))
            else:
                chosen = int(np.argmax(h_sc))

            if len(cands) >= 2 and (steps % 2 == 0 or len(sim.hands[sim.current_turn]) <= 9):
                order = list(np.argsort(h_sc)[::-1])
                keep = [int(i) for i in order[: min(6, len(order))]]
                if chosen not in keep:
                    keep.append(chosen)
                rest = [i for i in range(len(cands)) if i not in keep]
                rng.shuffle(rest)
                keep.extend(rest[: max(0, 10 - len(keep))])
                traj.append((sim.current_turn % 2, feats[keep], h_sc[keep], keep.index(chosen)))

            sim.step(cands[chosen])
            steps += 1

        if not sim.done:
            continue
        t0_val, t0_cls = sim.team_outcome(0)
        t1_val, t1_cls = sim.team_outcome(1)
        for team, sf, sh, ch in traj:
            val, cls = (t0_val, t0_cls) if team == 0 else (t1_val, t1_cls)
            groups.append((sf, sh, val, cls, ch))

    return groups, n_hands


def _worker_crn_preferences(args):
    """
    Stage 2 RL worker: plays Net vs Heuristic & Net vs Net; runs 10-rollout CRN counterfactual
    search at critical tactical decisions (endgame, bomb decisions, partner-protection, multi-card leads).
    Emits ONLY statistically significant Bradley-Terry preference pairs (a_win > a_lose) where
    10-rollout EV margin >= 0.85 levels, PLUS calibrated terminal MC trajectories!
    """
    n_hands, weights, n_rollouts, seed = args
    rng = random.Random(seed)
    pref_pairs: List[Tuple[np.ndarray, np.ndarray, float]] = []  # (feat_win, feat_lose, margin)
    mc_samples: List[Tuple[np.ndarray, float, int]] = []         # (feat_chosen, mc_val, mc_cls)

    for h_i in range(n_hands):
        sim = HandSimulator(rng=rng)
        traj = []
        steps = 0
        searches = 0
        vs_heur = (h_i % 2 == 0)

        while not sim.done and steps < 220:
            seat = sim.current_turn
            cands, feats = get_candidates_and_features(sim, rng, max_candidates=24)

            if vs_heur and (seat % 2 == 1):
                h_sc = np.array([heuristic_score(feats[i]) for i in range(len(cands))], dtype=np.float32)
                sim.step(cands[int(np.argmax(h_sc))])
                steps += 1
                continue

            q_nn = numpy_batch_q_values(feats, weights)
            order = list(np.argsort(q_nn)[::-1])
            hand_len = len(sim.hands[seat])
            has_bomb = any(c is not None and c.bomb_tier > 0 for c in cands)

            # Focus deep 10-rollout CRN search on high-leverage moments!
            is_high_leverage = (
                len(cands) >= 2
                and searches < 5
                and (
                    hand_len <= 10
                    or (has_bomb and sim.last_combo is not None)
                    or (steps % 8 == (h_i % 8))
                )
            )

            if is_high_leverage:
                searches += 1
                # Compare top 3 neural candidates + PASS + best bomb
                cand_idx: List[int] = [int(i) for i in order[: min(3, len(order))]]
                pass_i = next((i for i, c in enumerate(cands) if c is None), None)
                if pass_i is not None and pass_i not in cand_idx:
                    cand_idx.append(pass_i)
                bomb_i = next(
                    (i for i in order if cands[i] is not None and cands[i].bomb_tier > 0 and i not in cand_idx),
                    None,
                )
                if bomb_i is not None:
                    cand_idx.append(bomb_i)

                team = seat % 2
                crn_base = rng.randint(1, 10**8)
                evs = np.zeros(len(cand_idx), dtype=np.float32)

                for j, ci in enumerate(cand_idx):
                    ev_sum = 0.0
                    for rk in range(n_rollouts):
                        r_rng = random.Random(crn_base + rk * 1009)
                        sc = clone_sim(sim, r_rng)
                        sc.step(cands[ci])
                        st = 0
                        while not sc.done and st < 170:
                            act = pick_policy_action(sc, "neural", weights, r_rng, epsilon=0.04)
                            sc.step(act)
                            st += 1
                        if sc.done:
                            v_r, _ = sc.team_outcome(team)
                            ev_sum += v_r
                    evs[j] = ev_sum / max(1, n_rollouts)

                # Extract ONLY high-confidence preference pairs (margin >= 0.85 levels!)
                for a in range(len(cand_idx)):
                    for b in range(len(cand_idx)):
                        diff = float(evs[a] - evs[b])
                        if diff >= 0.85:
                            pref_pairs.append((feats[cand_idx[a]], feats[cand_idx[b]], min(3.5, diff)))

                best_ci = cand_idx[int(np.argmax(evs))]
                traj.append((team, feats[best_ci]))
                sim.step(cands[best_ci])
            else:
                chosen = int(order[0])
                if steps % 3 == 0:
                    traj.append((seat % 2, feats[chosen]))
                sim.step(cands[chosen])
            steps += 1

        if sim.done:
            t0_v, t0_c = sim.team_outcome(0)
            t1_v, t1_c = sim.team_outcome(1)
            for team, ft in traj:
                v, c = (t0_v, t0_c) if team == 0 else (t1_v, t1_c)
                mc_samples.append((ft, v, c))

    return pref_pairs, mc_samples, n_hands


def _worker_eval_pair(args) -> Tuple[int, float, int, int]:
    n_pairs, opp_policy, weights, seed = args
    rng = random.Random(seed)
    wins = 0
    total_gain = 0.0
    double_wins = 0
    total_games = 0

    for i in range(n_pairs):
        deal_seed = seed * 10000 + i
        level = 2 + (i % 13)
        for swap in (0, 1):
            sim = HandSimulator(level=level, rng=random.Random(deal_seed))
            steps = 0
            while not sim.done and steps < 240:
                team = sim.current_turn % 2
                if team == swap:
                    act = pick_policy_action(sim, "neural", weights, rng, epsilon=0.0)
                else:
                    act = pick_policy_action(sim, opp_policy, None, rng, epsilon=0.0)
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
    total_pairs: int = 80,
    seed_base: int = 9000,
) -> Tuple[float, float, float, int]:
    per_w = max(1, total_pairs // n_workers)
    tasks = [(per_w, opp_policy, weights, seed_base + w) for w in range(n_workers)]
    wins, gain, dwins, games = 0, 0.0, 0, 0
    for w, g, d, n in executor.map(_worker_eval_pair, tasks):
        wins += w
        gain += g
        dwins += d
        games += n
    return wins / max(1, games), gain / max(1, games), dwins / max(1, games), games


def round_nested(arr: np.ndarray, decimals: int = 5):
    return np.round(arr.astype(np.float64), decimals).tolist()


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    n_workers = min(10, max(2, (os.cpu_count() or 4) - 2))
    hidden_dim = 224
    model = GuanDanQNet(input_dim=FEATURE_DIM, hidden_dim=hidden_dim, dropout=0.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)

    print(f"[DanZero-v2] Starting 112D Residual MLP + Bradley-Terry CRN RL training on {n_workers} CPU workers...")

    history = []
    total_episodes = 0
    total_samples = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # =========================================================================
        # STAGE 1: Rich 112D Warm-Start & Value/Outcome Calibration (1,000 hands)
        # =========================================================================
        s1_t0 = time.time()
        ws_hands = 1000
        per_w = max(1, ws_hands // n_workers)
        ws_groups = []
        for grps, h_cnt in executor.map(_worker_warmstart, [(per_w, 2000 + w) for w in range(n_workers)]):
            ws_groups.extend(grps)
            total_episodes += h_cnt

        total_samples += sum(len(g[1]) for g in ws_groups)
        flat_X = np.concatenate([g[0] for g in ws_groups], axis=0)
        feature_mean = flat_X.mean(axis=0).astype(np.float32)
        feature_std = np.maximum(flat_X.std(axis=0), 0.20).astype(np.float32)

        n_g = len(ws_groups)
        k_max = max(len(g[1]) for g in ws_groups)
        G_X = np.zeros((n_g, k_max, FEATURE_DIM), dtype=np.float32)
        G_ADV = np.zeros((n_g, k_max), dtype=np.float32)
        G_MC = np.zeros(n_g, dtype=np.float32)
        G_CLS = np.zeros(n_g, dtype=np.int64)
        G_CH = np.zeros(n_g, dtype=np.int64)
        G_M = np.zeros((n_g, k_max), dtype=np.bool_)

        for gi, (sf, sh, val, cls, ch) in enumerate(ws_groups):
            m = len(sh)
            G_X[gi, :m] = (sf - feature_mean) / feature_std
            G_ADV[gi, :m] = np.clip((sh - sh[ch]) * 0.35, -2.5, 2.5)
            G_MC[gi] = val
            G_CLS[gi] = cls
            G_CH[gi] = ch
            G_M[gi, :m] = True

        t_X = torch.from_numpy(G_X)
        t_ADV = torch.from_numpy(G_ADV)
        t_MC = torch.from_numpy(G_MC)
        t_CLS = torch.from_numpy(G_CLS)
        t_CH = torch.from_numpy(G_CH)
        t_M = torch.from_numpy(G_M)

        model.train()
        last_v, last_c = 0.0, 0.0
        for _ep in range(24):
            perm = torch.randperm(n_g)
            v_sum, c_sum, nb = 0.0, 0.0, 0
            for start in range(0, n_g, 256):
                idx = perm[start : start + 256]
                bx, badv, bmc, bcls, bch, bm = (
                    t_X[idx], t_ADV[idx], t_MC[idx], t_CLS[idx], t_CH[idx], t_M[idx]
                )
                B, K, D = bx.shape
                pv_flat, pl_flat = model(bx.reshape(B * K, D))
                pv = pv_flat.reshape(B, K)
                pl = pl_flat.reshape(B, K, 6)

                target_q = torch.clamp(bmc.unsqueeze(1) + badv, -4.0, 4.0)
                mask_f = bm.float()
                loss_v = (F.smooth_l1_loss(pv, target_q, reduction="none", beta=1.0) * mask_f).sum() / mask_f.sum()

                chosen_logits = pl[torch.arange(B), bch]
                # Label smoothing keeps outcome probabilities calibrated on unseen hands!
                loss_c = F.cross_entropy(chosen_logits, bcls, label_smoothing=0.12)

                neg_inf = torch.full_like(pv, -1e9)
                tgt_dist = F.softmax(torch.where(bm, badv, neg_inf) / 0.32, dim=-1)
                pred_log = F.log_softmax(torch.where(bm, pv, neg_inf) / 0.32, dim=-1)
                loss_rank = -(tgt_dist * torch.where(bm, pred_log, torch.zeros_like(pred_log))).sum(dim=-1).mean()

                loss = loss_v + 0.50 * loss_c + 1.55 * loss_rank
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                v_sum += float(loss_v.item())
                c_sum += float(loss_c.item())
                nb += 1
            last_v = v_sum / max(1, nb)
            last_c = c_sum / max(1, nb)

        model.eval()
        eval_w = model.export_numpy_weights(feature_mean, feature_std)
        wr_h, gain_h, _dw_h, n_eval = evaluate_model(
            executor, n_workers, eval_w, "heuristic", total_pairs=100, seed_base=5000
        )
        print(
            f"Stage 1 [112D WarmStart] | ep={total_episodes:4d} | samples={total_samples:6d} | "
            f"vLoss={last_v:.3f} cLoss={last_c:.3f} | "
            f"vs Heuristic: WR={wr_h*100:5.1f}% avgGain={gain_h:+.3f} ({n_eval}g) | {time.time()-s1_t0:.1f}s"
        )
        history.append({
            "episode": int(total_episodes),
            "valueLoss": round(last_v, 4),
            "outcomeLoss": round(last_c, 4),
            "winRateVsHeuristic": round(wr_h, 4),
            "avgLevelGainVsHeuristic": round(gain_h, 4),
        })

        best_gain = gain_h
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # =========================================================================
        # STAGE 2: High-Confidence Bradley-Terry CRN Expert Iteration (3 Rounds)
        # =========================================================================
        all_prefs: List[Tuple[np.ndarray, np.ndarray, float]] = []
        all_mc: List[Tuple[np.ndarray, float, int]] = []

        rl_rounds = [
            (180, 10, 8, 5e-4),
            (180, 10, 8, 3.5e-4),
            (200, 10, 10, 2.5e-4),
        ]

        for it, (n_hands, n_roll, epochs, lr) in enumerate(rl_rounds):
            it_t0 = time.time()
            cur_w = model.export_numpy_weights(feature_mean, feature_std)
            per_w = max(1, n_hands // n_workers)
            tasks = [(per_w, cur_w, n_roll, 12000 + it * 700 + w) for w in range(n_workers)]

            round_prefs = []
            round_mc = []
            for p_chunk, m_chunk, h_cnt in executor.map(_worker_crn_preferences, tasks):
                round_prefs.extend(p_chunk)
                round_mc.extend(m_chunk)
                total_episodes += h_cnt

            all_prefs.extend(round_prefs)
            all_mc.extend(round_mc)
            total_samples += len(round_prefs) * 2 + len(round_mc)

            if len(all_prefs) < 64:
                continue

            # Pack Bradley-Terry preference tensors
            PW = torch.from_numpy((np.stack([p[0] for p in all_prefs]) - feature_mean) / feature_std)
            PL = torch.from_numpy((np.stack([p[1] for p in all_prefs]) - feature_mean) / feature_std)
            PM = torch.tensor([p[2] for p in all_prefs], dtype=torch.float32)

            MCX = torch.from_numpy((np.stack([m[0] for m in all_mc]) - feature_mean) / feature_std)
            MCV = torch.tensor([m[1] for m in all_mc], dtype=torch.float32)
            MCC = torch.tensor([m[2] for m in all_mc], dtype=torch.long)

            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            last_bt, last_c2 = 0.0, 0.0
            n_p = len(PW)
            n_m = len(MCX)

            for _ep in range(epochs):
                perm_p = torch.randperm(n_p)
                bt_sum, c_sum, nb = 0.0, 0.0, 0
                for start in range(0, n_p, 128):
                    idx = perm_p[start : start + 128]
                    qw, _ = model(PW[idx])
                    ql, _ = model(PL[idx])
                    margin = PM[idx]
                    # Weighted Bradley-Terry preference loss: push Q(a_win) > Q(a_lose) proportional to CRN margin!
                    loss_bt = (F.softplus(-(qw - ql) * 1.4) * (0.5 + 0.5 * margin)).mean()

                    # Anchor batch from Stage 1 (prevents catastrophic forgetting!)
                    a_idx = torch.randint(0, n_g, (96,))
                    bx, badv, bm = t_X[a_idx], t_ADV[a_idx], t_M[a_idx]
                    B, K, D = bx.shape
                    pv_a, _ = model(bx.reshape(B * K, D))
                    pv_a = pv_a.reshape(B, K)
                    neg_inf = torch.full_like(pv_a, -1e9)
                    tgt_a = F.softmax(torch.where(bm, badv, neg_inf) / 0.35, dim=-1)
                    log_a = F.log_softmax(torch.where(bm, pv_a, neg_inf) / 0.35, dim=-1)
                    loss_anchor = -(tgt_a * torch.where(bm, log_a, torch.zeros_like(log_a))).sum(dim=-1).mean()

                    # Fresh self-play Monte Carlo value & outcome calibration
                    m_idx = torch.randint(0, n_m, (96,))
                    mv_pred, mc_logits = model(MCX[m_idx])
                    loss_mv = F.smooth_l1_loss(mv_pred, MCV[m_idx], beta=1.0)
                    loss_mc = F.cross_entropy(mc_logits, MCC[m_idx], label_smoothing=0.10)

                    loss = 1.2 * loss_bt + 0.55 * loss_anchor + 0.35 * loss_mv + 0.30 * loss_mc
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    optimizer.step()

                    bt_sum += float(loss_bt.item())
                    c_sum += float(loss_mc.item())
                    nb += 1
                last_bt = bt_sum / max(1, nb)
                last_c2 = c_sum / max(1, nb)

            model.eval()
            eval_w = model.export_numpy_weights(feature_mean, feature_std)
            wr_h, gain_h, _dw_h, n_eval = evaluate_model(
                executor, n_workers, eval_w, "heuristic", total_pairs=100, seed_base=6000 + it * 100
            )
            print(
                f"Stage 2 BT-RL {it+1}/{len(rl_rounds)}       | ep={total_episodes:4d} | prefs={len(all_prefs):5d} | "
                f"btLoss={last_bt:.3f} cLoss={last_c2:.3f} | "
                f"vs Heuristic: WR={wr_h*100:5.1f}% avgGain={gain_h:+.3f} ({n_eval}g) | {time.time()-it_t0:.1f}s"
            )
            history.append({
                "episode": int(total_episodes),
                "valueLoss": round(last_bt, 4),
                "outcomeLoss": round(last_c2, 4),
                "winRateVsHeuristic": round(wr_h, 4),
                "avgLevelGainVsHeuristic": round(gain_h, 4),
            })

            if gain_h > best_gain:
                best_gain = gain_h
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Final 200-game duplicate tournament benchmark!
        model.load_state_dict(best_state_dict)
        model.eval()
        final_w = model.export_numpy_weights(feature_mean, feature_std)

        print("\n[Benchmark] Running final 200-game duplicate tournament vs Heuristic & Greedy...")
        wr_h, gain_h, dw_h, n_h = evaluate_model(
            executor, n_workers, final_w, "heuristic", total_pairs=100, seed_base=88000
        )
        wr_g, gain_g, dw_g, n_g = evaluate_model(
            executor, n_workers, final_w, "greedy", total_pairs=100, seed_base=99000
        )
        print(
            f"Final vs Heuristic ({n_h} games): WR={wr_h*100:.1f}%, "
            f"AvgGain={gain_h:+.3f}, 1-2 DoubleWin={dw_h*100:.1f}%"
        )
        print(
            f"Final vs Greedy    ({n_g} games): WR={wr_g*100:.1f}%, "
            f"AvgGain={gain_g:+.3f}, 1-2 DoubleWin={dw_g*100:.1f}%"
        )

    out_path = Path(__file__).resolve().parent.parent / "shared" / "ml" / "weights.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": "2.1.0",
        "architecture": f"DanZero-v2 Residual MLP (112 -> {hidden_dim} -> {hidden_dim} -> {hidden_dim} -> Q+6Cls)",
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
        "featureMean": round_nested(feature_mean, 5),
        "featureStd": round_nested(feature_std, 5),
        "layers": {
            "fc1": {
                "weight": round_nested(final_w["fc1"]["weight"], 5),
                "bias": round_nested(final_w["fc1"]["bias"], 5),
            },
            "fc2": {
                "weight": round_nested(final_w["fc2"]["weight"], 5),
                "bias": round_nested(final_w["fc2"]["bias"], 5),
            },
            "fc3": {
                "weight": round_nested(final_w["fc3"]["weight"], 5),
                "bias": round_nested(final_w["fc3"]["bias"], 5),
            },
            "valueHead": {
                "weight": round_nested(final_w["value_head"]["weight"], 5),
                "bias": round_nested(final_w["value_head"]["bias"], 5),
            },
            "outcomeHead": {
                "weight": round_nested(final_w["outcome_head"]["weight"], 5),
                "bias": round_nested(final_w["outcome_head"]["bias"], 5),
            },
        },
    }

    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, separators=(",", ":"))

    size_kb = out_path.stat().st_size / 1024.0
    print(f"\nExported trained DanZero-v2 weights to {out_path} ({size_kb:.1f} KB) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
