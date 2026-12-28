"""
1:1 Python port of shared/partition.ts and shared/ml/features.ts.
Produces bit-identical 224-dimensional Float32 feature vectors (DanZero-v6)
and 120-dimensional determinized-world Oracle state vectors to TypeScript!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from guandan_env import (
    BOMB_TIER,
    SEQ_WIN_2,
    SEQ_WIN_3,
    SEQ_WIN_5,
    SUITS,
    Card,
    Combo,
    PlayRecord,
    is_wild,
    level_order_value,
)

FEATURE_DIM = 224
ORACLE_DIM = 120

ORDINARY_TYPES = (
    "SINGLE",
    "PAIR",
    "TRIPLE",
    "FULL_HOUSE",
    "STRAIGHT",
    "TUBE",
    "PLATE",
)
ORDINARY_INDEX = {t: i for i, t in enumerate(ORDINARY_TYPES)}
SEQ_TYPES = ("STRAIGHT", "TUBE", "PLATE", "STRAIGHT_FLUSH")


@dataclass
class HandPartition:
    turns: int
    bombs: int
    control_count: float
    singles_count: int
    score: float
    strength: float
    bomb_power: float = 0.0
    max_bomb_tier: int = 0
    ord_counts: Tuple[int, int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0, 0)
    high_singles: int = 0
    high_pairs: int = 0
    tier3_bombs: int = 0
    low_ord_groups: int = 0
    group_sigs: Tuple[Tuple[str, int, int], ...] = ()
    seq_card_ids: Tuple[int, ...] = ()


@dataclass
class PassBeliefs:
    passed_single_rank: List[int]
    passed_pair_rank: List[int]
    likely_pair_2: List[bool]
    bombs_played: List[int]
    total_bombs_played: int
    no_bomb_signal: List[float]
    passed_triple_rank: List[int]
    passed_full_house_rank: List[int]
    passed_straight_rank: List[int]
    last_ord_type_idx: List[int]
    seized_lead_recent: List[bool]
    weak_early_pass: List[bool]
    latest_trick_number: int
    non_partner_passes: List[int]
    play_count: List[int]


def _passed_rank_for_type(beliefs: PassBeliefs, seat: int, combo_type: str) -> int:
    if combo_type == "SINGLE":
        return beliefs.passed_single_rank[seat]
    if combo_type == "PAIR":
        return beliefs.passed_pair_rank[seat]
    if combo_type == "TRIPLE":
        return beliefs.passed_triple_rank[seat]
    if combo_type == "FULL_HOUSE":
        return beliefs.passed_full_house_rank[seat]
    if combo_type == "STRAIGHT":
        return beliefs.passed_straight_rank[seat]
    return 16


def _count_boss_groups(
    part: HandPartition,
    higher_unseen_sum: Sequence[int],
    higher_pair_poss: Sequence[bool],
) -> int:
    boss = 0
    for g_type, g_pr, _g_len in part.group_sigs:
        if g_type not in ORDINARY_INDEX:
            boss += 1
        elif g_type == "SINGLE":
            if higher_unseen_sum[g_pr] == 0:
                boss += 1
        elif g_type == "PAIR":
            if not higher_pair_poss[g_pr]:
                boss += 1
        elif g_pr == 14:
            boss += 1
    return boss


def extract_pass_beliefs(
    history: Optional[Sequence[PlayRecord]],
    hand_counts: Tuple[int, int, int, int],
) -> PassBeliefs:
    passed_single = [16, 16, 16, 16]
    passed_pair = [16, 16, 16, 16]
    likely_pair_2 = [False, False, False, False]
    bombs_played = [0, 0, 0, 0]
    total_bombs_played = 0
    no_bomb_signal = [0.0, 0.0, 0.0, 0.0]
    passed_triple = [16, 16, 16, 16]
    passed_fh = [16, 16, 16, 16]
    passed_straight = [16, 16, 16, 16]
    last_ord_type_idx = [-1, -1, -1, -1]
    seized_lead_recent = [False, False, False, False]
    weak_early_pass = [False, False, False, False]
    latest_trick_number = 0
    non_partner_passes = [0, 0, 0, 0]
    play_count = [0, 0, 0, 0]

    if not history:
        return PassBeliefs(
            passed_single,
            passed_pair,
            likely_pair_2,
            bombs_played,
            total_bombs_played,
            no_bomb_signal,
            passed_triple,
            passed_fh,
            passed_straight,
            last_ord_type_idx,
            seized_lead_recent,
            weak_early_pass,
            latest_trick_number,
            non_partner_passes,
            play_count,
        )

    latest_trick_number = history[-1].trick_number
    recent_idx_start = max(0, len(history) - 14)
    weak_pass_count = [0, 0, 0, 0]

    active_combo: Optional[Combo] = None
    active_seat: Optional[int] = None
    active_trick = -1
    active_remaining_after = 27

    for i, rec in enumerate(history):
        if rec.trick_number != active_trick:
            active_combo = None
            active_seat = None
            active_trick = rec.trick_number
            active_remaining_after = 27
        is_recent = (i >= recent_idx_start) or (rec.trick_number >= latest_trick_number - 2)

        if rec.combo is not None:
            c = rec.combo
            play_count[rec.seat] += 1
            if c.bomb_tier > 0:
                bombs_played[rec.seat] += 1
                total_bombs_played += 1
                if is_recent or hand_counts[rec.seat] <= 7:
                    seized_lead_recent[rec.seat] = True
            else:
                idx = ORDINARY_INDEX.get(c.type, -1)
                if idx >= 0:
                    last_ord_type_idx[rec.seat] = idx
                if is_recent:
                    if (
                        c.primary_rank >= 13
                        or (len(c.cards) >= 5 and c.primary_rank >= 11)
                        or (rec.remaining_after <= 7 and (c.primary_rank >= 12 or len(c.cards) >= 3))
                    ):
                        seized_lead_recent[rec.seat] = True
            active_combo = c
            active_seat = rec.seat
            active_remaining_after = rec.remaining_after
        elif active_combo is not None and active_seat is not None:
            yielded_to_partner = (rec.seat % 2) == (active_seat % 2)
            if not yielded_to_partner:
                non_partner_passes[rec.seat] += 1
                if active_combo.bomb_tier > 0:
                    if (
                        active_combo.bomb_tier == 1
                        and active_combo.primary_rank <= 8
                        and (rec.remaining_after <= 12 or active_remaining_after <= 6)
                    ):
                        if 0.75 > no_bomb_signal[rec.seat]:
                            no_bomb_signal[rec.seat] = 0.75
                    elif active_combo.bomb_tier <= 2:
                        if 0.5 > no_bomb_signal[rec.seat]:
                            no_bomb_signal[rec.seat] = 0.5
                else:
                    if active_remaining_after <= 2:
                        if 0.875 > no_bomb_signal[rec.seat]:
                            no_bomb_signal[rec.seat] = 0.875
                    elif active_remaining_after <= 4:
                        if 0.5 > no_bomb_signal[rec.seat]:
                            no_bomb_signal[rec.seat] = 0.5

                    if (
                        active_combo.primary_rank <= 11
                        and rec.remaining_after >= 14
                        and hand_counts[rec.seat] >= 14
                    ):
                        weak_pass_count[rec.seat] += 1

                    if active_combo.type == "SINGLE":
                        if active_combo.primary_rank < passed_single[rec.seat]:
                            passed_single[rec.seat] = active_combo.primary_rank
                        if hand_counts[rec.seat] == 2 and rec.remaining_after == 2:
                            likely_pair_2[rec.seat] = True
                    elif active_combo.type == "PAIR":
                        if active_combo.primary_rank < passed_pair[rec.seat]:
                            passed_pair[rec.seat] = active_combo.primary_rank
                    elif active_combo.type == "TRIPLE":
                        if active_combo.primary_rank < passed_triple[rec.seat]:
                            passed_triple[rec.seat] = active_combo.primary_rank
                    elif active_combo.type == "FULL_HOUSE":
                        if active_combo.primary_rank < passed_fh[rec.seat]:
                            passed_fh[rec.seat] = active_combo.primary_rank
                    elif active_combo.type == "STRAIGHT":
                        if active_combo.primary_rank < passed_straight[rec.seat]:
                            passed_straight[rec.seat] = active_combo.primary_rank

    for s in range(4):
        weak_early_pass[s] = (
            weak_pass_count[s] >= 1 and hand_counts[s] >= 14 and (not seized_lead_recent[s])
        )

    return PassBeliefs(
        passed_single,
        passed_pair,
        likely_pair_2,
        bombs_played,
        total_bombs_played,
        no_bomb_signal,
        passed_triple,
        passed_fh,
        passed_straight,
        last_ord_type_idx,
        seized_lead_recent,
        weak_early_pass,
        latest_trick_number,
        non_partner_passes,
        play_count,
    )


def _compute_suit_sf_stats(cards: Sequence[Card], level: int) -> Tuple[int, int, int]:
    suit_cnt = {"S": 0, "H": 0, "D": 0, "C": 0}
    has_rank = {"S": set(), "H": set(), "D": set(), "C": set()}
    for c in cards:
        r = c[1]
        if r > 14 or (c[2] == "H" and r == level):
            continue
        s = c[2]
        if s in suit_cnt:
            suit_cnt[s] += 1
            has_rank[s].add(r)

    max_suit = max(suit_cnt.values())
    near_sf4 = 0
    exact_sf5 = 0
    for s in SUITS:
        if suit_cnt[s] < 4:
            continue
        hr = has_rank[s]
        for ranks, _top_r in SEQ_WIN_5:
            present = sum(1 for r in ranks if r in hr)
            if present == 5:
                exact_sf5 += 1
            elif present == 4:
                near_sf4 += 1
    return max_suit, near_sf4, exact_sf5


def _group_by_rank(cards: List[Card]) -> Dict[int, List[Card]]:
    out: Dict[int, List[Card]] = {}
    for c in cards:
        out.setdefault(c[1], []).append(c)
    return out


def _score_partition(groups: List[Combo]) -> HandPartition:
    turns = len(groups)
    bombs = 0
    bomb_power = 0.0
    tier_bomb_power = 0.0
    max_bomb_tier = 0
    control_count = 0.0
    singles_count = 0
    ord_counts = [0, 0, 0, 0, 0, 0, 0]
    high_singles = 0
    high_pairs = 0
    tier3_bombs = 0
    low_ord_groups = 0
    group_sigs: List[Tuple[str, int, int]] = []
    seq_ids: List[int] = []

    for g in groups:
        group_sigs.append((g.type, g.primary_rank, len(g.cards)))
        if g.type in SEQ_TYPES:
            for c in g.cards:
                seq_ids.append(c[0])
        if g.bomb_tier > 0:
            bombs += 1
            bomb_power += 2.2 + g.bomb_tier * 0.65
            tier_bomb_power += 1.0 + 0.625 * (g.bomb_tier - 1)
            if g.bomb_tier > max_bomb_tier:
                max_bomb_tier = g.bomb_tier
            if g.bomb_tier >= 3:
                tier3_bombs += 1
            control_count += 1.0
        else:
            oi = ORDINARY_INDEX.get(g.type, -1)
            if oi >= 0:
                ord_counts[oi] += 1
            if g.primary_rank <= 9:
                low_ord_groups += 1
            if g.type == "SINGLE":
                if g.primary_rank >= 13:
                    high_singles += 1
                if g.primary_rank >= 14:
                    control_count += 1.0
                elif g.primary_rank == 13:
                    control_count += 0.5
                if g.primary_rank <= 10:
                    singles_count += 1
            elif g.type == "PAIR":
                if g.primary_rank >= 13:
                    high_pairs += 1
                if g.primary_rank >= 14:
                    control_count += 1.0
                elif g.primary_rank == 13:
                    control_count += 0.5
            elif g.type in ("TRIPLE", "FULL_HOUSE"):
                if g.primary_rank >= 13:
                    control_count += 1.0
            elif g.type in ("STRAIGHT", "TUBE", "PLATE"):
                if g.primary_rank >= 13:
                    control_count += 0.7

    score = 12.0 - turns * 1.15 + bomb_power + control_count * 0.85 - singles_count * 0.45
    strength = 1.0 / (1.0 + math.exp(-(score - 2.5) / 3.5))
    return HandPartition(
        turns=turns,
        bombs=bombs,
        control_count=round(control_count * 10.0) / 10.0,
        singles_count=singles_count,
        score=round(score * 1000.0) / 1000.0,
        strength=round(strength * 10000.0) / 10000.0,
        bomb_power=tier_bomb_power,
        max_bomb_tier=max_bomb_tier,
        ord_counts=tuple(ord_counts),  # type: ignore[arg-type]
        high_singles=high_singles,
        high_pairs=high_pairs,
        tier3_bombs=tier3_bombs,
        low_ord_groups=low_ord_groups,
        group_sigs=tuple(group_sigs),
        seq_card_ids=tuple(seq_ids),
    )


def _decompose_strategy(
    init_naturals: List[Card],
    init_wilds: List[Card],
    level: int,
    mode: str,
) -> HandPartition:
    rem = list(init_naturals)
    rem_wilds = list(init_wilds)
    groups: List[Combo] = []

    def remove_cards(used: List[Card]) -> None:
        nonlocal rem, rem_wilds
        ids = {c[0] for c in used}
        rem = [c for c in rem if c[0] not in ids]
        if rem_wilds:
            rem_wilds = [c for c in rem_wilds if c[0] not in ids]

    # 1. Four-Joker Bomb
    if len(rem) >= 4:
        bjs = [c for c in rem if c[1] == 15]
        rjs = [c for c in rem if c[1] == 16]
        if len(bjs) == 2 and len(rjs) == 2:
            cards = bjs + rjs
            groups.append(Combo("FOUR_JOKERS", tuple(cards), 16, 16, 9))
            remove_cards(cards)

    def extract_sfs(allow_wild: bool) -> None:
        found = True
        while found:
            need = 4 if (allow_wild and rem_wilds) else 5
            if len(rem) < need:
                return
            found = False
            by_suit: Dict[str, Dict[int, Card]] = {}
            for c in rem:
                r = c[1]
                if r <= 14:
                    s = c[2]
                    sm = by_suit.get(s)
                    if sm is None:
                        by_suit[s] = {r: c}
                    elif r not in sm:
                        sm[r] = c
            for suit in SUITS:
                smap = by_suit.get(suit)
                if smap is None or len(smap) < need:
                    continue
                for ranks, top_r in reversed(SEQ_WIN_5):
                    picked: List[Card] = []
                    miss = 0
                    for r in ranks:
                        c0 = smap.get(r)
                        if c0 is not None:
                            picked.append(c0)
                        else:
                            miss += 1
                            if miss > 1 or (miss == 1 and (not allow_wild or not rem_wilds)):
                                break
                    if miss == 0 or (allow_wild and miss == 1 and rem_wilds):
                        all_c = picked + rem_wilds[:miss]
                        groups.append(Combo("STRAIGHT_FLUSH", tuple(all_c), top_r, top_r, 3, None, suit))
                        remove_cards(all_c)
                        found = True
                        break
                if found:
                    break

    def extract_natural_bombs() -> None:
        if len(rem) < 4:
            return
        by_r = _group_by_rank(rem)
        ranks = [r for r, lst in by_r.items() if r <= 14 and len(lst) >= 4]
        if not ranks:
            return
        ranks.sort(key=lambda r: -level_order_value(r, level))
        for r in ranks:
            lst = by_r[r]
            sz = min(len(lst), 10)
            cards = lst[:sz]
            bt = f"BOMB_{sz}"
            groups.append(Combo(bt, tuple(cards), level_order_value(r, level), r, BOMB_TIER[bt]))
            remove_cards(cards)

    if mode == "sf_first":
        extract_sfs(True)
        extract_natural_bombs()
    elif mode == "wild_bomb_boost":
        extract_sfs(False)
        if rem_wilds and len(rem) >= 3:
            by_r = _group_by_rank(rem)
            cands = [(r, arr) for r, arr in by_r.items() if r <= 14 and len(arr) >= 3]
            if cands:
                cands.sort(key=lambda x: (-len(x[1]), -level_order_value(x[0], level)))
                for r, arr in cands:
                    if rem_wilds and len(arr) + len(rem_wilds) <= 10:
                        use_w = 1 if len(arr) == 3 else len(rem_wilds)
                        cards = arr + rem_wilds[:use_w]
                        sz = len(cards)
                        if sz >= 4:
                            bt = f"BOMB_{sz}"
                            groups.append(Combo(bt, tuple(cards), level_order_value(r, level), r, BOMB_TIER[bt]))
                            remove_cards(cards)
        extract_natural_bombs()
        extract_sfs(True)
    else:
        extract_natural_bombs()
        extract_sfs(True)

    by_r = _group_by_rank(rem)

    # 3. Plates
    if len(rem) >= 6:
        while sum(1 for arr in by_r.values() if len(arr) == 3) >= 2:
            found = False
            for (r1, r2), top_r in SEQ_WIN_2:
                a1 = by_r.get(r1)
                a2 = by_r.get(r2)
                if a1 is not None and len(a1) == 3 and a2 is not None and len(a2) == 3:
                    cards = a1 + a2
                    groups.append(Combo("PLATE", tuple(cards), top_r, top_r, 0))
                    remove_cards(cards)
                    by_r = _group_by_rank(rem)
                    found = True
                    break
            if not found:
                break

    # 4. Tubes
    if len(rem) >= 6:
        while sum(1 for arr in by_r.values() if len(arr) == 2) >= 3:
            found = False
            for (r1, r2, r3), top_r in SEQ_WIN_3:
                a1 = by_r.get(r1)
                a2 = by_r.get(r2)
                a3 = by_r.get(r3)
                if (
                    a1 is not None
                    and len(a1) == 2
                    and a2 is not None
                    and len(a2) == 2
                    and a3 is not None
                    and len(a3) == 2
                ):
                    cards = a1 + a2 + a3
                    groups.append(Combo("TUBE", tuple(cards), top_r, top_r, 0))
                    remove_cards(cards)
                    by_r = _group_by_rank(rem)
                    found = True
                    break
            if not found:
                break

    # 5. Straights
    while len(rem) >= 5 and len(by_r) >= 5:
        best_win = None
        best_sc = -1e9
        for ranks, top_r in SEQ_WIN_5:
            ok = True
            sc = 0.0
            for r in ranks:
                arr = by_r.get(r)
                if arr is None:
                    ok = False
                    break
                cnt = len(arr)
                if cnt == 1:
                    sc += 3.0
                elif cnt == 2:
                    sc += 0.5
                else:
                    sc -= 2.0
            if ok and sc >= 4.0 and sc > best_sc:
                best_sc = sc
                best_win = (ranks, top_r)
        if best_win is None:
            break
        ranks, top_r = best_win
        cards = [by_r[r][0] for r in ranks]
        s0 = cards[0][2]
        is_sf = all(c[2] == s0 for c in cards)
        groups.append(
            Combo(
                "STRAIGHT_FLUSH" if is_sf else "STRAIGHT",
                tuple(cards),
                top_r,
                top_r,
                3 if is_sf else 0,
                None,
                s0 if is_sf else None,
            )
        )
        remove_cards(cards)
        by_r = _group_by_rank(rem)

    # 6. Remaining wilds upgrade triples to 4-bombs
    if rem_wilds:
        trips = [(r, arr) for r, arr in by_r.items() if r <= 14 and len(arr) == 3]
        if trips:
            trips.sort(key=lambda x: -level_order_value(x[0], level))
            for r, arr in trips:
                if not rem_wilds:
                    break
                cards = arr + [rem_wilds[0]]
                groups.append(Combo("BOMB_4", tuple(cards), level_order_value(r, level), r, 1))
                remove_cards(cards)
            by_r = _group_by_rank(rem)

    # 7. Triples + Pairs -> Full Houses, leftover pairs & singles
    triples: List[int] = []
    pairs: List[int] = []
    singles: List[int] = []
    for r, arr in by_r.items():
        la = len(arr)
        if la == 3 and r <= 14:
            triples.append(r)
        elif la == 2:
            pairs.append(r)
        elif la == 1:
            singles.append(r)
        elif la >= 4 and r <= 14:
            sz = min(la, 10)
            bt = f"BOMB_{sz}"
            groups.append(Combo(bt, tuple(arr[:sz]), level_order_value(r, level), r, BOMB_TIER[bt]))

    if len(rem_wilds) == 2:
        groups.append(Combo("PAIR", tuple(rem_wilds), level_order_value(level, level), level, 0))
        rem_wilds = []
    elif len(rem_wilds) == 1:
        nj = [r for r in singles if r <= 14]
        if nj:
            nj.sort(key=lambda r: -level_order_value(r, level))
        if nj and level_order_value(nj[0], level) >= 11:
            r = nj[0]
            singles.remove(r)
            groups.append(Combo("PAIR", (by_r[r][0], rem_wilds[0]), level_order_value(r, level), r, 0))
        else:
            groups.append(Combo("SINGLE", (rem_wilds[0],), level_order_value(level, level), level, 0))
        rem_wilds = []

    if len(triples) > 1:
        triples.sort(key=lambda r: -level_order_value(r, level))
    if len(pairs) > 1:
        pairs.sort(key=lambda r: level_order_value(r, level))

    used_pairs = set()
    for tr in triples:
        att = next((pr for pr in pairs if pr not in used_pairs and level_order_value(pr, level) <= 12), None)
        if att is not None:
            used_pairs.add(att)
            cards = by_r[tr] + by_r[att]
            groups.append(Combo("FULL_HOUSE", tuple(cards), level_order_value(tr, level), tr, 0, att))
        else:
            groups.append(Combo("TRIPLE", tuple(by_r[tr]), level_order_value(tr, level), tr, 0))

    for pr in pairs:
        if pr in used_pairs:
            continue
        groups.append(Combo("PAIR", tuple(by_r[pr]), level_order_value(pr, level), pr, 0))

    if len(singles) > 1:
        singles.sort(key=lambda r: -level_order_value(r, level))
    for sr in singles:
        groups.append(Combo("SINGLE", tuple(by_r[sr]), level_order_value(sr, level), sr, 0))

    return _score_partition(groups)


def partition_hand(hand: List[Card], level: int) -> HandPartition:
    if not hand:
        return HandPartition(0, 0, 0.0, 0, 10.0, 1.0, 0.0, 0)
    wilds: List[Card] = []
    naturals: List[Card] = []
    rank_cnts: Dict[int, int] = {}
    suit_ranks: Dict[str, set] = {}
    for c in hand:
        if c[2] == "H" and c[1] == level:
            wilds.append(c)
        else:
            naturals.append(c)
            r = c[1]
            if r <= 14:
                rank_cnts[r] = rank_cnts.get(r, 0) + 1
                sr = suit_ranks.get(c[2])
                if sr is None:
                    suit_ranks[c[2]] = {r}
                else:
                    sr.add(r)

    p_bombs = _decompose_strategy(naturals, wilds, level, "bombs_first")
    best = p_bombs

    # sf_first can only differ from bombs_first if there is BOTH a 4+ natural rank AND a potential SF suit
    has_nat_bomb = any(cnt >= 4 for cnt in rank_cnts.values())
    if has_nat_bomb:
        sf_need = 4 if wilds else 5
        if any(len(sr) >= sf_need for sr in suit_ranks.values()):
            p_sf = _decompose_strategy(naturals, wilds, level, "sf_first")
            if p_sf.score > best.score:
                best = p_sf

    if wilds:
        p_wb = _decompose_strategy(naturals, wilds, level, "wild_bomb_boost")
        if p_wb.score > best.score:
            best = p_wb

    return best


def extract_state_action_features(
    seat: int,
    hand: List[Card],
    level: int,
    hand_counts: Tuple[int, int, int, int],
    last_combo: Optional[Combo],
    last_combo_seat: Optional[int],
    played_cards: List[Card],
    finish_order: List[int],
    action: Optional[Combo],
    before_partition: Optional[HandPartition] = None,
    history: Optional[Sequence[PlayRecord]] = None,
    pass_beliefs: Optional[PassBeliefs] = None,
) -> np.ndarray:
    f = np.zeros(FEATURE_DIM, dtype=np.float32)

    # Block A (0..14)
    my_counts = [0] * 15
    wilds_in_hand = 0
    for c in hand:
        lv = level_order_value(c[1], level)
        my_counts[lv - 2] += 1
        if is_wild(c, level):
            wilds_in_hand += 1
    for i in range(15):
        f[i] = my_counts[i] / 8.0

    # Block B (15..29)
    unseen = [8] * 13 + [2, 2]
    for i in range(15):
        unseen[i] -= my_counts[i]
    for c in played_cards:
        lv = level_order_value(c[1], level)
        unseen[lv - 2] = max(0, unseen[lv - 2] - 1)
    for i in range(15):
        f[15 + i] = unseen[i] / 8.0

    # Block C (30..45)
    p_seat = (seat + 2) % 4
    r_opp = (seat + 1) % 4
    l_opp = (seat + 3) % 4
    my_cnt = len(hand)
    p_cnt = hand_counts[p_seat]
    r_cnt = hand_counts[r_opp]
    l_cnt = hand_counts[l_opp]

    is_leading = last_combo is None
    last_by_p = (not is_leading) and (last_combo_seat == p_seat)
    last_by_r = (not is_leading) and (last_combo_seat == r_opp)
    last_by_l = (not is_leading) and (last_combo_seat == l_opp)
    active_opps = [c for c in (r_cnt, l_cnt) if c > 0]
    min_opp = min(active_opps) if active_opps else 27

    f[30] = my_cnt / 27.0
    f[31] = p_cnt / 27.0
    f[32] = r_cnt / 27.0
    f[33] = l_cnt / 27.0
    f[34] = 1.0 if p_cnt == 0 else 0.0
    f[35] = 1.0 if r_cnt == 0 else 0.0
    f[36] = 1.0 if l_cnt == 0 else 0.0
    f[37] = 1.0 if is_leading else 0.0
    f[38] = 1.0 if last_by_p else 0.0
    f[39] = 1.0 if last_by_r else 0.0
    f[40] = 1.0 if last_by_l else 0.0
    f[41] = wilds_in_hand / 2.0
    f[42] = (level - 2) / 12.0
    f[43] = 1.0 if min_opp <= 5 else 0.0
    f[44] = 1.0 if 0 < p_cnt <= 5 else 0.0
    f[45] = min_opp / 27.0

    # Block D (46..55)
    if last_combo is not None:
        t_idx = ORDINARY_INDEX.get(last_combo.type, -1)
        if t_idx >= 0:
            f[46 + t_idx] = 1.0
        f[53] = 1.0 if last_combo.bomb_tier > 0 else 0.0
        f[54] = last_combo.bomb_tier / 9.0
        f[55] = last_combo.primary_rank / 16.0

    # Block E (56..73)
    before = before_partition if before_partition is not None else partition_hand(hand, level)
    action_ord_idx = -1
    wilds_used = 0
    used_rj = 0
    used_bj = 0
    used_lv = 0
    used_a = 0
    if action is None:
        f[56] = 1.0
        after = before
        rem_hand = hand
    else:
        action_ord_idx = ORDINARY_INDEX.get(action.type, -1)
        if action_ord_idx >= 0:
            f[57 + action_ord_idx] = 1.0
        f[64] = 1.0 if action.bomb_tier > 0 else 0.0
        f[65] = action.bomb_tier / 9.0
        f[66] = action.primary_rank / 16.0
        f[67] = len(action.cards) / 10.0

        uses_high = 0
        breaks_bomb = 0
        used_ids = set()
        for c in action.cards:
            used_ids.add(c[0])
            if is_wild(c, level):
                wilds_used += 1
            lv = level_order_value(c[1], level)
            if lv == 16:
                used_rj += 1
            elif lv == 15:
                used_bj += 1
            elif lv == 14:
                used_lv += 1
            elif lv == 13:
                used_a += 1
            if lv >= 14:
                uses_high = 1
            if action.bomb_tier == 0 and not is_wild(c, level) and my_counts[lv - 2] >= 4:
                breaks_bomb = 1

        empties = 1.0 if len(action.cards) == my_cnt else 0.0
        f[68] = wilds_used / 2.0
        f[69] = empties
        f[70] = float(breaks_bomb)
        f[71] = float(uses_high)
        f[72] = level_order_value(action.secondary_rank, level) / 16.0 if action.secondary_rank else 0.0

        is_top = 0.0
        if action.type == "FOUR_JOKERS":
            is_top = 1.0
        elif action.type == "SINGLE":
            if sum(unseen[lv - 2] for lv in range(action.primary_rank + 1, 17)) == 0:
                is_top = 1.0
        elif action.type == "PAIR":
            if not any(unseen[lv - 2] >= 2 for lv in range(action.primary_rank + 1, 17)):
                is_top = 1.0
        elif action.type in ("TRIPLE", "FULL_HOUSE", "STRAIGHT", "TUBE", "PLATE"):
            if action.primary_rank == 14:
                is_top = 1.0
        f[73] = is_top

        rem_hand = [c for c in hand if c[0] not in used_ids]
        after = partition_hand(rem_hand, level)

    # Block F (74..87)
    f[74] = before.turns / 15.0
    f[75] = after.turns / 15.0
    f[76] = (before.turns - after.turns) / 4.0
    f[77] = before.bombs / 4.0
    f[78] = after.bombs / 4.0
    f[79] = (after.bombs - before.bombs) / 2.0
    f[80] = before.control_count / 8.0
    f[81] = after.control_count / 8.0
    f[82] = before.singles_count / 10.0
    f[83] = after.singles_count / 10.0
    f[84] = (before.singles_count - after.singles_count) / 4.0
    f[85] = before.strength
    f[86] = after.strength
    f[87] = after.strength - before.strength

    # Block G (88..95)
    is_pass = action is None
    f[88] = 1.0 if (is_pass and last_by_p) else 0.0
    f[89] = 1.0 if ((not is_pass) and last_by_p) else 0.0
    f[90] = 1.0 if ((not is_pass) and action.bomb_tier > 0 and (not last_by_p) and min_opp <= 6) else 0.0
    f[91] = 1.0 if ((not is_pass) and action.bomb_tier > 0 and last_by_p) else 0.0
    if (not is_pass) and (last_combo is not None) and action.bomb_tier == 0 and last_combo.bomb_tier == 0:
        f[92] = max(0, action.primary_rank - last_combo.primary_rank) / 14.0
    if (
        (not is_pass)
        and is_leading
        and 0 < p_cnt <= 3
        and len(action.cards) <= p_cnt
        and action.primary_rank <= 9
    ):
        f[93] = 1.0
    empties_bool = (not is_pass) and (len(action.cards) == my_cnt)
    f[94] = 1.0 if (empties_bool and len(finish_order) == 0) else 0.0
    f[95] = 1.0 if (empties_bool and len(finish_order) == 1 and finish_order[0] == p_seat) else 0.0

    # Block H (96..111): DanZero-v2 Card-Counting, Bomb Threat & Endgame Precision
    unseen_four_threats = sum(1 for i in range(13) if unseen[i] >= 4)
    f[96] = unseen[14] / 2.0
    f[97] = unseen[13] / 2.0
    f[98] = unseen[12] / 8.0
    f[99] = unseen_four_threats / 6.0
    f[100] = len(played_cards) / 108.0
    f[101] = 1.0 if (p_cnt > 0 and p_cnt < my_cnt) else 0.0
    f[102] = 1.0 if (my_cnt <= 8 and (p_cnt == 0 or my_cnt <= p_cnt)) else 0.0
    f[103] = 1.0 if ((not is_pass) and action.bomb_tier > 0 and my_cnt >= 14 and min_opp >= 10) else 0.0
    f[104] = 1.0 if ((not is_pass) and is_leading and len(action.cards) >= 5 and action.bomb_tier == 0) else 0.0
    f[105] = 1.0 if ((not is_pass) and after.turns == 1) else 0.0
    f[106] = 1.0 if ((not is_pass) and after.turns == 1 and (after.bombs >= 1 or after.control_count >= 1)) else 0.0
    f[107] = 1.0 if ((not is_pass) and last_by_p and last_combo is not None and last_combo.primary_rank >= 13) else 0.0
    f[108] = 1.0 if ((not is_pass) and (not last_by_p) and min_opp <= 4) else 0.0
    f[109] = 1.0 if (is_pass and (not last_by_p) and min_opp <= 3) else 0.0
    f[110] = 1.0 if ((not is_pass) and is_leading and action.bomb_tier == 0 and action.primary_rank == 14 and my_cnt <= 6) else 0.0
    f[111] = 1.0 if ((not is_pass) and after.turns <= 2 and after.control_count >= 1) else 0.0

    # Block I (112..127): DanZero-v3 Bomb-Tier Power, Seat-Order Blocking & Pass-History Beliefs
    f[112] = before.bomb_power / 8.0
    f[113] = after.bomb_power / 8.0
    f[114] = before.max_bomb_tier / 9.0
    f[115] = after.max_bomb_tier / 9.0
    f[116] = 1.0 if ((not is_pass) and action.bomb_tier == 0 and after.bomb_power < before.bomb_power - 1e-4) else 0.0

    right_opp_lead_danger = False
    safe_partner_feed = False
    blocking_lead = False
    if (not is_pass) and is_leading and action.bomb_tier == 0:
        a_len = len(action.cards)
        if not empties_bool:
            if r_cnt == 1 and action.type == "SINGLE" and action.primary_rank <= 13:
                right_opp_lead_danger = True
            elif r_cnt == 2 and action.type == "PAIR" and action.primary_rank <= 12:
                right_opp_lead_danger = True
            elif r_cnt == 3 and action.type == "TRIPLE" and action.primary_rank <= 11:
                right_opp_lead_danger = True
            elif r_cnt == 5 and a_len == 5 and action.primary_rank <= 10:
                right_opp_lead_danger = True

            if r_cnt == 1 and (a_len >= 2 or action.primary_rank >= 14):
                blocking_lead = True
            elif r_cnt == 2 and (a_len >= 3 or action.type == "SINGLE"):
                blocking_lead = True
            elif r_cnt == 3 and (a_len >= 4 or (action.type != "TRIPLE" and action.primary_rank >= 12)):
                blocking_lead = True
            elif r_cnt == 4 and a_len >= 5:
                blocking_lead = True
            elif r_cnt == 5 and (a_len >= 6 or (a_len != 5 and action.primary_rank >= 10)):
                blocking_lead = True

        right_opp_threatens = r_cnt > 0 and ((a_len == 1 and r_cnt <= 2) or r_cnt == a_len)
        if 0 < p_cnt <= 3 and a_len == p_cnt and action.primary_rank <= 10 and (not right_opp_threatens):
            safe_partner_feed = True

    f[117] = 1.0 if right_opp_lead_danger else 0.0
    f[118] = 1.0 if safe_partner_feed else 0.0
    f[119] = 1.0 if blocking_lead else 0.0

    beliefs = pass_beliefs if pass_beliefs is not None else extract_pass_beliefs(history, hand_counts)
    f[120] = beliefs.passed_single_rank[r_opp] / 16.0
    f[121] = beliefs.passed_single_rank[l_opp] / 16.0
    f[122] = beliefs.passed_single_rank[p_seat] / 16.0
    f[123] = beliefs.passed_pair_rank[r_opp] / 16.0
    f[124] = beliefs.passed_pair_rank[l_opp] / 16.0
    f[125] = 1.0 if beliefs.likely_pair_2[r_opp] else 0.0
    f[126] = 1.0 if beliefs.likely_pair_2[l_opp] else 0.0
    f[127] = 1.0 if beliefs.likely_pair_2[p_seat] else 0.0

    # Block J (128..191): DanZero-v5 Combo Inventory, Suit/SF Synergy, Full History & 2v2 Race
    f[128] = before.ord_counts[0] / 8.0
    f[129] = before.ord_counts[1] / 6.0
    f[130] = before.ord_counts[2] / 4.0
    f[131] = before.ord_counts[3] / 4.0
    f[132] = before.ord_counts[4] / 3.0
    f[133] = before.ord_counts[5] / 3.0
    f[134] = before.ord_counts[6] / 3.0

    f[135] = after.ord_counts[0] / 8.0
    f[136] = after.ord_counts[1] / 6.0
    f[137] = after.ord_counts[2] / 4.0
    f[138] = after.ord_counts[3] / 4.0
    f[139] = after.ord_counts[4] / 3.0
    f[140] = after.ord_counts[5] / 3.0
    f[141] = after.ord_counts[6] / 3.0

    f[142] = before.high_singles / 6.0
    f[143] = after.high_singles / 6.0
    f[144] = before.high_pairs / 4.0
    f[145] = after.high_pairs / 4.0
    f[146] = before.tier3_bombs / 3.0
    f[147] = after.tier3_bombs / 3.0

    b_max_suit, b_near_sf4, b_exact_sf5 = _compute_suit_sf_stats(hand, level)
    if is_pass:
        a_near_sf4 = b_near_sf4
    else:
        _, a_near_sf4, _ = _compute_suit_sf_stats(rem_hand, level)

    f[148] = b_max_suit / 10.0
    f[149] = min(b_near_sf4, 6) / 3.0
    f[150] = min(a_near_sf4, 6) / 3.0
    f[151] = (
        1.0
        if ((not is_pass) and action.bomb_tier == 0 and a_near_sf4 < b_near_sf4 and (wilds_in_hand > 0 or my_cnt >= 10))
        else 0.0
    )
    f[152] = min(b_exact_sf5, 4) / 2.0

    exact_group_match = False
    seq_cards_broken = 0
    if not is_pass:
        act_sig = (action.type, action.primary_rank, len(action.cards))
        exact_group_match = act_sig in before.group_sigs
        if (not exact_group_match) and action.bomb_tier == 0 and before.seq_card_ids:
            seq_set = set(before.seq_card_ids)
            seq_cards_broken = sum(1 for c in action.cards if c[0] in seq_set)
    f[153] = min(seq_cards_broken, 5) / 5.0
    f[154] = 1.0 if exact_group_match else 0.0
    f[155] = after.low_ord_groups / 8.0

    f[156] = min(beliefs.bombs_played[r_opp], 3) / 3.0
    f[157] = min(beliefs.bombs_played[l_opp], 3) / 3.0
    f[158] = min(beliefs.bombs_played[p_seat], 3) / 3.0
    f[159] = min(beliefs.total_bombs_played, 6) / 6.0
    f[160] = beliefs.no_bomb_signal[r_opp]
    f[161] = beliefs.no_bomb_signal[l_opp]
    f[162] = beliefs.no_bomb_signal[p_seat]
    f[163] = beliefs.passed_triple_rank[r_opp] / 16.0
    f[164] = beliefs.passed_full_house_rank[r_opp] / 16.0
    f[165] = beliefs.passed_straight_rank[r_opp] / 16.0
    f[166] = beliefs.passed_triple_rank[l_opp] / 16.0
    f[167] = beliefs.passed_full_house_rank[l_opp] / 16.0
    f[168] = beliefs.passed_straight_rank[l_opp] / 16.0

    p_last_type = beliefs.last_ord_type_idx[p_seat]
    if 0 <= p_last_type < 7:
        f[169 + p_last_type] = 1.0
    f[176] = (
        1.0
        if (
            (not is_pass)
            and is_leading
            and action.bomb_tier == 0
            and p_last_type >= 0
            and action_ord_idx == p_last_type
            and 0 < p_cnt <= 8
            and action.primary_rank <= 10
        )
        else 0.0
    )
    f[177] = 1.0 if (0 < p_cnt <= 7 and beliefs.seized_lead_recent[p_seat]) else 0.0
    f[178] = 1.0 if beliefs.weak_early_pass[p_seat] else 0.0
    r_last_type = beliefs.last_ord_type_idx[r_opp]
    f[179] = (
        1.0
        if (
            (not is_pass)
            and is_leading
            and action.bomb_tier == 0
            and r_last_type >= 0
            and action_ord_idx == r_last_type
            and action.primary_rank <= 11
            and 0 < r_cnt <= 10
        )
        else 0.0
    )

    f[180] = 1.0 if (last_by_p and p_cnt == 0) else 0.0
    f[181] = max(0, 108 - len(played_cards) - my_cnt) / 81.0
    f[182] = min(beliefs.latest_trick_number, 25) / 25.0
    f[183] = 1.0 if (len(finish_order) >= 1 and finish_order[0] == p_seat) else 0.0
    f[184] = 1.0 if (len(finish_order) >= 1 and (finish_order[0] % 2) != (seat % 2)) else 0.0
    rel_turns = ((min_opp / 3.0) - after.turns) / 8.0
    f[185] = 1.5 if rel_turns > 1.5 else (-1.5 if rel_turns < -1.5 else rel_turns)
    f[186] = (min_opp - p_cnt) / 27.0 if p_cnt > 0 else 0.5
    max_opp_cnt = r_cnt if r_cnt > l_cnt else l_cnt
    f[187] = 1.0 if ((not is_pass) and f[73] > 0.5 and (max_opp_cnt < 4 or unseen_four_threats == 0)) else 0.0
    f[188] = 1.0 if (0 < l_cnt <= 3 and (p_cnt == 0 or p_cnt >= 6)) else 0.0
    f[189] = (
        1.0
        if ((not is_pass) and (not is_leading) and last_by_l and action.bomb_tier == 0 and r_cnt > 0 and r_cnt == len(action.cards))
        else 0.0
    )
    ctrl_ratio = after.control_count / (after.turns if after.turns > 1 else 1.0)
    f[190] = (2.0 if ctrl_ratio > 2.0 else ctrl_ratio) / 2.0
    f[191] = 1.0 if ((not is_pass) and action.bomb_tier == 0 and len(action.cards) >= 2 and after.turns < before.turns) else 0.0

    # Block K (192..223): DanZero-v6 Control-Card Retention, Regrouping Quality, Partner Void/Tempo & 2v2 Race Differentials
    higher_unseen_sum = [0] * 17
    higher_pair_poss = [False] * 17
    h_acc = 0
    h_pair = False
    for lv in range(16, 1, -1):
        higher_unseen_sum[lv] = h_acc
        higher_pair_poss[lv] = h_pair
        u = unseen[lv - 2]
        h_acc += u
        if u >= 2:
            h_pair = True

    before_boss = _count_boss_groups(before, higher_unseen_sum, higher_pair_poss)
    after_boss = before_boss if is_pass else _count_boss_groups(after, higher_unseen_sum, higher_pair_poss)

    f[192] = (my_counts[14] - used_rj) / 2.0
    f[193] = (my_counts[13] - used_bj) / 2.0
    f[194] = (my_counts[12] - used_lv) / 8.0
    f[195] = (wilds_in_hand - wilds_used) / 2.0
    f[196] = (my_counts[11] - used_a) / 8.0
    f[197] = min(after_boss, 6) / 6.0
    boss_delta = (after_boss - before_boss) / 3.0
    f[198] = 1.0 if boss_delta > 1.0 else (-1.0 if boss_delta < -1.0 else boss_delta)
    if after.turns == 0:
        f[199] = 1.0
    else:
        boss_ratio = after_boss / after.turns
        f[199] = (2.0 if boss_ratio > 2.0 else boss_ratio) / 2.0
    f[200] = (
        1.0
        if ((not is_pass) and action.bomb_tier == 0 and f[73] > 0.5 and min_opp >= 8 and after.turns >= 4)
        else 0.0
    )

    new_low_singles = after.singles_count - before.singles_count
    f[201] = (new_low_singles / 4.0) if new_low_singles > 0 else 0.0
    pairs_delta = (after.ord_counts[1] - before.ord_counts[1]) / 3.0
    f[202] = 1.0 if pairs_delta > 1.0 else (-1.0 if pairs_delta < -1.0 else pairs_delta)
    fh_delta = (after.ord_counts[3] - before.ord_counts[3]) / 2.0
    f[203] = 1.0 if fh_delta > 1.0 else (-1.0 if fh_delta < -1.0 else fh_delta)
    f[204] = (
        after.ord_counts[1]
        + after.ord_counts[2]
        + after.ord_counts[3]
        + after.ord_counts[4]
        + after.ord_counts[5]
        + after.ord_counts[6]
    ) / 8.0
    f[205] = (
        1.0
        if ((not is_pass) and (not exact_group_match) and action.bomb_tier == 0 and after.turns >= before.turns)
        else 0.0
    )
    f[206] = 1.0 if ((not is_pass) and after.bomb_power > before.bomb_power + 1e-4) else 0.0
    if (not is_pass) and wilds_used > 0:
        if action.bomb_tier >= 3:
            f[207] = 1.0
        elif action.bomb_tier >= 1:
            f[207] = 0.75
        elif len(action.cards) >= 5:
            f[207] = 0.5
        else:
            f[207] = -0.5
    rem_cnt = len(rem_hand)
    if rem_cnt == 0:
        f[208] = 1.0
    else:
        cpt = rem_cnt / (after.turns if after.turns > 1 else 1)
        f[208] = (6.0 if cpt > 6.0 else cpt) / 6.0
    f[209] = (after.singles_count / after.turns) if after.turns > 0 else 0.0

    f[210] = beliefs.passed_pair_rank[p_seat] / 16.0
    p_five_min = min(beliefs.passed_full_house_rank[p_seat], beliefs.passed_straight_rank[p_seat])
    f[211] = p_five_min / 16.0
    if (not is_pass) and action.bomb_tier == 0:
        a_len_k = len(action.cards)
        a_pr_k = action.primary_rank
        r_pt = _passed_rank_for_type(beliefs, r_opp, action.type)
        l_pt = _passed_rank_for_type(beliefs, l_opp, action.type)
        p_pt = _passed_rank_for_type(beliefs, p_seat, action.type)
        if is_leading:
            if r_cnt > 0 and (r_cnt < a_len_k or (r_pt < 16 and r_pt <= a_pr_k)):
                f[212] = 1.0
            if 0 < p_cnt <= 10 and p_cnt >= a_len_k and a_pr_k <= 10 and p_pt > a_pr_k:
                f[213] = 1.0
        if (r_cnt > 0 or l_cnt > 0):
            r_weak = (r_cnt == 0) or (r_cnt < a_len_k) or (r_pt < 16 and r_pt <= a_pr_k)
            l_weak = (l_cnt == 0) or (l_cnt < a_len_k) or (l_pt < 16 and l_pt <= a_pr_k)
            if r_weak and l_weak:
                f[216] = 1.0
    f[214] = min(beliefs.non_partner_passes[p_seat], 6) / 6.0
    f[215] = min(beliefs.play_count[p_seat], 10) / 10.0
    f[217] = (
        1.0
        if (is_pass and last_by_p and last_combo is not None and (last_combo.primary_rank >= 12 or (0 < p_cnt <= 7)))
        else 0.0
    )

    f[218] = (my_cnt - p_cnt) / 27.0
    my_team_min = 0 if p_cnt == 0 else (rem_cnt if rem_cnt < p_cnt else p_cnt)
    opp_team_min = 0 if (r_cnt == 0 or l_cnt == 0) else (r_cnt if r_cnt < l_cnt else l_cnt)
    f[219] = (opp_team_min - my_team_min) / 27.0
    f[220] = ((r_cnt + l_cnt) - (rem_cnt + p_cnt)) / 54.0
    p_turn_diff = (after.turns - (p_cnt / 3.0)) / 8.0
    f[221] = 1.5 if p_turn_diff > 1.5 else (-1.5 if p_turn_diff < -1.5 else p_turn_diff)
    if r_cnt > 0:
        rp = (6.0 - r_cnt) / 5.0
        f[222] = 1.0 if rp > 1.0 else (0.0 if rp < 0.0 else rp)
    if l_cnt > 0:
        lp = (6.0 - l_cnt) / 5.0
        f[223] = 1.0 if lp > 1.0 else (0.0 if lp < 0.0 else lp)

    return f


def extract_batch_features(
    seat: int,
    hand: List[Card],
    level: int,
    hand_counts: Tuple[int, int, int, int],
    last_combo: Optional[Combo],
    last_combo_seat: Optional[int],
    played_cards: List[Card],
    finish_order: List[int],
    actions: Sequence[Optional[Combo]],
    before_partition: Optional[HandPartition] = None,
    history: Optional[Sequence[PlayRecord]] = None,
    pass_beliefs: Optional[PassBeliefs] = None,
) -> np.ndarray:
    """
    Fast vectorized batch feature extraction for N candidate actions in the same state.
    Produces bit-for-bit identical output to calling extract_state_action_features() per action.
    """
    n_act = len(actions)
    out = np.zeros((n_act, FEATURE_DIM), dtype=np.float32)
    if n_act == 0:
        return out

    base = np.zeros(FEATURE_DIM, dtype=np.float32)

    # Block A (0..14)
    my_counts = [0] * 15
    wilds_in_hand = 0
    for c in hand:
        lv = level_order_value(c[1], level)
        my_counts[lv - 2] += 1
        if is_wild(c, level):
            wilds_in_hand += 1
    for i in range(15):
        base[i] = my_counts[i] / 8.0

    # Block B (15..29)
    unseen = [8] * 13 + [2, 2]
    for i in range(15):
        unseen[i] -= my_counts[i]
    for c in played_cards:
        lv = level_order_value(c[1], level)
        if unseen[lv - 2] > 0:
            unseen[lv - 2] -= 1
    for i in range(15):
        base[15 + i] = unseen[i] / 8.0

    # Block C (30..45)
    p_seat = (seat + 2) % 4
    r_opp = (seat + 1) % 4
    l_opp = (seat + 3) % 4
    my_cnt = len(hand)
    p_cnt = hand_counts[p_seat]
    r_cnt = hand_counts[r_opp]
    l_cnt = hand_counts[l_opp]

    is_leading = last_combo is None
    last_by_p = (not is_leading) and (last_combo_seat == p_seat)
    last_by_r = (not is_leading) and (last_combo_seat == r_opp)
    last_by_l = (not is_leading) and (last_combo_seat == l_opp)
    active_opps = [c for c in (r_cnt, l_cnt) if c > 0]
    min_opp = min(active_opps) if active_opps else 27

    base[30] = my_cnt / 27.0
    base[31] = p_cnt / 27.0
    base[32] = r_cnt / 27.0
    base[33] = l_cnt / 27.0
    base[34] = 1.0 if p_cnt == 0 else 0.0
    base[35] = 1.0 if r_cnt == 0 else 0.0
    base[36] = 1.0 if l_cnt == 0 else 0.0
    base[37] = 1.0 if is_leading else 0.0
    base[38] = 1.0 if last_by_p else 0.0
    base[39] = 1.0 if last_by_r else 0.0
    base[40] = 1.0 if last_by_l else 0.0
    base[41] = wilds_in_hand / 2.0
    base[42] = (level - 2) / 12.0
    base[43] = 1.0 if min_opp <= 5 else 0.0
    base[44] = 1.0 if 0 < p_cnt <= 5 else 0.0
    base[45] = min_opp / 27.0

    # Block D (46..55)
    if last_combo is not None:
        t_idx = ORDINARY_INDEX.get(last_combo.type, -1)
        if t_idx >= 0:
            base[46 + t_idx] = 1.0
        base[53] = 1.0 if last_combo.bomb_tier > 0 else 0.0
        base[54] = last_combo.bomb_tier / 9.0
        base[55] = last_combo.primary_rank / 16.0

    before = before_partition if before_partition is not None else partition_hand(hand, level)
    base[74] = before.turns / 15.0
    base[77] = before.bombs / 4.0
    base[80] = before.control_count / 8.0
    base[82] = before.singles_count / 10.0
    base[85] = before.strength

    # State-invariant parts of Block H (96..102)
    unseen_four_threats = sum(1 for i in range(13) if unseen[i] >= 4)
    base[96] = unseen[14] / 2.0
    base[97] = unseen[13] / 2.0
    base[98] = unseen[12] / 8.0
    base[99] = unseen_four_threats / 6.0
    base[100] = len(played_cards) / 108.0
    base[101] = 1.0 if (p_cnt > 0 and p_cnt < my_cnt) else 0.0
    base[102] = 1.0 if (my_cnt <= 8 and (p_cnt == 0 or my_cnt <= p_cnt)) else 0.0

    # State-invariant parts of Block I (112, 114, 120..127)
    base[112] = before.bomb_power / 8.0
    base[114] = before.max_bomb_tier / 9.0
    beliefs = pass_beliefs if pass_beliefs is not None else extract_pass_beliefs(history, hand_counts)
    base[120] = beliefs.passed_single_rank[r_opp] / 16.0
    base[121] = beliefs.passed_single_rank[l_opp] / 16.0
    base[122] = beliefs.passed_single_rank[p_seat] / 16.0
    base[123] = beliefs.passed_pair_rank[r_opp] / 16.0
    base[124] = beliefs.passed_pair_rank[l_opp] / 16.0
    base[125] = 1.0 if beliefs.likely_pair_2[r_opp] else 0.0
    base[126] = 1.0 if beliefs.likely_pair_2[l_opp] else 0.0
    base[127] = 1.0 if beliefs.likely_pair_2[p_seat] else 0.0

    # State-invariant parts of Block J (128..134, 142, 144, 146, 148..149, 152, 156..175, 177..178, 180..184, 186, 188)
    base[128] = before.ord_counts[0] / 8.0
    base[129] = before.ord_counts[1] / 6.0
    base[130] = before.ord_counts[2] / 4.0
    base[131] = before.ord_counts[3] / 4.0
    base[132] = before.ord_counts[4] / 3.0
    base[133] = before.ord_counts[5] / 3.0
    base[134] = before.ord_counts[6] / 3.0
    base[142] = before.high_singles / 6.0
    base[144] = before.high_pairs / 4.0
    base[146] = before.tier3_bombs / 3.0

    b_max_suit, b_near_sf4, b_exact_sf5 = _compute_suit_sf_stats(hand, level)
    base[148] = b_max_suit / 10.0
    base[149] = min(b_near_sf4, 6) / 3.0
    base[152] = min(b_exact_sf5, 4) / 2.0

    base[156] = min(beliefs.bombs_played[r_opp], 3) / 3.0
    base[157] = min(beliefs.bombs_played[l_opp], 3) / 3.0
    base[158] = min(beliefs.bombs_played[p_seat], 3) / 3.0
    base[159] = min(beliefs.total_bombs_played, 6) / 6.0
    base[160] = beliefs.no_bomb_signal[r_opp]
    base[161] = beliefs.no_bomb_signal[l_opp]
    base[162] = beliefs.no_bomb_signal[p_seat]
    base[163] = beliefs.passed_triple_rank[r_opp] / 16.0
    base[164] = beliefs.passed_full_house_rank[r_opp] / 16.0
    base[165] = beliefs.passed_straight_rank[r_opp] / 16.0
    base[166] = beliefs.passed_triple_rank[l_opp] / 16.0
    base[167] = beliefs.passed_full_house_rank[l_opp] / 16.0
    base[168] = beliefs.passed_straight_rank[l_opp] / 16.0

    p_last_type = beliefs.last_ord_type_idx[p_seat]
    r_last_type = beliefs.last_ord_type_idx[r_opp]
    if 0 <= p_last_type < 7:
        base[169 + p_last_type] = 1.0
    base[177] = 1.0 if (0 < p_cnt <= 7 and beliefs.seized_lead_recent[p_seat]) else 0.0
    base[178] = 1.0 if beliefs.weak_early_pass[p_seat] else 0.0
    base[180] = 1.0 if (last_by_p and p_cnt == 0) else 0.0
    base[181] = max(0, 108 - len(played_cards) - my_cnt) / 81.0
    base[182] = min(beliefs.latest_trick_number, 25) / 25.0
    base[183] = 1.0 if (len(finish_order) >= 1 and finish_order[0] == p_seat) else 0.0
    base[184] = 1.0 if (len(finish_order) >= 1 and (finish_order[0] % 2) != (seat % 2)) else 0.0
    base[186] = (min_opp - p_cnt) / 27.0 if p_cnt > 0 else 0.5
    base[188] = 1.0 if (0 < l_cnt <= 3 and (p_cnt == 0 or p_cnt >= 6)) else 0.0

    # State-invariant parts of Block K (210..211, 214..215, 218, 222..223)
    base[210] = beliefs.passed_pair_rank[p_seat] / 16.0
    base[211] = min(beliefs.passed_full_house_rank[p_seat], beliefs.passed_straight_rank[p_seat]) / 16.0
    base[214] = min(beliefs.non_partner_passes[p_seat], 6) / 6.0
    base[215] = min(beliefs.play_count[p_seat], 10) / 10.0
    base[218] = (my_cnt - p_cnt) / 27.0
    if r_cnt > 0:
        rp = (6.0 - r_cnt) / 5.0
        base[222] = 1.0 if rp > 1.0 else (0.0 if rp < 0.0 else rp)
    if l_cnt > 0:
        lp = (6.0 - l_cnt) / 5.0
        base[223] = 1.0 if lp > 1.0 else (0.0 if lp < 0.0 else lp)

    # Broadcast state-invariant features
    out[:] = base

    before_sig_set = set(before.group_sigs)
    before_seq_set = set(before.seq_card_ids)
    max_opp_cnt = r_cnt if r_cnt > l_cnt else l_cnt
    no_unseen_bomb_threat = max_opp_cnt < 4 or unseen_four_threats == 0

    # Precompute higher-unseen lookup for SINGLE/PAIR is_top & boss checks
    higher_unseen_sum = [0] * 17
    higher_pair_poss = [False] * 17
    acc = 0
    has_p = False
    for lv in range(16, 1, -1):
        higher_unseen_sum[lv] = acc
        higher_pair_poss[lv] = has_p
        u = unseen[lv - 2]
        acc += u
        if u >= 2:
            has_p = True

    before_boss = _count_boss_groups(before, higher_unseen_sum, higher_pair_poss)
    opp_team_min = 0 if (r_cnt == 0 or l_cnt == 0) else (r_cnt if r_cnt < l_cnt else l_cnt)
    yield_strong_p = last_by_p and last_combo is not None and (last_combo.primary_rank >= 12 or (0 < p_cnt <= 7))

    empty_part = HandPartition(0, 0, 0.0, 0, 10.0, 1.0, 0.0, 0)
    len_fo = len(finish_order)
    fo0_is_p = len_fo == 1 and finish_order[0] == p_seat
    last_high_p = last_by_p and last_combo is not None and last_combo.primary_rank >= 13

    for row_i, action in enumerate(actions):
        f = out[row_i]
        a_idx = -1
        wilds_used = 0
        used_rj = 0
        used_bj = 0
        used_lv = 0
        used_a = 0
        if action is None:
            f[56] = 1.0
            after = before
            is_pass = True
            empties_bool = False
            a_near_sf4 = b_near_sf4
            rem_cnt = my_cnt
        else:
            is_pass = False
            a_idx = ORDINARY_INDEX.get(action.type, -1)
            if a_idx >= 0:
                f[57 + a_idx] = 1.0
            bt = action.bomb_tier
            pr = action.primary_rank
            a_len = len(action.cards)
            f[64] = 1.0 if bt > 0 else 0.0
            f[65] = bt / 9.0
            f[66] = pr / 16.0
            f[67] = a_len / 10.0

            uses_high = 0
            breaks_bomb = 0
            used_ids = set()
            for c in action.cards:
                used_ids.add(c[0])
                w = c[2] == "H" and c[1] == level
                if w:
                    wilds_used += 1
                lv = level_order_value(c[1], level)
                if lv == 16:
                    used_rj += 1
                elif lv == 15:
                    used_bj += 1
                elif lv == 14:
                    used_lv += 1
                elif lv == 13:
                    used_a += 1
                if lv >= 14:
                    uses_high = 1
                if bt == 0 and (not w) and my_counts[lv - 2] >= 4:
                    breaks_bomb = 1

            empties_bool = a_len == my_cnt
            rem_cnt = my_cnt - a_len
            f[68] = wilds_used / 2.0
            f[69] = 1.0 if empties_bool else 0.0
            f[70] = float(breaks_bomb)
            f[71] = float(uses_high)
            f[72] = level_order_value(action.secondary_rank, level) / 16.0 if action.secondary_rank else 0.0

            is_top = 0.0
            at = action.type
            if at == "FOUR_JOKERS":
                is_top = 1.0
            elif at == "SINGLE":
                if higher_unseen_sum[pr] == 0:
                    is_top = 1.0
            elif at == "PAIR":
                if not higher_pair_poss[pr]:
                    is_top = 1.0
            elif at in ("TRIPLE", "FULL_HOUSE", "STRAIGHT", "TUBE", "PLATE"):
                if pr == 14:
                    is_top = 1.0
            f[73] = is_top

            if empties_bool:
                after = empty_part
                a_near_sf4 = 0
            else:
                rem_hand = [c for c in hand if c[0] not in used_ids]
                after = partition_hand(rem_hand, level)
                if b_near_sf4 > 0 or b_exact_sf5 > 0:
                    _, a_near_sf4, _ = _compute_suit_sf_stats(rem_hand, level)
                else:
                    a_near_sf4 = 0

        # Block F (after & deltas)
        f[75] = after.turns / 15.0
        f[76] = (before.turns - after.turns) / 4.0
        f[78] = after.bombs / 4.0
        f[79] = (after.bombs - before.bombs) / 2.0
        f[81] = after.control_count / 8.0
        f[83] = after.singles_count / 10.0
        f[84] = (before.singles_count - after.singles_count) / 4.0
        f[86] = after.strength
        f[87] = after.strength - before.strength

        # Block G (88..95)
        if is_pass:
            if last_by_p:
                f[88] = 1.0
            if (not last_by_p) and min_opp <= 3:
                f[109] = 1.0
        else:
            bt = action.bomb_tier
            pr = action.primary_rank
            a_len = len(action.cards)
            if last_by_p:
                f[89] = 1.0
                if bt > 0:
                    f[91] = 1.0
                if last_high_p:
                    f[107] = 1.0
            else:
                if bt > 0 and min_opp <= 6:
                    f[90] = 1.0
                if min_opp <= 4:
                    f[108] = 1.0
            if last_combo is not None and bt == 0 and last_combo.bomb_tier == 0:
                if pr > last_combo.primary_rank:
                    f[92] = (pr - last_combo.primary_rank) / 14.0
            if is_leading and 0 < p_cnt <= 3 and a_len <= p_cnt and pr <= 9:
                f[93] = 1.0
            if empties_bool:
                if len_fo == 0:
                    f[94] = 1.0
                elif fo0_is_p:
                    f[95] = 1.0

            # Block H action-dependent (103..111)
            if bt > 0 and my_cnt >= 14 and min_opp >= 10:
                f[103] = 1.0
            if is_leading and a_len >= 5 and bt == 0:
                f[104] = 1.0
            if after.turns == 1:
                f[105] = 1.0
                if after.bombs >= 1 or after.control_count >= 1:
                    f[106] = 1.0
            if is_leading and bt == 0 and pr == 14 and my_cnt <= 6:
                f[110] = 1.0
            if after.turns <= 2 and after.control_count >= 1:
                f[111] = 1.0

            # Block I action-dependent (113, 115..119)
            if bt == 0 and after.bomb_power < before.bomb_power - 1e-4:
                f[116] = 1.0
            if is_leading and bt == 0:
                if not empties_bool:
                    if (
                        (r_cnt == 1 and action.type == "SINGLE" and pr <= 13)
                        or (r_cnt == 2 and action.type == "PAIR" and pr <= 12)
                        or (r_cnt == 3 and action.type == "TRIPLE" and pr <= 11)
                        or (r_cnt == 5 and a_len == 5 and pr <= 10)
                    ):
                        f[117] = 1.0
                    if (
                        (r_cnt == 1 and (a_len >= 2 or pr >= 14))
                        or (r_cnt == 2 and (a_len >= 3 or action.type == "SINGLE"))
                        or (r_cnt == 3 and (a_len >= 4 or (action.type != "TRIPLE" and pr >= 12)))
                        or (r_cnt == 4 and a_len >= 5)
                        or (r_cnt == 5 and (a_len >= 6 or (a_len != 5 and pr >= 10)))
                    ):
                        f[119] = 1.0
                right_opp_threatens = r_cnt > 0 and ((a_len == 1 and r_cnt <= 2) or r_cnt == a_len)
                if 0 < p_cnt <= 3 and a_len == p_cnt and pr <= 10 and (not right_opp_threatens):
                    f[118] = 1.0

        f[113] = after.bomb_power / 8.0
        f[115] = after.max_bomb_tier / 9.0

        # Block J action-dependent
        f[135] = after.ord_counts[0] / 8.0
        f[136] = after.ord_counts[1] / 6.0
        f[137] = after.ord_counts[2] / 4.0
        f[138] = after.ord_counts[3] / 4.0
        f[139] = after.ord_counts[4] / 3.0
        f[140] = after.ord_counts[5] / 3.0
        f[141] = after.ord_counts[6] / 3.0
        f[143] = after.high_singles / 6.0
        f[145] = after.high_pairs / 4.0
        f[147] = after.tier3_bombs / 3.0
        f[150] = min(a_near_sf4, 6) / 3.0
        f[155] = after.low_ord_groups / 8.0

        rel_turns = ((min_opp / 3.0) - after.turns) / 8.0
        f[185] = 1.5 if rel_turns > 1.5 else (-1.5 if rel_turns < -1.5 else rel_turns)
        ctrl_ratio = after.control_count / (after.turns if after.turns > 1 else 1.0)
        f[190] = (2.0 if ctrl_ratio > 2.0 else ctrl_ratio) / 2.0

        exact_match = False
        if not is_pass:
            bt = action.bomb_tier
            pr = action.primary_rank
            a_len = len(action.cards)
            if bt == 0 and a_near_sf4 < b_near_sf4 and (wilds_in_hand > 0 or my_cnt >= 10):
                f[151] = 1.0
            exact_match = (action.type, pr, a_len) in before_sig_set
            if exact_match:
                f[154] = 1.0
            elif bt == 0 and before_seq_set:
                scb = sum(1 for c in action.cards if c[0] in before_seq_set)
                if scb > 0:
                    f[153] = min(scb, 5) / 5.0
            if is_leading and bt == 0:
                if p_last_type >= 0 and a_idx == p_last_type and 0 < p_cnt <= 8 and pr <= 10:
                    f[176] = 1.0
                if r_last_type >= 0 and a_idx == r_last_type and pr <= 11 and 0 < r_cnt <= 10:
                    f[179] = 1.0
            if f[73] > 0.5 and no_unseen_bomb_threat:
                f[187] = 1.0
            if (not is_leading) and last_by_l and bt == 0 and r_cnt > 0 and r_cnt == a_len:
                f[189] = 1.0
            if bt == 0 and a_len >= 2 and after.turns < before.turns:
                f[191] = 1.0

        # Block K action-dependent (192..209, 212..213, 216..217, 219..221)
        after_boss = before_boss if is_pass else _count_boss_groups(after, higher_unseen_sum, higher_pair_poss)
        f[192] = (my_counts[14] - used_rj) / 2.0
        f[193] = (my_counts[13] - used_bj) / 2.0
        f[194] = (my_counts[12] - used_lv) / 8.0
        f[195] = (wilds_in_hand - wilds_used) / 2.0
        f[196] = (my_counts[11] - used_a) / 8.0
        f[197] = min(after_boss, 6) / 6.0
        boss_delta = (after_boss - before_boss) / 3.0
        f[198] = 1.0 if boss_delta > 1.0 else (-1.0 if boss_delta < -1.0 else boss_delta)
        if after.turns == 0:
            f[199] = 1.0
        else:
            boss_ratio = after_boss / after.turns
            f[199] = (2.0 if boss_ratio > 2.0 else boss_ratio) / 2.0

        new_low_singles = after.singles_count - before.singles_count
        if new_low_singles > 0:
            f[201] = new_low_singles / 4.0
        pairs_delta = (after.ord_counts[1] - before.ord_counts[1]) / 3.0
        f[202] = 1.0 if pairs_delta > 1.0 else (-1.0 if pairs_delta < -1.0 else pairs_delta)
        fh_delta = (after.ord_counts[3] - before.ord_counts[3]) / 2.0
        f[203] = 1.0 if fh_delta > 1.0 else (-1.0 if fh_delta < -1.0 else fh_delta)
        f[204] = (
            after.ord_counts[1]
            + after.ord_counts[2]
            + after.ord_counts[3]
            + after.ord_counts[4]
            + after.ord_counts[5]
            + after.ord_counts[6]
        ) / 8.0

        if rem_cnt == 0:
            f[208] = 1.0
        else:
            cpt = rem_cnt / (after.turns if after.turns > 1 else 1)
            f[208] = (6.0 if cpt > 6.0 else cpt) / 6.0
        if after.turns > 0:
            f[209] = after.singles_count / after.turns

        my_team_min = 0 if p_cnt == 0 else (rem_cnt if rem_cnt < p_cnt else p_cnt)
        f[219] = (opp_team_min - my_team_min) / 27.0
        f[220] = ((r_cnt + l_cnt) - (rem_cnt + p_cnt)) / 54.0
        p_turn_diff = (after.turns - (p_cnt / 3.0)) / 8.0
        f[221] = 1.5 if p_turn_diff > 1.5 else (-1.5 if p_turn_diff < -1.5 else p_turn_diff)

        if is_pass:
            if yield_strong_p:
                f[217] = 1.0
        else:
            bt = action.bomb_tier
            pr = action.primary_rank
            a_len = len(action.cards)
            if bt == 0 and f[73] > 0.5 and min_opp >= 8 and after.turns >= 4:
                f[200] = 1.0
            if (not exact_match) and bt == 0 and after.turns >= before.turns:
                f[205] = 1.0
            if after.bomb_power > before.bomb_power + 1e-4:
                f[206] = 1.0
            if wilds_used > 0:
                if bt >= 3:
                    f[207] = 1.0
                elif bt >= 1:
                    f[207] = 0.75
                elif a_len >= 5:
                    f[207] = 0.5
                else:
                    f[207] = -0.5
            if bt == 0:
                r_pt = _passed_rank_for_type(beliefs, r_opp, action.type)
                l_pt = _passed_rank_for_type(beliefs, l_opp, action.type)
                p_pt = _passed_rank_for_type(beliefs, p_seat, action.type)
                if is_leading:
                    if r_cnt > 0 and (r_cnt < a_len or (r_pt < 16 and r_pt <= pr)):
                        f[212] = 1.0
                    if 0 < p_cnt <= 10 and p_cnt >= a_len and pr <= 10 and p_pt > pr:
                        f[213] = 1.0
                if r_cnt > 0 or l_cnt > 0:
                    r_weak = (r_cnt == 0) or (r_cnt < a_len) or (r_pt < 16 and r_pt <= pr)
                    l_weak = (l_cnt == 0) or (l_cnt < a_len) or (l_pt < 16 and l_pt <= pr)
                    if r_weak and l_weak:
                        f[216] = 1.0

    return out


def extract_oracle_state_features(
    eval_seat: int,
    hands: Sequence[List[Card]],
    level: int,
    current_turn: int,
    last_combo: Optional[Combo],
    last_combo_seat: Optional[int],
    played_cards_len: int,
    finish_order: Sequence[int],
    partitions: Optional[Sequence[HandPartition]] = None,
) -> np.ndarray:
    """
    120D Perfect-Information Oracle State encoding (ALL 4 HANDS VISIBLE) used EXCLUSIVELY
    for Centralized Training (CTDE / PerfectDou) of V_oracle(s_full) from `eval_seat`'s team perspective.
    Never used at test/inference time!
    """
    o = np.zeros(ORACLE_DIM, dtype=np.float32)
    rel_seats = (eval_seat, (eval_seat + 1) % 4, (eval_seat + 2) % 4, (eval_seat + 3) % 4)
    eval_team = eval_seat % 2

    # 4 seats x 24 dims = 96 dims (0..95)
    for k, s in enumerate(rel_seats):
        base = k * 24
        h = hands[s]
        h_len = len(h)
        if h_len > 0:
            wilds = 0
            for c in h:
                lv = level_order_value(c[1], level)
                o[base + (lv - 2)] += 0.125
                if c[2] == "H" and c[1] == level:
                    wilds += 1
            p = partitions[s] if (partitions is not None and partitions[s] is not None) else partition_hand(h, level)
            o[base + 15] = h_len / 27.0
            o[base + 16] = 0.0
            o[base + 17] = wilds / 2.0
            o[base + 18] = p.turns / 15.0
            o[base + 19] = p.bombs / 4.0
            o[base + 20] = p.bomb_power / 8.0
            o[base + 21] = p.max_bomb_tier / 9.0
            o[base + 22] = p.control_count / 8.0
            o[base + 23] = p.strength
        else:
            o[base + 16] = 1.0  # seat finished!
            o[base + 23] = 1.0

    # Global trick & race context: 24 dims (96..119)
    rel_turn = (current_turn - eval_seat) % 4
    o[96 + rel_turn] = 1.0

    if last_combo is None or last_combo_seat is None:
        o[100] = 1.0  # fresh lead
    else:
        rel_last = (last_combo_seat - eval_seat) % 4
        o[101 + rel_last] = 1.0
        ti = ORDINARY_INDEX.get(last_combo.type, -1)
        if ti >= 0:
            o[105 + ti] = 1.0
        o[112] = 1.0 if last_combo.bomb_tier > 0 else 0.0
        o[113] = last_combo.bomb_tier / 9.0
        o[114] = last_combo.primary_rank / 16.0

    o[115] = (level - 2) / 12.0
    o[116] = played_cards_len / 108.0
    if len(finish_order) >= 1:
        if (finish_order[0] % 2) == eval_team:
            o[117] = 1.0
        else:
            o[118] = 1.0
    if len(finish_order) >= 2:
        o[119] = 1.0 if (finish_order[1] % 2) == eval_team else -1.0

    return o
