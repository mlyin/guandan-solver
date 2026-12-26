"""
1:1 Python port of shared/partition.ts and shared/ml/features.ts.
Produces identical 96-dimensional Float32 feature vectors to TypeScript!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from guandan_env import (
    BOMB_TIER,
    SEQ_WIN_2,
    SEQ_WIN_3,
    SEQ_WIN_5,
    SUITS,
    Card,
    Combo,
    is_wild,
    level_order_value,
)

FEATURE_DIM = 112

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


@dataclass
class HandPartition:
    turns: int
    bombs: int
    control_count: float
    singles_count: int
    score: float
    strength: float


def _group_by_rank(cards: List[Card]) -> Dict[int, List[Card]]:
    out: Dict[int, List[Card]] = {}
    for c in cards:
        out.setdefault(c[1], []).append(c)
    return out


def _score_partition(groups: List[Combo]) -> HandPartition:
    turns = len(groups)
    bombs = 0
    bomb_power = 0.0
    control_count = 0.0
    singles_count = 0

    for g in groups:
        if g.bomb_tier > 0:
            bombs += 1
            bomb_power += 2.2 + g.bomb_tier * 0.65
            control_count += 1.0
        elif g.type == "SINGLE":
            if g.primary_rank >= 14:
                control_count += 1.0
            elif g.primary_rank == 13:
                control_count += 0.5
            if g.primary_rank <= 10:
                singles_count += 1
        elif g.type == "PAIR":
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
        rem_wilds = [c for c in rem_wilds if c[0] not in ids]

    # 1. Four-Joker Bomb
    bjs = [c for c in rem if c[1] == 15]
    rjs = [c for c in rem if c[1] == 16]
    if len(bjs) == 2 and len(rjs) == 2:
        cards = bjs + rjs
        groups.append(Combo("FOUR_JOKERS", tuple(cards), 16, 16, 9))
        remove_cards(cards)

    def extract_sfs(allow_wild: bool) -> None:
        found = True
        while found:
            found = False
            for suit in SUITS:
                smap: Dict[int, List[Card]] = {}
                for c in rem:
                    if c[2] == suit and c[1] <= 14:
                        smap.setdefault(c[1], []).append(c)
                for ranks, top_r in reversed(SEQ_WIN_5):
                    picked: List[Card] = []
                    miss = 0
                    for r in ranks:
                        arr = smap.get(r)
                        if arr:
                            picked.append(arr[0])
                        else:
                            miss += 1
                    if miss == 0 or (allow_wild and miss <= len(rem_wilds) and miss == 1):
                        all_c = picked + rem_wilds[:miss]
                        groups.append(Combo("STRAIGHT_FLUSH", tuple(all_c), top_r, top_r, 3, None, suit))
                        remove_cards(all_c)
                        found = True
                        break
                if found:
                    break

    def extract_natural_bombs() -> None:
        by_r = _group_by_rank(rem)
        ranks = sorted([r for r in by_r if r <= 14], key=lambda r: -level_order_value(r, level))
        for r in ranks:
            lst = by_r[r]
            if len(lst) >= 4:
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
        by_r = _group_by_rank(rem)
        cands = [(r, arr) for r, arr in by_r.items() if r <= 14 and len(arr) >= 3]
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

    # 3. Plates
    found = True
    while found:
        found = False
        by_r = _group_by_rank(rem)
        for (r1, r2), top_r in SEQ_WIN_2:
            if len(by_r.get(r1, ())) == 3 and len(by_r.get(r2, ())) == 3:
                cards = by_r[r1] + by_r[r2]
                groups.append(Combo("PLATE", tuple(cards), top_r, top_r, 0))
                remove_cards(cards)
                found = True
                break

    # 4. Tubes
    found = True
    while found:
        found = False
        by_r = _group_by_rank(rem)
        for (r1, r2, r3), top_r in SEQ_WIN_3:
            if (
                len(by_r.get(r1, ())) == 2
                and len(by_r.get(r2, ())) == 2
                and len(by_r.get(r3, ())) == 2
            ):
                cards = by_r[r1] + by_r[r2] + by_r[r3]
                groups.append(Combo("TUBE", tuple(cards), top_r, top_r, 0))
                remove_cards(cards)
                found = True
                break

    # 5. Straights
    found = True
    while found:
        found = False
        by_r = _group_by_rank(rem)
        best_win = None
        best_sc = -1e9
        for ranks, top_r in SEQ_WIN_5:
            ok = True
            sc = 0.0
            for r in ranks:
                cnt = len(by_r.get(r, ()))
                if cnt == 0:
                    ok = False
                    break
                if cnt == 1:
                    sc += 3.0
                elif cnt == 2:
                    sc += 0.5
                else:
                    sc -= 2.0
            if ok and sc >= 4.0 and sc > best_sc:
                best_sc = sc
                best_win = (ranks, top_r)
        if best_win is not None:
            ranks, top_r = best_win
            cards = [by_r[r][0] for r in ranks]
            suits = {c[2] for c in cards}
            is_sf = len(suits) == 1
            groups.append(
                Combo(
                    "STRAIGHT_FLUSH" if is_sf else "STRAIGHT",
                    tuple(cards),
                    top_r,
                    top_r,
                    3 if is_sf else 0,
                    None,
                    cards[0][2] if is_sf else None,
                )
            )
            remove_cards(cards)
            found = True

    # 6. Remaining wilds upgrade triples to 4-bombs
    if rem_wilds:
        by_r = _group_by_rank(rem)
        trips = [(r, arr) for r, arr in by_r.items() if r <= 14 and len(arr) == 3]
        trips.sort(key=lambda x: -level_order_value(x[0], level))
        for r, arr in trips:
            if not rem_wilds:
                break
            cards = arr + [rem_wilds[0]]
            groups.append(Combo("BOMB_4", tuple(cards), level_order_value(r, level), r, 1))
            remove_cards(cards)

    # 7. Triples + Pairs -> Full Houses, leftover pairs & singles
    by_r = _group_by_rank(rem)
    triples: List[int] = []
    pairs: List[int] = []
    singles: List[int] = []
    for r, arr in by_r.items():
        if len(arr) == 3 and r <= 14:
            triples.append(r)
        elif len(arr) == 2:
            pairs.append(r)
        elif len(arr) == 1:
            singles.append(r)
        elif len(arr) >= 4 and r <= 14:
            sz = min(len(arr), 10)
            bt = f"BOMB_{sz}"
            groups.append(Combo(bt, tuple(arr[:sz]), level_order_value(r, level), r, BOMB_TIER[bt]))

    if len(rem_wilds) == 2:
        groups.append(Combo("PAIR", tuple(rem_wilds), level_order_value(level, level), level, 0))
        rem_wilds = []
    elif len(rem_wilds) == 1:
        nj = sorted([r for r in singles if r <= 14], key=lambda r: -level_order_value(r, level))
        if nj and level_order_value(nj[0], level) >= 11:
            r = nj[0]
            singles.remove(r)
            groups.append(Combo("PAIR", (by_r[r][0], rem_wilds[0]), level_order_value(r, level), r, 0))
        else:
            groups.append(Combo("SINGLE", (rem_wilds[0],), level_order_value(level, level), level, 0))
        rem_wilds = []

    triples.sort(key=lambda r: -level_order_value(r, level))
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

    singles.sort(key=lambda r: -level_order_value(r, level))
    for sr in singles:
        groups.append(Combo("SINGLE", tuple(by_r[sr]), level_order_value(sr, level), sr, 0))

    return _score_partition(groups)


def partition_hand(hand: List[Card], level: int) -> HandPartition:
    if not hand:
        return HandPartition(0, 0, 0.0, 0, 10.0, 1.0)
    wilds = [c for c in hand if is_wild(c, level)]
    naturals = [c for c in hand if not is_wild(c, level)]
    cands = [
        _decompose_strategy(naturals, wilds, level, "bombs_first"),
        _decompose_strategy(naturals, wilds, level, "sf_first"),
    ]
    if wilds:
        cands.append(_decompose_strategy(naturals, wilds, level, "wild_bomb_boost"))
    return max(cands, key=lambda p: p.score)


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
    if action is None:
        f[56] = 1.0
        after = before
    else:
        a_idx = ORDINARY_INDEX.get(action.type, -1)
        if a_idx >= 0:
            f[57 + a_idx] = 1.0
        f[64] = 1.0 if action.bomb_tier > 0 else 0.0
        f[65] = action.bomb_tier / 9.0
        f[66] = action.primary_rank / 16.0
        f[67] = len(action.cards) / 10.0

        wilds_used = 0
        uses_high = 0
        breaks_bomb = 0
        used_ids = set()
        for c in action.cards:
            used_ids.add(c[0])
            if is_wild(c, level):
                wilds_used += 1
            lv = level_order_value(c[1], level)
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

    return f
