"""
1:1 Python port of shared/partition.ts and shared/ml/features.ts.
Produces identical 128-dimensional Float32 feature vectors to TypeScript!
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

FEATURE_DIM = 128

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
    bomb_power: float = 0.0
    max_bomb_tier: int = 0


@dataclass
class PassBeliefs:
    passed_single_rank: List[int]
    passed_pair_rank: List[int]
    likely_pair_2: List[bool]


def extract_pass_beliefs(
    history: Optional[Sequence[PlayRecord]],
    hand_counts: Tuple[int, int, int, int],
) -> PassBeliefs:
    passed_single = [16, 16, 16, 16]
    passed_pair = [16, 16, 16, 16]
    likely_pair_2 = [False, False, False, False]

    if not history:
        return PassBeliefs(passed_single, passed_pair, likely_pair_2)

    active_combo: Optional[Combo] = None
    active_seat: Optional[int] = None
    active_trick = -1

    for rec in history:
        if rec.trick_number != active_trick:
            active_combo = None
            active_seat = None
            active_trick = rec.trick_number
        if rec.combo is not None:
            active_combo = rec.combo
            active_seat = rec.seat
        elif active_combo is not None and active_seat is not None:
            yielded_to_partner = (rec.seat % 2) == (active_seat % 2)
            if (not yielded_to_partner) and active_combo.bomb_tier == 0:
                if active_combo.type == "SINGLE":
                    if active_combo.primary_rank < passed_single[rec.seat]:
                        passed_single[rec.seat] = active_combo.primary_rank
                    if hand_counts[rec.seat] == 2 and rec.remaining_after == 2:
                        likely_pair_2[rec.seat] = True
                elif active_combo.type == "PAIR":
                    if active_combo.primary_rank < passed_pair[rec.seat]:
                        passed_pair[rec.seat] = active_combo.primary_rank

    return PassBeliefs(passed_single, passed_pair, likely_pair_2)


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

    for g in groups:
        if g.bomb_tier > 0:
            bombs += 1
            bomb_power += 2.2 + g.bomb_tier * 0.65
            tier_bomb_power += 1.0 + 0.625 * (g.bomb_tier - 1)
            if g.bomb_tier > max_bomb_tier:
                max_bomb_tier = g.bomb_tier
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
        bomb_power=tier_bomb_power,
        max_bomb_tier=max_bomb_tier,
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

    # Broadcast state-invariant features
    out[:] = base

    # Precompute higher-unseen lookup for SINGLE/PAIR is_top checks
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

    empty_part = HandPartition(0, 0, 0.0, 0, 10.0, 1.0, 0.0, 0)
    len_fo = len(finish_order)
    fo0_is_p = len_fo == 1 and finish_order[0] == p_seat
    last_high_p = last_by_p and last_combo is not None and last_combo.primary_rank >= 13

    for row_i, action in enumerate(actions):
        f = out[row_i]
        if action is None:
            f[56] = 1.0
            after = before
            is_pass = True
            empties_bool = False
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

            wilds_used = 0
            uses_high = 0
            breaks_bomb = 0
            used_ids = set()
            for c in action.cards:
                used_ids.add(c[0])
                w = c[2] == "H" and c[1] == level
                if w:
                    wilds_used += 1
                lv = level_order_value(c[1], level)
                if lv >= 14:
                    uses_high = 1
                if bt == 0 and (not w) and my_counts[lv - 2] >= 4:
                    breaks_bomb = 1

            empties_bool = a_len == my_cnt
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
            else:
                rem_hand = [c for c in hand if c[0] not in used_ids]
                after = partition_hand(rem_hand, level)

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

    return out
