"""
Exact Pagat.com Guan Dan environment in Python matching shared/rules.ts & shared/combinations.ts.
Used for fast multiprocessing self-play Deep Monte Carlo (DMC) reinforcement learning.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Tuple

SUITS = ("S", "H", "D", "C")

BOMB_TIER: Dict[str, int] = {
    "SINGLE": 0,
    "PAIR": 0,
    "TRIPLE": 0,
    "FULL_HOUSE": 0,
    "STRAIGHT": 0,
    "TUBE": 0,
    "PLATE": 0,
    "BOMB_4": 1,
    "BOMB_5": 2,
    "STRAIGHT_FLUSH": 3,
    "BOMB_6": 4,
    "BOMB_7": 5,
    "BOMB_8": 6,
    "BOMB_9": 7,
    "BOMB_10": 8,
    "FOUR_JOKERS": 9,
}

# Card tuple: (id, rank, suit, deck)
Card = Tuple[int, int, str, int]


@dataclass(frozen=True)
class Combo:
    type: str
    cards: Tuple[Card, ...]
    primary_rank: int
    declared_rank: int
    bomb_tier: int
    secondary_rank: Optional[int] = None
    flush_suit: Optional[str] = None


@dataclass(frozen=True)
class PlayRecord:
    seat: int
    combo: Optional[Combo]
    trick_number: int
    remaining_after: int


def is_wild(card: Card, level: int) -> bool:
    return card[2] == "H" and card[1] == level


def level_order_value(rank: int, level: int) -> int:
    if rank == 16:
        return 16
    if rank == 15:
        return 15
    if rank == level:
        return 14
    if rank > level:
        return rank - 1
    return rank


def can_beat(cand: Combo, target: Optional[Combo]) -> bool:
    if target is None:
        return True
    if cand.bomb_tier > 0:
        if target.bomb_tier == 0:
            return True
        if cand.bomb_tier != target.bomb_tier:
            return cand.bomb_tier > target.bomb_tier
        return cand.primary_rank > target.primary_rank
    if target.bomb_tier > 0:
        return False
    if cand.type != target.type:
        return False
    return cand.primary_rank > target.primary_rank


def create_deck() -> List[Card]:
    deck: List[Card] = []
    cid = 0
    for d in (0, 1):
        for s in SUITS:
            for r in range(2, 15):
                deck.append((cid, r, s, d))
                cid += 1
        deck.append((cid, 15, "J", d))
        cid += 1
        deck.append((cid, 16, "J", d))
        cid += 1
    return deck


def _seq_windows(length: int) -> List[Tuple[Tuple[int, ...], int]]:
    wins: List[Tuple[Tuple[int, ...], int]] = []
    low = tuple([14] + list(range(2, 2 + length - 1)))
    wins.append((low, low[-1]))
    for start in range(2, 16 - length):
        seq = tuple(range(start, start + length))
        wins.append((seq, seq[-1]))
    return wins


SEQ_WIN_5 = _seq_windows(5)
SEQ_WIN_3 = _seq_windows(3)
SEQ_WIN_2 = _seq_windows(2)


def _compute_flush_affinity(naturals: List[Card]) -> Dict[int, int]:
    by_sr = set()
    for c in naturals:
        if c[1] <= 14:
            by_sr.add((c[2], c[1]))
    scores: Dict[int, int] = {}
    for c in naturals:
        if c[1] > 14:
            scores[c[0]] = 0
            continue
        nb = 0
        r = c[1]
        s = c[2]
        for d in (-4, -3, -2, -1, 1, 2, 3, 4):
            nr = r + d
            if nr == 1:
                nr = 14
            if 2 <= nr <= 14 and (s, nr) in by_sr:
                nb += 1
        scores[c[0]] = nb
    return scores


def _pick_copies(rank_cards: List[Card], count: int, aff: Dict[int, int]) -> List[Card]:
    if len(rank_cards) <= count:
        return rank_cards[:count]
    return sorted(rank_cards, key=lambda c: aff.get(c[0], 0))[:count]


def generate_legal_moves(hand: List[Card], target: Optional[Combo], level: int) -> List[Combo]:
    if not hand:
        return []
    wilds = [c for c in hand if is_wild(c, level)]
    naturals = [c for c in hand if not is_wild(c, level)]
    w_count = len(wilds)
    aff = _compute_flush_affinity(naturals)

    by_rank: Dict[int, List[Card]] = {}
    for c in naturals:
        by_rank.setdefault(c[1], []).append(c)

    moves: List[Combo] = []
    seen = set()

    def add_move(combo: Combo) -> None:
        if not can_beat(combo, target):
            return
        w_used = sum(1 for c in combo.cards if is_wild(c, level))
        key = (combo.type, combo.primary_rank, combo.secondary_rank, combo.flush_suit, w_used)
        if key not in seen:
            seen.add(key)
            moves.append(combo)

    def want_ord(t: str) -> bool:
        return target is None or (target.bomb_tier == 0 and target.type == t)

    # 1. SINGLE
    if want_ord("SINGLE"):
        for r, cards in by_rank.items():
            picked = _pick_copies(cards, 1, aff)
            add_move(Combo("SINGLE", tuple(picked), level_order_value(r, level), r, 0))
        if w_count > 0 and level not in by_rank:
            add_move(Combo("SINGLE", (wilds[0],), level_order_value(level, level), level, 0))

    # 2. PAIR
    if want_ord("PAIR"):
        for r, cards in by_rank.items():
            if len(cards) >= 2:
                picked = _pick_copies(cards, 2, aff)
                add_move(Combo("PAIR", tuple(picked), level_order_value(r, level), r, 0))
            elif len(cards) == 1 and w_count >= 1 and r <= 14:
                add_move(Combo("PAIR", (cards[0], wilds[0]), level_order_value(r, level), r, 0))
        if w_count == 2:
            add_move(Combo("PAIR", (wilds[0], wilds[1]), level_order_value(level, level), level, 0))

    # 3. TRIPLE
    if want_ord("TRIPLE"):
        for r, cards in by_rank.items():
            if r > 14:
                continue
            need = max(0, 3 - len(cards))
            if need <= w_count:
                picked = _pick_copies(cards, min(3, len(cards)), aff) + wilds[:need]
                add_move(Combo("TRIPLE", tuple(picked), level_order_value(r, level), r, 0))

    # 4. FULL_HOUSE
    if want_ord("FULL_HOUSE"):
        triples = []
        pairs = []
        for r, cards in by_rank.items():
            if r <= 14:
                need_t = max(0, 3 - len(cards))
                if need_t <= w_count:
                    triples.append((r, min(3, len(cards)), need_t))
            need_p = max(0, 2 - len(cards))
            if need_p == 0 or (need_p <= w_count and r <= 14):
                pairs.append((r, min(2, len(cards)), need_p))
        pairs.sort(key=lambda x: (x[2], level_order_value(x[0], level)))

        for tr_r, tr_nat, tr_w in triples:
            tr_val = level_order_value(tr_r, level)
            if target is not None and target.type == "FULL_HOUSE" and tr_val <= target.primary_rank:
                continue
            added = 0
            for pr_r, pr_nat, pr_w in pairs:
                if pr_r == tr_r or tr_w + pr_w > w_count:
                    continue
                if pr_w > 0 and added >= 2:
                    continue
                t_cards = _pick_copies(by_rank[tr_r], tr_nat, aff)
                p_cards = _pick_copies(by_rank[pr_r], pr_nat, aff)
                u_wilds = wilds[: tr_w + pr_w]
                add_move(
                    Combo("FULL_HOUSE", tuple(t_cards + p_cards + u_wilds), tr_val, tr_r, 0, pr_r)
                )
                added += 1
                if added >= 4:
                    break

    # 5. STRAIGHT
    if want_ord("STRAIGHT"):
        for ranks, top_r in SEQ_WIN_5:
            if target is not None and target.type == "STRAIGHT" and top_r <= target.primary_rank:
                continue
            missing = [r for r in ranks if r not in by_rank]
            if len(missing) > w_count:
                continue
            present = [r for r in ranks if r in by_rank]
            picked = [_pick_copies(by_rank[r], 1, aff)[0] for r in present]
            if not missing:
                suits = {c[2] for c in picked}
                if len(suits) == 1:
                    swapped = False
                    s0 = picked[0][2]
                    for i, r in enumerate(present):
                        alt = next((c for c in by_rank[r] if c[2] != s0), None)
                        if alt is not None:
                            picked[i] = alt
                            swapped = True
                            break
                    if not swapped:
                        continue
            u_wilds = wilds[: len(missing)]
            add_move(Combo("STRAIGHT", tuple(picked + u_wilds), top_r, top_r, 0))

    # 6. TUBE
    if want_ord("TUBE"):
        for ranks, top_r in SEQ_WIN_3:
            if target is not None and target.type == "TUBE" and top_r <= target.primary_rank:
                continue
            w_need = sum(2 - min(2, len(by_rank.get(r, ()))) for r in ranks)
            if w_need > w_count:
                continue
            picked: List[Card] = []
            wi = 0
            for r in ranks:
                lst = by_rank.get(r, [])
                take = min(2, len(lst))
                picked.extend(_pick_copies(lst, take, aff))
                for _ in range(take, 2):
                    picked.append(wilds[wi])
                    wi += 1
            add_move(Combo("TUBE", tuple(picked), top_r, top_r, 0))

    # 7. PLATE
    if want_ord("PLATE"):
        for ranks, top_r in SEQ_WIN_2:
            if target is not None and target.type == "PLATE" and top_r <= target.primary_rank:
                continue
            w_need = sum(3 - min(3, len(by_rank.get(r, ()))) for r in ranks)
            if w_need > w_count:
                continue
            picked = []
            wi = 0
            for r in ranks:
                lst = by_rank.get(r, [])
                take = min(3, len(lst))
                picked.extend(_pick_copies(lst, take, aff))
                for _ in range(take, 3):
                    picked.append(wilds[wi])
                    wi += 1
            add_move(Combo("PLATE", tuple(picked), top_r, top_r, 0))

    # BOMBS (4..10)
    for r, cards in by_rank.items():
        if r > 14:
            continue
        max_n = min(10, len(cards) + w_count)
        for sz in range(4, max_n + 1):
            b_type = f"BOMB_{sz}"
            tier = BOMB_TIER[b_type]
            if target is not None and target.bomb_tier > tier:
                continue
            p_rank = level_order_value(r, level)
            if target is not None and target.bomb_tier == tier and p_rank <= target.primary_rank:
                continue
            nat_take = min(sz, len(cards))
            w_need = sz - nat_take
            picked = _pick_copies(cards, nat_take, aff) + wilds[:w_need]
            add_move(Combo(b_type, tuple(picked), p_rank, r, tier))

    # STRAIGHT FLUSH
    if target is None or target.bomb_tier <= BOMB_TIER["STRAIGHT_FLUSH"]:
        for suit in SUITS:
            sr_map: Dict[int, Card] = {}
            for c in naturals:
                if c[2] == suit and c[1] <= 14 and c[1] not in sr_map:
                    sr_map[c[1]] = c
            for ranks, top_r in SEQ_WIN_5:
                if target is not None and target.bomb_tier == 3 and top_r <= target.primary_rank:
                    continue
                picked = []
                miss = 0
                for r in ranks:
                    if r in sr_map:
                        picked.append(sr_map[r])
                    else:
                        miss += 1
                if miss <= w_count:
                    add_move(
                        Combo(
                            "STRAIGHT_FLUSH",
                            tuple(picked + wilds[:miss]),
                            top_r,
                            top_r,
                            3,
                            None,
                            suit,
                        )
                    )

    # FOUR JOKERS
    bjs = by_rank.get(15, [])
    rjs = by_rank.get(16, [])
    if len(bjs) == 2 and len(rjs) == 2:
        add_move(Combo("FOUR_JOKERS", tuple(bjs + rjs), 16, 16, 9))

    return moves


class HandSimulator:
    """Single Pagat Guan Dan hand simulator returning team scores (+4/+2/+1/-1/-2/-4) and outcome index."""

    def __init__(self, level: Optional[int] = None, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()
        self.level = level if level is not None else self.rng.randint(2, 14)
        deck = create_deck()
        self.rng.shuffle(deck)
        self.hands: List[List[Card]] = [deck[i::4] for i in range(4)]
        self.current_turn: int = self.rng.randint(0, 3)
        self.trick_number: int = 1
        self.last_combo: Optional[Combo] = None
        self.last_combo_seat: Optional[int] = None
        self.consecutive_passes: int = 0
        self.finish_order: List[int] = []
        self.played_cards: List[Card] = []
        self.history: List[PlayRecord] = []
        self.done: bool = False
        self.winner_team: Optional[int] = None
        self.win_type: Optional[str] = None

    def step(self, action: Optional[Combo]) -> bool:
        seat = self.current_turn
        if action is None:
            self.consecutive_passes += 1
            self.history.append(PlayRecord(seat, None, self.trick_number, len(self.hands[seat])))
        else:
            used = {c[0] for c in action.cards}
            self.hands[seat] = [c for c in self.hands[seat] if c[0] not in used]
            self.played_cards.extend(action.cards)
            self.last_combo = action
            self.last_combo_seat = seat
            self.consecutive_passes = 0
            self.history.append(PlayRecord(seat, action, self.trick_number, len(self.hands[seat])))
            if not self.hands[seat] and seat not in self.finish_order:
                self.finish_order.append(seat)

            t0_out = len(self.hands[0]) == 0 and len(self.hands[2]) == 0
            t1_out = len(self.hands[1]) == 0 and len(self.hands[3]) == 0
            if t0_out or t1_out:
                rem = [s for s in range(4) if s not in self.finish_order]
                rem.sort(key=lambda s: (len(self.hands[s]), s))
                self.finish_order.extend(rem)
                first = self.finish_order[0]
                self.winner_team = first % 2
                p_pos = self.finish_order.index((first + 2) % 4)
                self.win_type = "1-2" if p_pos == 1 else ("1-3" if p_pos == 2 else "1-4")
                self.done = True
                return True

        # Advance turn CCW
        passes = self.consecutive_passes
        cand = (seat + 1) % 4
        for _ in range(4):
            if passes >= 3:
                w = self.last_combo_seat
                assert w is not None
                leader = w if len(self.hands[w]) > 0 else (w + 2) % 4
                self.current_turn = leader
                self.trick_number += 1
                self.last_combo = None
                self.last_combo_seat = None
                self.consecutive_passes = 0
                return False
            if len(self.hands[cand]) > 0:
                if cand == self.last_combo_seat:
                    self.current_turn = cand
                    self.trick_number += 1
                    self.last_combo = None
                    self.last_combo_seat = None
                    self.consecutive_passes = 0
                    return False
                self.current_turn = cand
                self.consecutive_passes = passes
                return False
            passes += 1
            cand = (cand + 1) % 4

        w = self.last_combo_seat
        assert w is not None
        self.current_turn = w if len(self.hands[w]) > 0 else (w + 2) % 4
        self.trick_number += 1
        self.last_combo = None
        self.last_combo_seat = None
        self.consecutive_passes = 0
        return False

    def team_outcome(self, team: int) -> Tuple[float, int]:
        """Return (pagat_level_payoff in [-4, 4], outcome_class in 0..5)."""
        assert self.done and self.winner_team is not None and self.win_type is not None
        won = team == self.winner_team
        if won:
            if self.win_type == "1-2":
                return 4.0, 0
            if self.win_type == "1-3":
                return 2.0, 1
            return 1.0, 2
        else:
            if self.win_type == "1-4":
                return -1.0, 3
            if self.win_type == "1-3":
                return -2.0, 4
            return -4.0, 5
