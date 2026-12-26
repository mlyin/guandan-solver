import {
  Card,
  CardRank,
  Combo,
  ComboType,
  HandPartition,
  LevelRank,
  PAGAT_MAIN_RULES,
  RulesConfig,
} from './types.js';
import {
  formatRank,
  isWildCard,
  levelOrderValue,
  SUIT_SYMBOLS,
  SUITS,
} from './rules.js';
import { BOMB_TIER } from './combinations.js';

/**
 * Fast, deterministic Hand Decomposition & Wildcard Optimizer for Guan Dan.
 * Evaluates structured ways to group a hand into minimal turns while preserving bombs,
 * straight flushes, plates, tubes, straights, and full houses.
 * Designed to match `ml/features.py` 1:1 so TypeScript and Python produce identical features.
 */
export function partitionHand(
  hand: Card[],
  level: LevelRank,
  rules: RulesConfig = PAGAT_MAIN_RULES
): HandPartition {
  if (hand.length === 0) {
    return {
      groups: [],
      turns: 0,
      bombs: 0,
      controlCount: 0,
      singlesCount: 0,
      score: 10,
      strength: 1,
    };
  }

  const wilds = hand.filter((c) => isWildCard(c, level));
  const naturals = hand.filter((c) => !isWildCard(c, level));

  // Try greedy-structured decomposition variants and pick the highest-scoring partition:
  // Variant 0: Extract Bombs & Straight Flushes first, then Plates/Tubes/Straights, then Full Houses
  // Variant 1: Extract Straight Flushes first, then N-Bombs, then Straights/Tubes/Plates, then Full Houses
  // Variant 2: Keep 4-bombs, prioritize Straight/Tube/Plate before triples
  const candidates: HandPartition[] = [
    decomposeStrategy(naturals, wilds, level, rules, 'bombs_first'),
    decomposeStrategy(naturals, wilds, level, rules, 'sf_first'),
  ];

  // If wild cards exist, also try explicitly assigning wilds to upgrade a 3->4 bomb or 4->5 bomb or straight flush
  if (wilds.length > 0) {
    candidates.push(decomposeStrategy(naturals, wilds, level, rules, 'wild_bomb_boost'));
  }

  candidates.sort((a, b) => b.score - a.score);
  return candidates[0];
}

function decomposeStrategy(
  initNaturals: Card[],
  initWilds: Card[],
  level: LevelRank,
  rules: RulesConfig,
  mode: 'bombs_first' | 'sf_first' | 'wild_bomb_boost'
): HandPartition {
  let rem = initNaturals.slice();
  let remWilds = initWilds.slice();
  const groups: Combo[] = [];

  const removeCards = (used: Card[]) => {
    const ids = new Set(used.map((c) => c.id));
    rem = rem.filter((c) => !ids.has(c.id));
    remWilds = remWilds.filter((c) => !ids.has(c.id));
  };

  // 1. Four-Joker Bomb (always extract!)
  const bjs = rem.filter((c) => c.rank === 15);
  const rjs = rem.filter((c) => c.rank === 16);
  if (bjs.length === 2 && rjs.length === 2) {
    const cards = [...bjs, ...rjs];
    groups.push({
      type: 'FOUR_JOKERS',
      cards,
      primaryRank: 16,
      declaredRank: 16,
      bombTier: BOMB_TIER.FOUR_JOKERS,
      wildAssignments: [],
      label: 'Four-Joker Bomb',
    });
    removeCards(cards);
  }

  // Helper: extract Straight Flushes (exact 5 natural or 4 natural + 1 wild)
  const extractStraightFlushes = (allowWild: boolean) => {
    const windows = getSeqWindows5(rules.acesHighOnly);
    let found = true;
    while (found) {
      found = false;
      for (const suit of SUITS) {
        const suitMap = new Map<CardRank, Card[]>();
        for (const c of rem) {
          if (c.suit === suit && c.rank <= 14) {
            const arr = suitMap.get(c.rank);
            if (arr) arr.push(c);
            else suitMap.set(c.rank, [c]);
          }
        }
        // Prefer high-to-low windows
        for (let wi = windows.length - 1; wi >= 0; wi--) {
          const win = windows[wi];
          const picked: Card[] = [];
          const missing: CardRank[] = [];
          for (const r of win.ranks) {
            const arr = suitMap.get(r);
            if (arr && arr.length > 0) picked.push(arr[0]);
            else missing.push(r);
          }
          if (missing.length === 0 || (allowWild && missing.length <= remWilds.length && missing.length === 1)) {
            const usedWilds = remWilds.slice(0, missing.length);
            const allCards = [...picked, ...usedWilds];
            const low = win.topRank === 5 ? 'A' : formatRank(win.topRank - 4);
            groups.push({
              type: 'STRAIGHT_FLUSH',
              cards: allCards,
              primaryRank: win.topRank,
              declaredRank: win.topRank,
              flushSuit: suit,
              bombTier: BOMB_TIER.STRAIGHT_FLUSH,
              wildAssignments: usedWilds.map((w, idx) => ({
                cardId: w.id,
                asRank: missing[idx],
                asSuit: suit,
              })),
              label: `Straight Flush ${low}–${formatRank(win.topRank)}${SUIT_SYMBOLS[suit]}`,
            });
            removeCards(allCards);
            found = true;
            break;
          }
        }
        if (found) break;
      }
    }
  };

  // Helper: extract N-of-a-kind natural bombs (4..8)
  const extractNaturalBombs = () => {
    const byRank = groupByRank(rem);
    const ranks = Array.from(byRank.keys())
      .filter((r) => r <= 14)
      .sort((a, b) => levelOrderValue(b, level) - levelOrderValue(a, level));
    for (const r of ranks) {
      const list = byRank.get(r)!;
      if (list.length >= 4) {
        const sz = Math.min(list.length, rules.maxBombSize);
        const cards = list.slice(0, sz);
        const bType = `BOMB_${sz}` as ComboType;
        groups.push({
          type: bType,
          cards,
          primaryRank: levelOrderValue(r, level),
          declaredRank: r,
          bombTier: BOMB_TIER[bType],
          wildAssignments: [],
          label: `${sz}-Bomb of ${formatRank(r)}s`,
        });
        removeCards(cards);
      }
    }
  };

  if (mode === 'sf_first') {
    extractStraightFlushes(true);
    extractNaturalBombs();
  } else if (mode === 'wild_bomb_boost') {
    extractStraightFlushes(false);
    // Boost strongest 3-of-a-kind or 4/5-of-a-kind with wilds into bigger bombs!
    const byRank = groupByRank(rem);
    const candidates3Plus = Array.from(byRank.entries())
      .filter(([r, arr]) => r <= 14 && arr.length >= 3)
      .sort(
        (a, b) =>
          b[1].length - a[1].length ||
          levelOrderValue(b[0], level) - levelOrderValue(a[0], level)
      );
    for (const [r, arr] of candidates3Plus) {
      if (remWilds.length > 0 && arr.length + remWilds.length <= rules.maxBombSize) {
        const useW = arr.length === 3 ? 1 : remWilds.length;
        const usedWilds = remWilds.slice(0, useW);
        const cards = [...arr, ...usedWilds];
        const sz = cards.length;
        if (sz >= 4) {
          const bType = `BOMB_${sz}` as ComboType;
          groups.push({
            type: bType,
            cards,
            primaryRank: levelOrderValue(r, level),
            declaredRank: r,
            bombTier: BOMB_TIER[bType],
            wildAssignments: usedWilds.map((w) => ({ cardId: w.id, asRank: r })),
            label: `${sz}-Bomb of ${formatRank(r)}s`,
          });
          removeCards(cards);
        }
      }
    }
    extractNaturalBombs();
    extractStraightFlushes(true);
  } else {
    // bombs_first
    extractNaturalBombs();
    extractStraightFlushes(true);
  }

  // 3. Extract Natural Plates (2 consecutive triples, not level cards if level is high)
  {
    const windows = getSeqWindows2(rules.acesHighOnly);
    let found = true;
    while (found) {
      found = false;
      const byRank = groupByRank(rem);
      for (const win of windows) {
        const [r1, r2] = win.ranks;
        if ((byRank.get(r1)?.length ?? 0) === 3 && (byRank.get(r2)?.length ?? 0) === 3) {
          const cards = [...byRank.get(r1)!, ...byRank.get(r2)!];
          const low = win.topRank === 2 ? 'A' : formatRank(win.topRank - 1);
          groups.push({
            type: 'PLATE',
            cards,
            primaryRank: win.topRank,
            declaredRank: win.topRank,
            bombTier: 0,
            wildAssignments: [],
            label: `Plate ${low}–${formatRank(win.topRank)}`,
          });
          removeCards(cards);
          found = true;
          break;
        }
      }
    }
  }

  // 4. Extract Natural Tubes (3 consecutive pairs)
  {
    const windows = getSeqWindows3(rules.acesHighOnly);
    let found = true;
    while (found) {
      found = false;
      const byRank = groupByRank(rem);
      for (const win of windows) {
        const [r1, r2, r3] = win.ranks;
        if (
          (byRank.get(r1)?.length ?? 0) === 2 &&
          (byRank.get(r2)?.length ?? 0) === 2 &&
          (byRank.get(r3)?.length ?? 0) === 2
        ) {
          const cards = [...byRank.get(r1)!, ...byRank.get(r2)!, ...byRank.get(r3)!];
          const low = win.topRank === 3 ? 'A' : formatRank(win.topRank - 2);
          groups.push({
            type: 'TUBE',
            cards,
            primaryRank: win.topRank,
            declaredRank: win.topRank,
            bombTier: 0,
            wildAssignments: [],
            label: `Tube ${low}–${formatRank(win.topRank)}`,
          });
          removeCards(cards);
          found = true;
          break;
        }
      }
    }
  }

  // 5. Extract Natural Straights (prefer consuming singles/dangling cards, avoid breaking triples)
  {
    const windows = getSeqWindows5(rules.acesHighOnly);
    let found = true;
    while (found) {
      found = false;
      const byRank = groupByRank(rem);
      let bestWin: { ranks: CardRank[]; topRank: number; singleScore: number } | null = null;
      for (const win of windows) {
        let ok = true;
        let singleScore = 0;
        for (const r of win.ranks) {
          const cnt = byRank.get(r)?.length ?? 0;
          if (cnt === 0) {
            ok = false;
            break;
          }
          if (cnt === 1) singleScore += 3;
          else if (cnt === 2) singleScore += 0.5;
          else singleScore -= 2; // Penalize breaking a triple
        }
        if (ok && singleScore >= 4) {
          if (!bestWin || singleScore > bestWin.singleScore) {
            bestWin = { ...win, singleScore };
          }
        }
      }
      if (bestWin) {
        const cards = bestWin.ranks.map((r) => byRank.get(r)![0]);
        const suits = new Set(cards.map((c) => c.suit));
        const isSF = suits.size === 1;
        const low = bestWin.topRank === 5 ? 'A' : formatRank(bestWin.topRank - 4);
        groups.push({
          type: isSF ? 'STRAIGHT_FLUSH' : 'STRAIGHT',
          cards,
          primaryRank: bestWin.topRank,
          declaredRank: bestWin.topRank,
          flushSuit: isSF ? cards[0].suit : undefined,
          bombTier: isSF ? BOMB_TIER.STRAIGHT_FLUSH : 0,
          wildAssignments: [],
          label: isSF
            ? `Straight Flush ${low}–${formatRank(bestWin.topRank)}${SUIT_SYMBOLS[cards[0].suit]}`
            : `Straight ${low}–${formatRank(bestWin.topRank)}`,
        });
        removeCards(cards);
        found = true;
      }
    }
  }

  // 6. Use any remaining wild cards to eliminate high-value gaps (make 4-bomb from triple, or pair high single, or complete straight)
  if (remWilds.length > 0) {
    const byRank = groupByRank(rem);
    // Upgrade highest triple to 4-bomb
    const triples = Array.from(byRank.entries())
      .filter(([r, arr]) => r <= 14 && arr.length === 3)
      .sort((a, b) => levelOrderValue(b[0], level) - levelOrderValue(a[0], level));
    for (const [r, arr] of triples) {
      if (remWilds.length === 0) break;
      const w = remWilds[0];
      const cards = [...arr, w];
      groups.push({
        type: 'BOMB_4',
        cards,
        primaryRank: levelOrderValue(r, level),
        declaredRank: r,
        bombTier: BOMB_TIER.BOMB_4,
        wildAssignments: [{ cardId: w.id, asRank: r }],
        label: `4-Bomb of ${formatRank(r)}s`,
      });
      removeCards(cards);
    }
  }

  // 7. Pair up Triples + low Pairs into Full Houses, then remaining Triples, Pairs, Singles
  const byRank = groupByRank(rem);
  const triples: CardRank[] = [];
  const pairs: CardRank[] = [];
  const singles: CardRank[] = [];

  for (const [r, arr] of byRank) {
    if (arr.length === 3 && r <= 14) triples.push(r);
    else if (arr.length === 2) pairs.push(r);
    else if (arr.length === 1) singles.push(r);
    else if (arr.length >= 4 && r <= 14) {
      // Fallback bomb
      const sz = Math.min(arr.length, rules.maxBombSize);
      const bType = `BOMB_${sz}` as ComboType;
      groups.push({
        type: bType,
        cards: arr.slice(0, sz),
        primaryRank: levelOrderValue(r, level),
        declaredRank: r,
        bombTier: BOMB_TIER[bType],
        wildAssignments: [],
        label: `${sz}-Bomb of ${formatRank(r)}s`,
      });
    }
  }

  // If 2 wilds left -> pair of level cards; if 1 wild left -> pair with highest non-joker single (or keep as level single)
  if (remWilds.length === 2) {
    groups.push({
      type: 'PAIR',
      cards: [remWilds[0], remWilds[1]],
      primaryRank: levelOrderValue(level, level),
      declaredRank: level,
      bombTier: 0,
      wildAssignments: remWilds.map((w) => ({ cardId: w.id, asRank: level })),
      label: `Pair ${formatRank(level)}${formatRank(level)}`,
    });
    remWilds = [];
  } else if (remWilds.length === 1) {
    const nonJokerSingles = singles
      .filter((r) => r <= 14)
      .sort((a, b) => levelOrderValue(b, level) - levelOrderValue(a, level));
    if (nonJokerSingles.length > 0 && levelOrderValue(nonJokerSingles[0], level) >= 11) {
      const r = nonJokerSingles[0];
      const idx = singles.indexOf(r);
      singles.splice(idx, 1);
      const card = byRank.get(r)![0];
      groups.push({
        type: 'PAIR',
        cards: [card, remWilds[0]],
        primaryRank: levelOrderValue(r, level),
        declaredRank: r,
        bombTier: 0,
        wildAssignments: [{ cardId: remWilds[0].id, asRank: r }],
        label: `Pair ${formatRank(r)}${formatRank(r)}`,
      });
      remWilds = [];
    } else {
      groups.push({
        type: 'SINGLE',
        cards: [remWilds[0]],
        primaryRank: levelOrderValue(level, level),
        declaredRank: level,
        bombTier: 0,
        wildAssignments: [],
        label: `Single ${formatRank(level)} (Wild)`,
      });
      remWilds = [];
    }
  }

  // Sort triples high-to-low, pairs low-to-high (attach low pairs to triples for Full Houses, spare high pairs like Jokers/Level/Aces!)
  triples.sort((a, b) => levelOrderValue(b, level) - levelOrderValue(a, level));
  pairs.sort((a, b) => levelOrderValue(a, level) - levelOrderValue(b, level));

  const usedPairs = new Set<CardRank>();
  for (const tr of triples) {
    const attachable = pairs.find(
      (pr) => !usedPairs.has(pr) && levelOrderValue(pr, level) <= 12
    );
    if (attachable !== undefined) {
      usedPairs.add(attachable);
      const cards = [...byRank.get(tr)!, ...byRank.get(attachable)!];
      groups.push({
        type: 'FULL_HOUSE',
        cards,
        primaryRank: levelOrderValue(tr, level),
        declaredRank: tr,
        secondaryRank: attachable,
        bombTier: 0,
        wildAssignments: [],
        label: `Full House ${formatRank(tr)}s over ${formatRank(attachable)}s`,
      });
    } else {
      const cards = byRank.get(tr)!;
      groups.push({
        type: 'TRIPLE',
        cards,
        primaryRank: levelOrderValue(tr, level),
        declaredRank: tr,
        bombTier: 0,
        wildAssignments: [],
        label: `Triple ${formatRank(tr)}${formatRank(tr)}${formatRank(tr)}`,
      });
    }
  }

  for (const pr of pairs) {
    if (usedPairs.has(pr)) continue;
    const cards = byRank.get(pr)!;
    groups.push({
      type: 'PAIR',
      cards,
      primaryRank: levelOrderValue(pr, level),
      declaredRank: pr,
      bombTier: 0,
      wildAssignments: [],
      label: `Pair ${formatRank(pr)}${formatRank(pr)}`,
    });
  }

  singles.sort((a, b) => levelOrderValue(b, level) - levelOrderValue(a, level));
  for (const sr of singles) {
    const cards = byRank.get(sr)!;
    groups.push({
      type: 'SINGLE',
      cards,
      primaryRank: levelOrderValue(sr, level),
      declaredRank: sr,
      bombTier: 0,
      wildAssignments: [],
      label: `Single ${formatRank(sr)}`,
    });
  }

  return scorePartition(groups);
}

function scorePartition(groups: Combo[]): HandPartition {
  const turns = groups.length;
  let bombs = 0;
  let bombPower = 0;
  let controlCount = 0;
  let singlesCount = 0;

  for (const g of groups) {
    if (g.bombTier > 0) {
      bombs++;
      bombPower += 2.2 + g.bombTier * 0.65;
      controlCount++;
    } else if (g.type === 'SINGLE') {
      if (g.primaryRank >= 14) controlCount++; // Level, BJ, RJ
      else if (g.primaryRank === 13) controlCount += 0.5; // Ace
      if (g.primaryRank <= 10) singlesCount++;
    } else if (g.type === 'PAIR') {
      if (g.primaryRank >= 14) controlCount++;
      else if (g.primaryRank === 13) controlCount += 0.5;
    } else if (g.type === 'TRIPLE' || g.type === 'FULL_HOUSE') {
      if (g.primaryRank >= 13) controlCount++;
    } else if (g.type === 'STRAIGHT' || g.type === 'TUBE' || g.type === 'PLATE') {
      if (g.primaryRank >= 13) controlCount += 0.7;
    }
  }

  // Higher score = fewer turns, more bomb power, more control, fewer dangling low singles
  const score =
    12.0 - turns * 1.15 + bombPower + controlCount * 0.85 - singlesCount * 0.45;

  // Sigmoid-like normalized hand strength in [0, 1]
  const strength = 1 / (1 + Math.exp(-(score - 2.5) / 3.5));

  return {
    groups,
    turns,
    bombs,
    controlCount: Math.round(controlCount * 10) / 10,
    singlesCount,
    score: Math.round(score * 1000) / 1000,
    strength: Math.round(strength * 10000) / 10000,
  };
}

function groupByRank(cards: Card[]): Map<CardRank, Card[]> {
  const map = new Map<CardRank, Card[]>();
  for (const c of cards) {
    const arr = map.get(c.rank);
    if (arr) arr.push(c);
    else map.set(c.rank, [c]);
  }
  return map;
}

function getSeqWindows5(acesHighOnly: boolean) {
  const out: { ranks: CardRank[]; topRank: number }[] = [];
  if (!acesHighOnly) out.push({ ranks: [14, 2, 3, 4, 5], topRank: 5 });
  for (let s = 2; s <= 10; s++) {
    out.push({
      ranks: [s, s + 1, s + 2, s + 3, s + 4] as CardRank[],
      topRank: s + 4,
    });
  }
  return out;
}

function getSeqWindows3(acesHighOnly: boolean) {
  const out: { ranks: CardRank[]; topRank: number }[] = [];
  if (!acesHighOnly) out.push({ ranks: [14, 2, 3], topRank: 3 });
  for (let s = 2; s <= 12; s++) {
    out.push({ ranks: [s, s + 1, s + 2] as CardRank[], topRank: s + 2 });
  }
  return out;
}

function getSeqWindows2(acesHighOnly: boolean) {
  const out: { ranks: CardRank[]; topRank: number }[] = [];
  if (!acesHighOnly) out.push({ ranks: [14, 2], topRank: 2 });
  for (let s = 2; s <= 13; s++) {
    out.push({ ranks: [s, s + 1] as CardRank[], topRank: s + 1 });
  }
  return out;
}
