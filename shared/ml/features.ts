import {
  Card,
  Combo,
  ComboType,
  HandPartition,
  LevelRank,
  PAGAT_MAIN_RULES,
  PlayRecord,
  RulesConfig,
  Seat,
} from '../types.js';
import {
  isWildCard,
  levelOrderValue,
  nextSeatCCW,
  partnerSeat,
  prevSeatCCW,
} from '../rules.js';
import { partitionHand } from '../partition.js';

export const FEATURE_DIM = 128;

const ORDINARY_TYPES: ComboType[] = [
  'SINGLE',
  'PAIR',
  'TRIPLE',
  'FULL_HOUSE',
  'STRAIGHT',
  'TUBE',
  'PLATE',
];

export interface PassBeliefs {
  /** Minimum opponent non-bomb single primaryRank passed by each seat (16 = no pass observed / neutral) */
  passedSingleRank: [number, number, number, number];
  /** Minimum opponent non-bomb pair primaryRank passed by each seat (16 = no pass observed / neutral) */
  passedPairRank: [number, number, number, number];
  /** True if seat currently has 2 cards and passed an opponent's non-bomb single while at 2 cards */
  likelyPair2: [boolean, boolean, boolean, boolean];
}

export interface FeatureContext {
  seat: Seat;
  hand: Card[];
  level: LevelRank;
  handCounts: [number, number, number, number];
  lastCombo: Combo | null;
  lastComboSeat: Seat | null;
  playedCards: Card[];
  finishOrder: Seat[];
  /** Optional play history of the current hand for Block I pass-history belief signals (120..127) */
  history?: PlayRecord[];
  /** Optional precomputed pass beliefs (avoids rescanning history across candidate actions) */
  passBeliefs?: PassBeliefs;
  rules?: RulesConfig;
  /** Optional precomputed hand partition before action (saves redundant work) */
  beforePartition?: HandPartition;
}

/**
 * Compute continuous bomb power and maximum bomb tier from a hand partition.
 * Uses exact binary-representable weights (1.0 + 0.625 * (tier - 1)) so TypeScript and Python
 * produce bit-identical Float32 features:
 *   Tier 1 (4-Bomb)=1.0, Tier 2 (5-Bomb)=1.625, Tier 3 (Straight Flush)=2.25,
 *   Tier 4 (6-Bomb)=2.875, ..., Tier 9 (Four Jokers)=6.0.
 */
export function computePartitionBombStats(part: HandPartition): {
  bombPower: number;
  maxBombTier: number;
} {
  let bombPower = 0;
  let maxBombTier = 0;
  for (const g of part.groups) {
    if (g.bombTier > 0) {
      bombPower += 1.0 + 0.625 * (g.bombTier - 1);
      if (g.bombTier > maxBombTier) {
        maxBombTier = g.bombTier;
      }
    }
  }
  return { bombPower, maxBombTier };
}

/**
 * Extract per-seat pass-history belief signals from play history.
 * Defaults cleanly to neutral values (ceilings = 16, likelyPair2 = false) when history is omitted or empty.
 */
export function extractPassBeliefs(
  history: PlayRecord[] | undefined,
  handCounts: [number, number, number, number]
): PassBeliefs {
  const passedSingleRank: [number, number, number, number] = [16, 16, 16, 16];
  const passedPairRank: [number, number, number, number] = [16, 16, 16, 16];
  const likelyPair2: [boolean, boolean, boolean, boolean] = [false, false, false, false];

  if (!history || history.length === 0) {
    return { passedSingleRank, passedPairRank, likelyPair2 };
  }

  let activeCombo: Combo | null = null;
  let activeSeat: Seat | null = null;
  let activeTrick = -1;

  for (const rec of history) {
    if (rec.trickNumber !== activeTrick) {
      activeCombo = null;
      activeSeat = null;
      activeTrick = rec.trickNumber;
    }
    if (rec.combo !== null) {
      activeCombo = rec.combo;
      activeSeat = rec.seat;
    } else if (activeCombo !== null && activeSeat !== null) {
      const yieldedToPartner = (rec.seat % 2) === (activeSeat % 2);
      if (!yieldedToPartner && activeCombo.bombTier === 0) {
        if (activeCombo.type === 'SINGLE') {
          if (activeCombo.primaryRank < passedSingleRank[rec.seat]) {
            passedSingleRank[rec.seat] = activeCombo.primaryRank;
          }
          if (handCounts[rec.seat] === 2 && rec.remainingAfter === 2) {
            likelyPair2[rec.seat] = true;
          }
        } else if (activeCombo.type === 'PAIR') {
          if (activeCombo.primaryRank < passedPairRank[rec.seat]) {
            passedPairRank[rec.seat] = activeCombo.primaryRank;
          }
        }
      }
    }
  }

  return { passedSingleRank, passedPairRank, likelyPair2 };
}

/**
 * Compute the 128-dimensional state-action feature vector (DanZero-v3).
 * Kept 1:1 identical with `ml/features.py` so PyTorch-trained weights
 * produce exact matching scores in TypeScript/Browser.
 */
export function extractStateActionFeatures(
  ctx: FeatureContext,
  action: Combo | null,
  afterPartitionOverride?: HandPartition
): Float32Array {
  const f = new Float32Array(FEATURE_DIM);
  const rules = ctx.rules ?? PAGAT_MAIN_RULES;
  const { seat, hand, level, handCounts, lastCombo, lastComboSeat, playedCards, finishOrder } = ctx;

  // --- Block A (0..14): My hand rank histogram in level order (2..16) ---
  const myCounts = new Int32Array(15); // index = lv - 2
  let wildsInHand = 0;
  for (const c of hand) {
    const lv = levelOrderValue(c.rank, level);
    myCounts[lv - 2]++;
    if (isWildCard(c, level)) wildsInHand++;
  }
  for (let i = 0; i < 15; i++) {
    f[i] = myCounts[i] / 8.0;
  }

  // --- Block B (15..29): Unseen cards rank histogram in level order (2..16) ---
  const unseenCounts = new Int32Array(15);
  for (let i = 0; i < 13; i++) unseenCounts[i] = 8;
  unseenCounts[13] = 2; // BJ (lv=15)
  unseenCounts[14] = 2; // RJ (lv=16)
  for (let i = 0; i < 15; i++) unseenCounts[i] -= myCounts[i];
  for (const c of playedCards) {
    const lv = levelOrderValue(c.rank, level);
    unseenCounts[lv - 2] = Math.max(0, unseenCounts[lv - 2] - 1);
  }
  for (let i = 0; i < 15; i++) {
    f[15 + i] = unseenCounts[i] / 8.0;
  }

  // --- Block C (30..45): Game context & relative seat counts ---
  const pSeat = partnerSeat(seat);
  const rightOpp = nextSeatCCW(seat);
  const leftOpp = prevSeatCCW(seat);
  const myCnt = hand.length;
  const partnerCnt = handCounts[pSeat];
  const rightCnt = handCounts[rightOpp];
  const leftCnt = handCounts[leftOpp];

  const isLeading = lastCombo === null;
  const lastByPartner = !isLeading && lastComboSeat === pSeat;
  const lastByRight = !isLeading && lastComboSeat === rightOpp;
  const lastByLeft = !isLeading && lastComboSeat === leftOpp;
  const activeOppCounts = [rightCnt, leftCnt].filter((c) => c > 0);
  const minOpp = activeOppCounts.length > 0 ? Math.min(...activeOppCounts) : 27;

  f[30] = myCnt / 27.0;
  f[31] = partnerCnt / 27.0;
  f[32] = rightCnt / 27.0;
  f[33] = leftCnt / 27.0;
  f[34] = partnerCnt === 0 ? 1 : 0;
  f[35] = rightCnt === 0 ? 1 : 0;
  f[36] = leftCnt === 0 ? 1 : 0;
  f[37] = isLeading ? 1 : 0;
  f[38] = lastByPartner ? 1 : 0;
  f[39] = lastByRight ? 1 : 0;
  f[40] = lastByLeft ? 1 : 0;
  f[41] = wildsInHand / 2.0;
  f[42] = (level - 2) / 12.0;
  f[43] = minOpp <= 5 ? 1 : 0;
  f[44] = partnerCnt > 0 && partnerCnt <= 5 ? 1 : 0;
  f[45] = minOpp / 27.0;

  // --- Block D (46..55): Target combo encoding ---
  if (lastCombo) {
    const tIdx = ORDINARY_TYPES.indexOf(lastCombo.type);
    if (tIdx >= 0) f[46 + tIdx] = 1;
    f[53] = lastCombo.bombTier > 0 ? 1 : 0;
    f[54] = lastCombo.bombTier / 9.0;
    f[55] = lastCombo.primaryRank / 16.0;
  }

  // --- Block E (56..73): Candidate action encoding ---
  const before = ctx.beforePartition ?? partitionHand(hand, level, rules);
  let after: HandPartition;

  if (action === null) {
    f[56] = 1; // isPass
    after = before;
  } else {
    const aIdx = ORDINARY_TYPES.indexOf(action.type);
    if (aIdx >= 0) f[57 + aIdx] = 1;
    f[64] = action.bombTier > 0 ? 1 : 0;
    f[65] = action.bombTier / 9.0;
    f[66] = action.primaryRank / 16.0;
    f[67] = action.cards.length / 10.0;

    let wildsUsed = 0;
    let usesHighControl = 0;
    let breaksBomb = 0;
    const usedIds = new Set<number>();
    for (const c of action.cards) {
      usedIds.add(c.id);
      if (isWildCard(c, level)) wildsUsed++;
      const lv = levelOrderValue(c.rank, level);
      if (lv >= 14) usesHighControl = 1;
      if (action.bombTier === 0 && !isWildCard(c, level) && myCounts[lv - 2] >= 4) {
        breaksBomb = 1;
      }
    }

    const emptiesHand = action.cards.length === hand.length ? 1 : 0;
    f[68] = wildsUsed / 2.0;
    f[69] = emptiesHand;
    f[70] = breaksBomb;
    f[71] = usesHighControl;
    f[72] = action.secondaryRank ? levelOrderValue(action.secondaryRank as any, level) / 16.0 : 0;

    let isTop = 0;
    if (action.type === 'FOUR_JOKERS') {
      isTop = 1;
    } else if (action.type === 'SINGLE') {
      let higherUnseen = 0;
      for (let lv = action.primaryRank + 1; lv <= 16; lv++) {
        higherUnseen += unseenCounts[lv - 2];
      }
      if (higherUnseen === 0) isTop = 1;
    } else if (action.type === 'PAIR') {
      let higherPairPossible = 0;
      for (let lv = action.primaryRank + 1; lv <= 16; lv++) {
        if (unseenCounts[lv - 2] >= 2) higherPairPossible = 1;
      }
      if (higherPairPossible === 0) isTop = 1;
    } else if (action.type === 'TRIPLE' || action.type === 'FULL_HOUSE') {
      if (action.primaryRank === 14) isTop = 1;
    } else if (action.type === 'STRAIGHT' || action.type === 'TUBE' || action.type === 'PLATE') {
      if (action.primaryRank === 14) isTop = 1;
    }
    f[73] = isTop;

    if (afterPartitionOverride) {
      after = afterPartitionOverride;
    } else {
      const remHand = hand.filter((c) => !usedIds.has(c.id));
      after = partitionHand(remHand, level, rules);
    }
  }

  // --- Block F (74..87): Partition before & after ---
  f[74] = before.turns / 15.0;
  f[75] = after.turns / 15.0;
  f[76] = (before.turns - after.turns) / 4.0;
  f[77] = before.bombs / 4.0;
  f[78] = after.bombs / 4.0;
  f[79] = (after.bombs - before.bombs) / 2.0;
  f[80] = before.controlCount / 8.0;
  f[81] = after.controlCount / 8.0;
  f[82] = before.singlesCount / 10.0;
  f[83] = after.singlesCount / 10.0;
  f[84] = (before.singlesCount - after.singlesCount) / 4.0;
  f[85] = before.strength;
  f[86] = after.strength;
  f[87] = after.strength - before.strength;

  // --- Block G (88..95): Tactical cross-features ---
  const isPass = action === null;
  f[88] = isPass && lastByPartner ? 1 : 0;
  f[89] = !isPass && lastByPartner ? 1 : 0;
  f[90] = !isPass && action.bombTier > 0 && !lastByPartner && minOpp <= 6 ? 1 : 0;
  f[91] = !isPass && action.bombTier > 0 && lastByPartner ? 1 : 0;
  if (!isPass && lastCombo && action.bombTier === 0 && lastCombo.bombTier === 0) {
    f[92] = Math.max(0, action.primaryRank - lastCombo.primaryRank) / 14.0;
  }
  f[93] =
    !isPass &&
    isLeading &&
    partnerCnt > 0 &&
    partnerCnt <= 3 &&
    action.cards.length <= partnerCnt &&
    action.primaryRank <= 9
      ? 1
      : 0;
  const empties = !isPass && action.cards.length === hand.length;
  f[94] = empties && finishOrder.length === 0 ? 1 : 0;
  f[95] = empties && finishOrder.length === 1 && finishOrder[0] === pSeat ? 1 : 0;

  // --- Block H (96..111): DanZero-v2 Card-Counting, Bomb Threat & Endgame Precision ---
  let unseenFourThreats = 0;
  for (let i = 0; i < 13; i++) {
    if (unseenCounts[i] >= 4) unseenFourThreats++;
  }
  f[96] = unseenCounts[14] / 2.0; // Unseen Red Jokers
  f[97] = unseenCounts[13] / 2.0; // Unseen Black Jokers
  f[98] = unseenCounts[12] / 8.0; // Unseen Level Cards (lv=14 -> idx 12)
  f[99] = unseenFourThreats / 6.0;
  f[100] = playedCards.length / 108.0;
  f[101] = partnerCnt > 0 && partnerCnt < myCnt ? 1 : 0;
  f[102] = myCnt <= 8 && (partnerCnt === 0 || myCnt <= partnerCnt) ? 1 : 0;
  f[103] = !isPass && action.bombTier > 0 && myCnt >= 14 && minOpp >= 10 ? 1 : 0;
  f[104] = !isPass && isLeading && action.cards.length >= 5 && action.bombTier === 0 ? 1 : 0;
  f[105] = !isPass && after.turns === 1 ? 1 : 0;
  f[106] = !isPass && after.turns === 1 && (after.bombs >= 1 || after.controlCount >= 1) ? 1 : 0;
  f[107] = !isPass && lastByPartner && lastCombo !== null && lastCombo.primaryRank >= 13 ? 1 : 0;
  f[108] = !isPass && !lastByPartner && minOpp <= 4 ? 1 : 0;
  f[109] = isPass && !lastByPartner && minOpp <= 3 ? 1 : 0;
  f[110] = !isPass && isLeading && action.bombTier === 0 && action.primaryRank === 14 && myCnt <= 6 ? 1 : 0;
  f[111] = !isPass && after.turns <= 2 && after.controlCount >= 1 ? 1 : 0;

  // --- Block I (112..127): DanZero-v3 Bomb-Tier Power, Seat-Order Blocking & Pass-History Beliefs ---
  const beforeBomb = computePartitionBombStats(before);
  const afterBomb = computePartitionBombStats(after);
  f[112] = beforeBomb.bombPower / 8.0;
  f[113] = afterBomb.bombPower / 8.0;
  f[114] = beforeBomb.maxBombTier / 9.0;
  f[115] = afterBomb.maxBombTier / 9.0;
  f[116] = !isPass && action.bombTier === 0 && afterBomb.bombPower < beforeBomb.bombPower - 1e-4 ? 1 : 0;

  let rightOppLeadDanger = false;
  let safePartnerFeed = false;
  let blockingLead = false;
  if (!isPass && isLeading && action.bombTier === 0) {
    const aLen = action.cards.length;
    if (!empties) {
      if (rightCnt === 1 && action.type === 'SINGLE' && action.primaryRank <= 13) {
        rightOppLeadDanger = true;
      } else if (rightCnt === 2 && action.type === 'PAIR' && action.primaryRank <= 12) {
        rightOppLeadDanger = true;
      } else if (rightCnt === 3 && action.type === 'TRIPLE' && action.primaryRank <= 11) {
        rightOppLeadDanger = true;
      } else if (rightCnt === 5 && aLen === 5 && action.primaryRank <= 10) {
        rightOppLeadDanger = true;
      }

      if (rightCnt === 1 && (aLen >= 2 || action.primaryRank >= 14)) {
        blockingLead = true;
      } else if (rightCnt === 2 && (aLen >= 3 || action.type === 'SINGLE')) {
        blockingLead = true;
      } else if (rightCnt === 3 && (aLen >= 4 || (action.type !== 'TRIPLE' && action.primaryRank >= 12))) {
        blockingLead = true;
      } else if (rightCnt === 4 && aLen >= 5) {
        blockingLead = true;
      } else if (rightCnt === 5 && (aLen >= 6 || (aLen !== 5 && action.primaryRank >= 10))) {
        blockingLead = true;
      }
    }

    const rightOppThreatens = rightCnt > 0 && ((aLen === 1 && rightCnt <= 2) || rightCnt === aLen);
    if (
      partnerCnt > 0 &&
      partnerCnt <= 3 &&
      aLen === partnerCnt &&
      action.primaryRank <= 10 &&
      !rightOppThreatens
    ) {
      safePartnerFeed = true;
    }
  }

  f[117] = rightOppLeadDanger ? 1 : 0;
  f[118] = safePartnerFeed ? 1 : 0;
  f[119] = blockingLead ? 1 : 0;

  const beliefs = ctx.passBeliefs ?? extractPassBeliefs(ctx.history, handCounts);
  f[120] = beliefs.passedSingleRank[rightOpp] / 16.0;
  f[121] = beliefs.passedSingleRank[leftOpp] / 16.0;
  f[122] = beliefs.passedSingleRank[pSeat] / 16.0;
  f[123] = beliefs.passedPairRank[rightOpp] / 16.0;
  f[124] = beliefs.passedPairRank[leftOpp] / 16.0;
  f[125] = beliefs.likelyPair2[rightOpp] ? 1 : 0;
  f[126] = beliefs.likelyPair2[leftOpp] ? 1 : 0;
  f[127] = beliefs.likelyPair2[pSeat] ? 1 : 0;

  return f;
}
