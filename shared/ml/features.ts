import {
  Card,
  Combo,
  ComboType,
  HandPartition,
  LevelRank,
  PAGAT_MAIN_RULES,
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

export const FEATURE_DIM = 112;

const ORDINARY_TYPES: ComboType[] = [
  'SINGLE',
  'PAIR',
  'TRIPLE',
  'FULL_HOUSE',
  'STRAIGHT',
  'TUBE',
  'PLATE',
];

export interface FeatureContext {
  seat: Seat;
  hand: Card[];
  level: LevelRank;
  handCounts: [number, number, number, number];
  lastCombo: Combo | null;
  lastComboSeat: Seat | null;
  playedCards: Card[];
  finishOrder: Seat[];
  rules?: RulesConfig;
  /** Optional precomputed hand partition before action (saves redundant work) */
  beforePartition?: HandPartition;
}

/**
 * Compute the 112-dimensional state-action feature vector (DanZero-v2).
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

  return f;
}
