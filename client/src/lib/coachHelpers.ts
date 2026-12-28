import { Combo, HandPartition } from '@shared/types';
import { formatRank, SUIT_SYMBOLS } from '@shared/rules';

export interface PostMoveGroupChip {
  label: string;
  fullLabel: string;
  isBomb: boolean;
  isNewRegroup: boolean;
  cardCount: number;
  bombTier: number;
  primaryRank: number;
}

export interface PostMoveRestructureSummary {
  isFinish: boolean;
  turnsBefore: number;
  turnsAfter: number;
  turnsDelta: number;
  bombsBefore: number;
  bombsAfter: number;
  brokeBeforeGroup: boolean;
  regroupsCount: number;
  chips: PostMoveGroupChip[];
  singlesSummary: string | null;
  singlesCount: number;
}

export function formatCompactCombo(combo: Combo): string {
  const rName = formatRank(combo.declaredRank);
  switch (combo.type) {
    case 'FOUR_JOKERS':
      return '4-Jokers';
    case 'STRAIGHT_FLUSH': {
      const low = combo.declaredRank === 5 ? 'A' : formatRank(combo.declaredRank - 4);
      const sym = combo.flushSuit ? SUIT_SYMBOLS[combo.flushSuit] : '';
      return `SF ${low}–${rName}${sym}`;
    }
    case 'BOMB_4':
    case 'BOMB_5':
    case 'BOMB_6':
    case 'BOMB_7':
    case 'BOMB_8':
    case 'BOMB_9':
    case 'BOMB_10': {
      const sz = combo.type.split('_')[1];
      return `${sz}-Bomb ${rName}s`;
    }
    case 'PLATE': {
      const low = combo.declaredRank === 2 ? 'A' : formatRank(combo.declaredRank - 1);
      return `Plate ${low}–${rName}`;
    }
    case 'TUBE': {
      const low = combo.declaredRank === 3 ? 'A' : formatRank(combo.declaredRank - 2);
      return `Tube ${low}–${rName}`;
    }
    case 'STRAIGHT': {
      const low = combo.declaredRank === 5 ? 'A' : formatRank(combo.declaredRank - 4);
      return `Str ${low}–${rName}`;
    }
    case 'FULL_HOUSE':
      return `FH ${rName}s/${formatRank(combo.secondaryRank ?? 2)}s`;
    case 'TRIPLE':
      return `Trip ${rName}s`;
    case 'PAIR':
      return `Pair ${rName}${rName}`;
    case 'SINGLE':
      return rName;
  }
}

function comboSignature(combo: Combo): string {
  return `${combo.type}|${combo.declaredRank}|${combo.secondaryRank ?? ''}|${combo.flushSuit ?? ''}`;
}

/**
 * Compares the hand partition BEFORE and AFTER a candidate move to produce a concise,
 * human-readable restructure summary highlighting preserved bombs/SFs and newly formed combos.
 */
export function summarizePostMoveRestructure(
  before: HandPartition,
  after: HandPartition,
  playedCombo: Combo
): PostMoveRestructureSummary {
  if (after.groups.length === 0 || after.turns === 0) {
    return {
      isFinish: true,
      turnsBefore: before.turns,
      turnsAfter: 0,
      turnsDelta: -before.turns,
      bombsBefore: before.bombs,
      bombsAfter: 0,
      brokeBeforeGroup: false,
      regroupsCount: 0,
      chips: [],
      singlesSummary: null,
      singlesCount: 0,
    };
  }

  // Map every card ID in the pre-move partition to its pre-move group index.
  const cardToBeforeIdx = new Map<number, number>();
  const beforeSigCounts = new Map<string, number>();
  const playedIds = new Set(playedCombo.cards.map((c) => c.id));
  let brokeBeforeGroup = false;

  before.groups.forEach((bg, idx) => {
    const sig = comboSignature(bg);
    beforeSigCounts.set(sig, (beforeSigCounts.get(sig) ?? 0) + 1);
    let overlap = 0;
    for (const c of bg.cards) {
      cardToBeforeIdx.set(c.id, idx);
      if (playedIds.has(c.id)) overlap++;
    }
    if (bg.cards.length >= 2 && overlap > 0 && overlap < bg.cards.length) {
      brokeBeforeGroup = true;
    }
  });

  // First match groups whose cards all came from a single identical pre-move group,
  // then match remaining signature-identical groups (handles deck copy swaps cleanly).
  const matchedAfter = new Array<boolean>(after.groups.length).fill(false);

  after.groups.forEach((ag, idx) => {
    const sig = comboSignature(ag);
    const remaining = beforeSigCounts.get(sig) ?? 0;
    if (remaining <= 0) return;
    const srcSet = new Set<number>();
    for (const c of ag.cards) {
      const bIdx = cardToBeforeIdx.get(c.id);
      if (bIdx !== undefined) srcSet.add(bIdx);
    }
    if (srcSet.size === 1) {
      const [onlyIdx] = srcSet;
      if (comboSignature(before.groups[onlyIdx]) === sig) {
        matchedAfter[idx] = true;
        beforeSigCounts.set(sig, remaining - 1);
      }
    }
  });

  after.groups.forEach((ag, idx) => {
    if (matchedAfter[idx]) return;
    const sig = comboSignature(ag);
    const remaining = beforeSigCounts.get(sig) ?? 0;
    if (remaining > 0) {
      matchedAfter[idx] = true;
      beforeSigCounts.set(sig, remaining - 1);
    }
  });

  const chips: PostMoveGroupChip[] = [];
  const singles: Combo[] = [];
  let regroupsCount = 0;

  after.groups.forEach((ag, idx) => {
    if (ag.type === 'SINGLE') {
      singles.push(ag);
      return;
    }

    let isNewRegroup = false;
    if (!matchedAfter[idx]) {
      const srcSet = new Set<number>();
      for (const c of ag.cards) {
        const bIdx = cardToBeforeIdx.get(c.id);
        if (bIdx !== undefined) srcSet.add(bIdx);
      }
      if (srcSet.size >= 2) {
        isNewRegroup = true;
      } else if (srcSet.size === 1) {
        const [onlyIdx] = srcSet;
        if (ag.bombTier > before.groups[onlyIdx].bombTier) {
          isNewRegroup = true;
        }
      }
    }

    if (isNewRegroup) regroupsCount++;

    chips.push({
      label: formatCompactCombo(ag),
      fullLabel: ag.label,
      isBomb: ag.bombTier > 0,
      isNewRegroup,
      cardCount: ag.cards.length,
      bombTier: ag.bombTier,
      primaryRank: ag.primaryRank,
    });
  });

  // Sort for scannability: Bombs/SFs first, then newly regrouped combos, then other multi-card combos.
  chips.sort((a, b) => {
    if (a.isBomb !== b.isBomb) return a.isBomb ? -1 : 1;
    if (a.isBomb && b.isBomb && a.bombTier !== b.bombTier) return b.bombTier - a.bombTier;
    if (a.isNewRegroup !== b.isNewRegroup) return a.isNewRegroup ? -1 : 1;
    if (a.cardCount !== b.cardCount) return b.cardCount - a.cardCount;
    return b.primaryRank - a.primaryRank;
  });

  // Sort singles high -> low for crisp summary
  singles.sort((a, b) => b.primaryRank - a.primaryRank);

  let singlesSummary: string | null = null;
  if (singles.length === 1) {
    singlesSummary = `Single ${formatRank(singles[0].declaredRank)}`;
  } else if (singles.length > 1) {
    if (chips.length === 0 && singles.length <= 4) {
      singlesSummary = `Singles ${singles.map((s) => formatRank(s.declaredRank)).join(', ')}`;
    } else if (singles.length <= 2 && chips.length <= 4) {
      singlesSummary = `Singles ${singles.map((s) => formatRank(s.declaredRank)).join(', ')}`;
    } else {
      singlesSummary = `${singles.length} singles`;
    }
  }

  return {
    isFinish: false,
    turnsBefore: before.turns,
    turnsAfter: after.turns,
    turnsDelta: after.turns - before.turns,
    bombsBefore: before.bombs,
    bombsAfter: after.bombs,
    brokeBeforeGroup,
    regroupsCount,
    chips,
    singlesSummary,
    singlesCount: singles.length,
  };
}
