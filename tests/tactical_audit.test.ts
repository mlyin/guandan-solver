import fs from 'fs';
import path from 'path';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  Card,
  CardRank,
  Combo,
  ComboType,
  GameState,
  LevelRank,
  PAGAT_MAIN_RULES,
  PlayRecord,
  RulesConfig,
  Seat,
  Suit,
} from '../shared/types.js';
import {
  createDeck,
  isJoker,
  isWildCard,
  levelOrderValue,
  nextSeatCCW,
  partnerSeat,
  rankFromLevelOrder,
  sortHand,
} from '../shared/rules.js';
import { canBeat, classifyCards } from '../shared/combinations.js';
import { partitionHand } from '../shared/partition.js';
import { ModelWeightsFile } from '../shared/ml/neuralNet.js';
import {
  buildSeatBeliefs,
  estimateLiveWinProbNS,
  recommendTributeReturn,
  setNeuralNetWeights,
  solvePosition,
  SolvePositionInput,
} from '../shared/ml/solver.js';

const weightsPath = path.resolve(process.cwd(), 'shared/ml/weights.json');

beforeAll(() => {
  const weights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as ModelWeightsFile;
  setNeuralNetWeights(weights);
});

/**
 * Shared 108-card double-deck allocator so every test scenario is 100% physically valid:
 * zero duplicate card IDs across hand, lastCombo, history, playedCards, and unseen pool.
 */
class DeckPool {
  private readonly deck: Card[];
  private readonly used = new Set<number>();

  constructor() {
    this.deck = createDeck();
  }

  take(tokens: string): Card[] {
    const toks = tokens
      .toUpperCase()
      .replace(/[,;]+/g, ' ')
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    const out: Card[] = [];
    for (const raw of toks) {
      const tok = raw
        .replace('♠', 'S')
        .replace('♥', 'H')
        .replace('♦', 'D')
        .replace('♣', 'C');
      let match: Card | undefined;
      if (tok === 'RJ' || tok === 'REDJOKER') {
        match = this.deck.find((c) => c.rank === 16 && !this.used.has(c.id));
      } else if (tok === 'BJ' || tok === 'BLACKJOKER') {
        match = this.deck.find((c) => c.rank === 15 && !this.used.has(c.id));
      } else {
        const m = tok.match(/^(10|[2-9TJQKA])([SHDC])?$/);
        if (!m) throw new Error(`Invalid card token: "${raw}"`);
        const rankMap: Record<string, CardRank> = {
          '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
          '10': 10, T: 10, J: 11, Q: 12, K: 13, A: 14,
        };
        const r = rankMap[m[1]];
        const suitStr = m[2] as Suit | undefined;
        match = this.deck.find(
          (c) => c.rank === r && (!suitStr || c.suit === suitStr) && !this.used.has(c.id)
        );
      }
      if (!match) {
        throw new Error(`Card "${raw}" not available in remaining 108-card double deck`);
      }
      this.used.add(match.id);
      out.push(match);
    }
    return out;
  }

  combo(tokens: string, level: LevelRank, preferredType?: ComboType, rules: RulesConfig = PAGAT_MAIN_RULES): Combo {
    const cards = this.take(tokens);
    const options = classifyCards(cards, level, rules);
    if (options.length === 0) {
      throw new Error(`Invalid combo at level ${level}: "${tokens}"`);
    }
    if (preferredType) {
      const found = options.find((o) => o.type === preferredType);
      if (!found) {
        throw new Error(
          `Combo "${tokens}" cannot be classified as ${preferredType} (got: ${options.map((o) => o.type).join(', ')})`
        );
      }
      return found;
    }
    return options[0];
  }

  /** Mark cards as reserved in the unseen pool so takeFiller() will not move them into playedCards */
  reserveUnseen(tokens: string): Card[] {
    return this.take(tokens);
  }

  /** Fill dead playedCards so hand.length + playedCards.length + otherHandCounts === 108 */
  takeFiller(count: number, level: LevelRank): Card[] {
    if (count <= 0) return [];
    const avail = this.deck
      .filter((c) => !this.used.has(c.id))
      .sort((a, b) => {
        // Keep Jokers and level cards in unseen pool by default unless explicitly played
        const pa = a.rank >= 15 ? 2 : a.rank === level ? 1 : 0;
        const pb = b.rank >= 15 ? 2 : b.rank === level ? 1 : 0;
        if (pa !== pb) return pa - pb;
        return a.id - b.id;
      });
    const picked = avail.slice(0, count);
    for (const c of picked) this.used.add(c.id);
    return picked;
  }
}

interface ScenarioOpts {
  seat: Seat;
  handTokens: string;
  level: LevelRank;
  handCounts: [number, number, number, number];
  lastComboTokens?: string | null;
  lastComboType?: ComboType;
  lastComboSeat?: Seat | null;
  finishOrder?: Seat[];
  extraPlayedTokens?: string;
  reserveUnseenTokens?: string;
  historyBuilder?: (pool: DeckPool, level: LevelRank, lastCombo: Combo | null) => PlayRecord[];
  rules?: RulesConfig;
  rollouts?: number;
  padPlayed?: boolean;
}

function buildScenario(opts: ScenarioOpts): { input: SolvePositionInput; pool: DeckPool } {
  const pool = new DeckPool();
  const rules = opts.rules ?? PAGAT_MAIN_RULES;
  const hand = sortHand(pool.take(opts.handTokens), opts.level);
  expect(hand.length).toBe(opts.handCounts[opts.seat]);

  const playedCards: Card[] = [];
  let lastCombo: Combo | null = null;
  if (opts.lastComboTokens) {
    lastCombo = pool.combo(opts.lastComboTokens, opts.level, opts.lastComboType, rules);
    playedCards.push(...lastCombo.cards);
  }
  if (opts.extraPlayedTokens) {
    playedCards.push(...pool.take(opts.extraPlayedTokens));
  }
  let history: PlayRecord[] | undefined;
  if (opts.historyBuilder) {
    history = opts.historyBuilder(pool, opts.level, lastCombo);
    const seenIds = new Set(playedCards.map((c) => c.id));
    for (const rec of history) {
      if (rec.combo) {
        for (const c of rec.combo.cards) {
          if (!seenIds.has(c.id)) {
            playedCards.push(c);
            seenIds.add(c.id);
          }
        }
      }
    }
  }
  if (opts.reserveUnseenTokens) {
    pool.reserveUnseen(opts.reserveUnseenTokens);
  }

  if (opts.padPlayed !== false) {
    const totalAlive =
      opts.handCounts[0] + opts.handCounts[1] + opts.handCounts[2] + opts.handCounts[3];
    const neededPlayed = Math.max(0, 108 - totalAlive - playedCards.length);
    if (neededPlayed > 0) {
      playedCards.push(...pool.takeFiller(neededPlayed, opts.level));
    }
  }

  return {
    pool,
    input: {
      seat: opts.seat,
      hand,
      level: opts.level,
      handCounts: opts.handCounts,
      lastCombo,
      lastComboSeat: lastCombo ? (opts.lastComboSeat ?? null) : null,
      playedCards,
      finishOrder: opts.finishOrder ?? [],
      history,
      rules,
      rollouts: opts.rollouts ?? 10,
    },
  };
}

function maxBombTierOf(groups: Combo[]): number {
  return groups.reduce((mx, g) => Math.max(mx, g.bombTier), 0);
}

// ============================================================================
// 1. SEAT-ORDER BLOCKING (顶下家)
// ============================================================================
describe('1. Seat-Order Blocking (顶下家)', () => {
  it('1.1 Real playtest blunder: West (14 cards) leading with rightOpp South at 2 cards & partner East at 2 cards must NEVER lead low pair', () => {
    const { input } = buildScenario({
      seat: 3, // West -> rightOpp is South (0), partner is East (1)
      handTokens: '4H 4D 6S 6C 8H 8D 9S 10S JS QS KS AD 3C 5D',
      level: 2,
      handCounts: [2, 2, 20, 14],
      reserveUnseenTokens: '10H 10D JH JD',
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    const rec = res.recommended.combo!;
    const isLowMidPair = rec.type === 'PAIR' && rec.primaryRank <= 11;
    expect(isLowMidPair).toBe(false);
  }, 30000);

  it('1.2 rightOpp at 1 card (fresh lead): must NOT lead a low/mid single when multi-card leads exist', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp is East (1)
      handTokens: '3C 4D 5S 6H 6D 8S 8H 8C 7S 7D QS KD',
      level: 2,
      handCounts: [12, 1, 10, 14],
      reserveUnseenTokens: 'AS 2S',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    const isLowMidSingle = rec.type === 'SINGLE' && rec.primaryRank <= 12;
    expect(isLowMidSingle).toBe(false);
  }, 30000);

  it('1.3 rightOpp at 1 card with ONLY singles in hand: must block with top trump/Joker stopper, not a low single', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp is East (1)
      handTokens: 'RJ 2S 9D 4C',
      level: 2,
      handCounts: [4, 1, 8, 10],
      reserveUnseenTokens: 'KS AS',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec.type).toBe('SINGLE');
    expect(rec.primaryRank).toBeGreaterThanOrEqual(14); // 2S or RJ
  }, 30000);

  it('1.4 rightOpp at 3 cards (fresh lead): must NOT lead a low Triple into a 3-card next opponent', () => {
    const { input } = buildScenario({
      seat: 1, // East -> rightOpp is North (2)
      handTokens: '4S 4H 4D 6C 6S 7D 8H 9C 10S JD QH KS AD',
      level: 2,
      handCounts: [11, 13, 3, 12],
      reserveUnseenTokens: 'JS JH JD',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    const isLowTriple = rec.type === 'TRIPLE' && rec.primaryRank <= 11;
    expect(isLowTriple).toBe(false);
  }, 30000);

  it('1.5 rightOpp at 5 cards (fresh lead): must NOT gift a low 5-card combo into a 5-card next opponent', () => {
    const { input } = buildScenario({
      seat: 2, // North -> rightOpp is West (3)
      handTokens: '3S 4D 5C 6H 7S 8D 8C 9S 9H QD QC KS AD 2C',
      level: 2,
      handCounts: [13, 12, 14, 5],
      reserveUnseenTokens: '9D 10C JH QS KD',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    const isLowFiveCard = rec.cards.length === 5 && rec.primaryRank <= 9;
    expect(isLowFiveCard).toBe(false);
  }, 30000);

  it('1.6 Following opponent at 2 cards playing Single 10: must beat with non-bomb Single instead of passing', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: '3D 5C 7S 9H KS AS 4D 4C 8S 8H',
      level: 2,
      handCounts: [10, 2, 12, 11],
      lastComboTokens: '10S',
      lastComboType: 'SINGLE',
      lastComboSeat: 1, // East (opp) just dropped to 2 cards!
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(canBeat(res.recommended.combo!, input.lastCombo)).toBe(true);
    expect(res.recommended.combo!.bombTier).toBe(0);
  }, 30000);

  it('1.7 Following opponent at 1 card playing Pair KK when only a defensive 4-Bomb beats it: must bomb, never pass', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: '6S 6H 6D 6C 3S 4D 7H 9C AS',
      level: 2,
      handCounts: [9, 1, 10, 12],
      lastComboTokens: 'KS KD',
      lastComboType: 'PAIR',
      lastComboSeat: 1, // East (opp) dropped to 1 card!
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBeGreaterThanOrEqual(1);
  }, 30000);

  it('1.8 Follow-blocking (顶下家): leftOpp feeds Single 5 into 1-card rightOpp -> must block with top stopper (>=14), never cheap Single 6 or PASS', () => {
    const { input } = buildScenario({
      seat: 0, // South -> leftOpp is West (3), rightOpp is East (1) at 1 card!
      handTokens: 'RJ 2S 6D 4C 7S 7H 7D 9C',
      level: 2,
      handCounts: [8, 1, 9, 10],
      lastComboTokens: '5S',
      lastComboType: 'SINGLE',
      lastComboSeat: 3, // West (leftOpp) feeding East (1-card rightOpp)!
      reserveUnseenTokens: 'AS KS',
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('SINGLE');
    expect(res.recommended.combo!.primaryRank).toBeGreaterThanOrEqual(14); // 2S or RJ!
  }, 30000);
});

// ============================================================================
// 2. SAFE VS. UNSAFE PARTNER FEEDING
// ============================================================================
describe('2. Safe vs. Unsafe Partner Feeding', () => {
  it('2.1 Safe 1-card partner feed: rightOpp has 15 cards & partner has 1 card -> feed low single cleanly', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp East (15), partner North (1)
      handTokens: '3C 8S 8D JS JD KS KD 5H 6H 7H 9H 10H',
      level: 2,
      handCounts: [12, 15, 1, 14],
      reserveUnseenTokens: 'AS',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.type).toBe('SINGLE');
    expect(rec.primaryRank).toBeLessThanOrEqual(9);
  }, 30000);

  it('2.2 Safe 2-card partner feed: rightOpp has 16 cards & partner has 2 cards -> feed low pair cleanly', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp East (16), partner North (2)
      handTokens: '4S 4D 9C 9H 9S QD QC KS AD BJ',
      level: 2,
      handCounts: [10, 16, 2, 15],
      reserveUnseenTokens: 'AS AH',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.type).toBe('PAIR');
    expect(rec.primaryRank).toBeLessThanOrEqual(9);
  }, 30000);

  it('2.3 Unsafe 1-card partner feed: rightOpp ALSO has 1 card -> DO NOT feed low single through 1-card rightOpp', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp East (1), partner North (1)
      handTokens: '3C 8S 8D JS JD KS KD 5H 6C 7D 9S 10C',
      level: 2,
      handCounts: [12, 1, 1, 14],
      reserveUnseenTokens: 'AS 2S',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    const feedsLowSingle = rec.type === 'SINGLE' && rec.primaryRank <= 12;
    expect(feedsLowSingle).toBe(false);
  }, 30000);

  it('2.4 Unsafe 2-card partner feed at Lv 8: rightOpp has 2 cards & partner has 2 cards -> DO NOT feed low pair', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp East (2), partner North (2)
      handTokens: '3S 3D 5C 5H 6S 7D 9C 10H JS QD KC AS 8S',
      level: 8,
      handCounts: [13, 2, 2, 14],
      reserveUnseenTokens: 'QH QD JH JD',
      rollouts: 12,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    const feedsLowPair = rec.type === 'PAIR' && rec.primaryRank <= 11;
    expect(feedsLowPair).toBe(false);
  }, 30000);
});

// ============================================================================
// 3. BOMB-TIER PRESERVATION
// ============================================================================
describe('3. Bomb-Tier Preservation', () => {
  it('3.1 Real 26-card Straight Flush A-5♥ hand (Lv 2): preserve Tier-3 Straight Flush on fresh lead', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'AH 3H 4H 5H 2H 5C 6S 7S 8H 9H KH KS KD 7S 7D JS JC JC QH QD AS AD BJ 10D 8C 3H',
      level: 2,
      handCounts: [26, 25, 22, 24],
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBe(0);
    expect(maxBombTierOf(res.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(3);
  }, 30000);

  it('3.2 Natural Straight Flush 6♠-10♠ (Lv 8): never break Tier-3 Straight Flush on early fresh lead', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: '6S 7S 8S 9S 10S 3C 3D 4H 4D 5C 5D JS JD QH QC KS AD 8C',
      level: 8,
      handCounts: [18, 20, 19, 18],
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBe(0);
    expect(maxBombTierOf(res.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(3);
  }, 30000);

  it('3.3 Tier-2 5-Bomb preservation: never downgrade 5-Bomb of 9s into a 4-Bomb on early lead or follow', () => {
    const leadScenario = buildScenario({
      seat: 0,
      handTokens: '9S 9H 9D 9C 9S 3D 3C 5S 5H 7D 8C JS QD KS AD',
      level: 2,
      handCounts: [15, 19, 18, 19],
      rollouts: 10,
    });
    const leadRes = solvePosition(leadScenario.input);
    expect(leadRes.recommended.combo!.bombTier).toBe(0);
    expect(maxBombTierOf(leadRes.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(2);

    const followScenario = buildScenario({
      seat: 0,
      handTokens: '9S 9H 9D 9C 9S 3D 3C 5S 5H 7D 8C JS QD KS AD',
      level: 2,
      handCounts: [15, 19, 18, 19],
      lastComboTokens: '8D',
      lastComboType: 'SINGLE',
      lastComboSeat: 3,
      rollouts: 10,
    });
    const followRes = solvePosition(followScenario.input);
    expect(maxBombTierOf(followRes.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(2);
  }, 30000);

  it('3.4 Tier-4 6-Bomb preservation: never peel a card off a 6-Bomb of Qs on early lead', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'QS QH QD QC QS QH 3S 3D 4C 6H 7S 8D 10C JS KD',
      level: 2,
      handCounts: [15, 20, 18, 21],
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo!.bombTier).toBe(0);
    expect(maxBombTierOf(res.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(4);
  }, 30000);

  it('3.5 Cheapest effective defensive bomb: spend Tier-1 4-Bomb over 2-card opp Pair KK and KEEP Tier-3 Straight Flush', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: '3S 3H 3D 3C 10S JS QS KS AS 6D 8C 9H',
      level: 2,
      handCounts: [12, 2, 11, 13],
      lastComboTokens: 'KH KD',
      lastComboType: 'PAIR',
      lastComboSeat: 1, // 2-card opponent
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBe(1); // Spend 4-Bomb of 3s, NOT Straight Flush!
    expect(maxBombTierOf(res.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(3);
  }, 30000);
});

// ============================================================================
// 4. MULTI-LEVEL JOKER & LEVEL-CARD TIMING (Lv 2, Lv 8, Lv A)
// ============================================================================
describe('4. Multi-Level Joker & Level-Card Timing (Lv 2, Lv 8, Lv A)', () => {
  it('4.1 Lv 2 Trick-1: penalizes burning RJ/BJ overkill over opponent Single 9', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'RJ BJ 2S AS KS QS JS 10D 9C 8S 8D 7H 7C 6S 6D 5H 5C 4S 4D 3H 3C 10H JC QD KH AC 3S',
      level: 2,
      handCounts: [27, 26, 27, 27],
      lastComboTokens: '9S',
      lastComboType: 'SINGLE',
      lastComboSeat: 1,
      rollouts: 8,
    });
    const res = solvePosition(input);
    const recRank = res.recommended.combo?.primaryRank ?? 0;
    expect(recRank).toBeLessThan(15); // Must NOT burn BJ(15) or RJ(16) on Trick-1 Single 9
  }, 30000);

  it('4.2 Lv 8 Trick-1: penalizes burning RJ/BJ overkill over opponent Single 10 (levelOrder shifts at Lv 8)', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'RJ BJ 8S AS KS QS JS 10D 9C 7S 7D 6H 6C 5S 5D 4H 4C 3S 3D 2H 2C 9H JC QD KH AC 2S',
      level: 8,
      handCounts: [27, 26, 27, 27],
      lastComboTokens: '10S',
      lastComboType: 'SINGLE',
      lastComboSeat: 1,
      rollouts: 8,
    });
    const res = solvePosition(input);
    const recRank = res.recommended.combo?.primaryRank ?? 0;
    expect(recRank).toBeLessThan(15); // Must NOT burn BJ/RJ on Trick-1 Single 10 at Lv 8
  }, 30000);

  it('4.3 Lv A (14) Trick-1: penalizes burning RJ/BJ overkill over opponent Single 10 (guards Lv-A off-by-1 shift!)', () => {
    // At Lv A (14), Single 10 has levelOrderValue(10, 14) === 10 (NOT 9 like Lv 2/8!).
    // Verify BOTH RJ and BJ are avoided against Trick-1 Single 10 when standalone BJ/RJ exist.
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'RJ BJ AS KS QS JS 10D 9C 8S 8D 7H 7C 6S 6D 5H 5C 4S 4D 3H 3C 2S 2D 9H JC QD KH 2C',
      level: 14,
      handCounts: [27, 26, 27, 27],
      lastComboTokens: '10S',
      lastComboType: 'SINGLE',
      lastComboSeat: 1,
      rollouts: 8,
    });
    const res = solvePosition(input);
    const recRank = res.recommended.combo?.primaryRank ?? 0;
    expect(recRank).toBeLessThan(15); // Must NOT burn BJ(15) or RJ(16) on Trick-1 Single 10 at Lv A!
  }, 30000);

  it('4.4 Lv A (14) Trick-1 standalone BJ vs Single 10 with only pairs+BJ (forces BJ vs PASS choice)', () => {
    // Tight test for the Lv-A off-by-1 bug: hand has pairs + standalone BJ (no loose J/Q/K singles),
    // opponent leads Single 10 on Trick 1 at Lv A. Should NOT eagerly spend BJ over Single 10 on Trick 1!
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'BJ 2S 2D 3S 3D 4S 4D 5S 5D 6S 6D 7S 7D 8S 8D 9S 9D 10H 10C JS JD QS QD KS KD AS AD',
      level: 14,
      handCounts: [27, 26, 27, 27],
      lastComboTokens: '10S',
      lastComboType: 'SINGLE',
      lastComboSeat: 1,
      rollouts: 8,
    });
    const res = solvePosition(input);
    // Playing Single BJ over Single 10 on Trick 1 should not beat conserving BJ (or playing J/Q/K/PASS)
    expect(res.recommended.combo?.label).not.toBe('Single BJ');
  }, 30000);

  it('4.5 Lv 2 Midgame (<= 5 turns): cleanly recommends standalone Single BJ over opponent Single Q', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'AH AS AD 2H JS JC JC 3H 3H 7S 7D QH QD BJ',
      level: 2,
      handCounts: [14, 23, 16, 13],
      lastComboTokens: 'QC',
      lastComboType: 'SINGLE',
      lastComboSeat: 1,
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo?.label).toBe('Single BJ');
    expect(res.recommended.postMovePartition.turns).toBe(4);
  }, 30000);

  it('4.6 Lv 8 Midgame (<= 5 turns): cleanly recommends standalone Single BJ over opponent Single K', () => {
    // 4-Bomb of 10s + Full House Qs/4s + Pair 66 + standalone BJ (12 cards, 4 turns)
    const { input } = buildScenario({
      seat: 0,
      handTokens: '10S 10H 10D 10C QS QH QD 4S 4D 6C 6H BJ',
      level: 8,
      handCounts: [12, 18, 14, 15],
      lastComboTokens: 'KC',
      lastComboType: 'SINGLE',
      lastComboSeat: 1,
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo?.label).toBe('Single BJ');
    expect(res.recommended.postMovePartition.turns).toBe(3);
  }, 30000);

  it('4.7 Lv A (14) Midgame (<= 5 turns): cleanly recommends standalone Single RJ over opponent Single K', () => {
    // 4-Bomb of 9s + Full House Js/5s + Pair 77 + standalone RJ (12 cards, 4 turns)
    const { input } = buildScenario({
      seat: 0,
      handTokens: '9S 9H 9D 9C JS JH JD 5S 5D 7C 7H RJ',
      level: 14,
      handCounts: [12, 16, 13, 14],
      lastComboTokens: 'KC',
      lastComboType: 'SINGLE',
      lastComboSeat: 3,
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo?.label).toBe('Single RJ');
    expect(res.recommended.postMovePartition.turns).toBe(3);
  }, 30000);

  it('4.8 Lv 8 Trick-1 fresh lead: conserves Jokers and Level cards (8s) instead of leading them early', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'RJ BJ 8S 8H AS KD QC JS 10D 9S 9D 7C 7H 6S 6D 5C 5H 4S 4D 3C 3H 2S 2D 4C 5S 6C 10H',
      level: 8,
      handCounts: [27, 27, 27, 27],
      rollouts: 8,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.bombTier).toBe(0);
    expect(rec.primaryRank).toBeLessThan(14); // Never lead 8(14), BJ(15), or RJ(16) on Trick 1
  }, 30000);
});

// ============================================================================
// 5. TRICK-1 & EARLY-GAME BOMB CONSERVATION
// ============================================================================
describe('5. Trick-1 & Early-Game Bomb Conservation', () => {
  it('5.1 Never lead a bomb on Trick 1 even when holding multiple bombs (Lv 2 & Lv 8)', () => {
    for (const level of [2, 8] as LevelRank[]) {
      const { input } = buildScenario({
        seat: 0,
        handTokens:
          'JS JH JD JC 6S 6H 6D 6C 6S RJ BJ AS KD QC 10S 9D 9C 7H 7D 5S 5C 4H 4D 3S 3D 3C 10H',
        level,
        handCounts: [27, 27, 27, 27],
        rollouts: 8,
      });
      const res = solvePosition(input);
      expect(res.recommended.combo).not.toBeNull();
      expect(res.recommended.combo!.bombTier).toBe(0);
    }
  }, 30000);

  it('5.2 Never burn a bomb on Trick-1 ordinary Single A when opponents have 26+ cards', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'RJ BJ 2S 2C AS AD KS KD QS QC JS JC JD JH 10S 9D 9C 8S 7D 6C 6H 5S 5D 4C 3S 3D 3H',
      level: 2,
      handCounts: [27, 27, 27, 26],
      lastComboTokens: 'AH',
      lastComboType: 'SINGLE',
      lastComboSeat: 3,
      rollouts: 8,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo?.bombTier ?? 0).toBe(0);
  }, 30000);

  it('5.3 Never burn a bomb on early-game Pair KK (opps at 22+ cards) when no ordinary pair beat exists -> PASS', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        '7S 7H 7D 7C 4S 4H 4D 4C 4S 3S 3D 5H 5C 6D 6S 9H 9C 10S 10D JS QD 8S',
      level: 8,
      handCounts: [22, 24, 23, 22],
      lastComboTokens: 'KS KD',
      lastComboType: 'PAIR',
      lastComboSeat: 1,
      rollouts: 8,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).toBeNull(); // PASS cleanly; save bombs!
  }, 30000);
});

// ============================================================================
// 6. PARTNER-BOMBING PREVENTION
// ============================================================================
describe('6. Partner-Bombing Prevention', () => {
  it('6.1 Never bomb partner Single A when not winning immediately', () => {
    const { input } = buildScenario({
      seat: 0, // Partner is North (2)
      handTokens: '9S 9H 9D 9C 4S 4D 7H 8C 10S JD',
      level: 2,
      handCounts: [10, 12, 9, 11],
      lastComboTokens: 'AS',
      lastComboType: 'SINGLE',
      lastComboSeat: 2,
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo?.bombTier ?? 0).toBe(0);
    expect(res.recommended.combo).toBeNull(); // Should yield to partner's Ace!
  }, 30000);

  it('6.2 Never bomb partner low Pair 88 even in late midgame when not winning immediately', () => {
    const { input } = buildScenario({
      seat: 0, // Partner is North (2)
      handTokens: '5S 5H 5D 5C 3S 4D KD',
      level: 2,
      handCounts: [7, 8, 6, 9],
      lastComboTokens: '8S 8D',
      lastComboType: 'PAIR',
      lastComboSeat: 2,
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo?.bombTier ?? 0).toBe(0);
  }, 30000);

  it('6.3 DO bomb partner play when it empties your hand IMMEDIATELY (1st out / 1-2 win)', () => {
    const { input } = buildScenario({
      seat: 0, // Partner is North (2)
      handTokens: '6S 6H 6D 6C',
      level: 2,
      handCounts: [4, 7, 8, 9],
      lastComboTokens: 'KS',
      lastComboType: 'SINGLE',
      lastComboSeat: 2,
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.cards.length).toBe(4);
    expect(res.recommended.combo!.bombTier).toBeGreaterThanOrEqual(1);
  }, 30000);
});

// ============================================================================
// 7. FORCED 1-2 DOUBLE-WIN CHECKMATES & UNSTOPPABLE 2-TURN FINISHES
// ============================================================================
describe('7. Forced 1-2 Double-Win Checkmates & Unstoppable 2-Turn Finishes', () => {
  it('7.1 Partner already #1 OUT: follow opponent Pair QQ with 4-Bomb + 1 turn left -> must bomb to lock 1-2', () => {
    const { input } = buildScenario({
      seat: 0, // Partner North (2) is #1 OUT!
      handTokens: '10S 10H 10D 10C 5S',
      level: 2,
      handCounts: [5, 7, 0, 8],
      lastComboTokens: 'QS QD',
      lastComboType: 'PAIR',
      lastComboSeat: 1,
      finishOrder: [2],
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBeGreaterThanOrEqual(1);
    expect(res.recommended.postMovePartition.turns).toBe(1);
  }, 30000);

  it('7.2 Partner already #1 OUT: fresh lead with Four Jokers + Single 4 vs 1-card rightOpp -> must lead Four Jokers for unstoppable 1-2 checkmate', () => {
    const { input } = buildScenario({
      seat: 0, // Partner North (2) is #1 OUT!
      handTokens: 'RJ RJ BJ BJ 4C',
      level: 2,
      handCounts: [5, 1, 0, 6],
      finishOrder: [2],
      reserveUnseenTokens: 'AS',
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('FOUR_JOKERS');
    expect(res.recommended.postMovePartition.turns).toBe(1);
  }, 30000);

  it('7.3 Partner already #1 OUT: fresh lead with Straight Flush + Pair 55 vs 2-card rightOpp -> must lead Straight Flush to lock 1-2 (not Pair 55!)', () => {
    const { input } = buildScenario({
      seat: 0, // Partner North (2) is #1 OUT; rightOpp East (1) has 2 cards!
      handTokens: '10S JS QS KS AS 5H 5D',
      level: 2,
      handCounts: [7, 2, 0, 8],
      finishOrder: [2],
      reserveUnseenTokens: 'KH KD',
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('STRAIGHT_FLUSH');
    expect(res.recommended.postMovePartition.turns).toBe(1);
  }, 30000);

  it('7.4 Partner already #1 OUT: unbeatable Full House + Pair + 6-Bomb -> immediately lock 1-2 finish when following', () => {
    // Following opponent Pair 77 when holding ONLY Pair JJ (1-turn immediate 1-2 win!)
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'JS JD',
      level: 2,
      handCounts: [2, 6, 0, 5],
      lastComboTokens: '7S 7D',
      lastComboType: 'PAIR',
      lastComboSeat: 3,
      finishOrder: [2],
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.cards.length).toBe(2);
    expect(res.recommended.tags).toContain('1-2 Victory');
    expect(res.recommended.rolloutWinProb).toBeGreaterThan(0.85);
  }, 30000);

  it('7.5 Partner already #1 OUT: Full House + Pair + 6-Bomb fresh lead vs 2-card rightOpp -> must NOT lead low Pair 44 (lead Full House or 6-Bomb to control 1-2!)', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'KS KH KD KC KS KH 9S 9H 9D 6C 6H 4S 4D',
      level: 2,
      handCounts: [13, 2, 0, 9],
      finishOrder: [2],
      reserveUnseenTokens: 'QS QD',
      rollouts: 14,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    // Leading Pair 44 lets 2-card East go out 2nd and steal 1-2! Must lead Full House (5 cards) or 6-Bomb!
    expect(rec.type === 'PAIR' && rec.primaryRank <= 11).toBe(false);
    expect(rec.type === 'FULL_HOUSE' || rec.bombTier >= 4).toBe(true);
  }, 30000);

  it('7.6 Unstoppable 2-turn #1 OUT checkmate: 6-Bomb of As + Pair 33 vs 2-card rightOpp -> lead 6-Bomb, not Pair 33', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'AS AH AD AC AS AH 3S 3D',
      level: 2,
      handCounts: [8, 2, 10, 9],
      finishOrder: [],
      reserveUnseenTokens: 'KS KD',
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('BOMB_6');
    expect(res.recommended.postMovePartition.turns).toBe(1);
  }, 30000);

  it('7.7 Exact endgame deck-count (no lv=14 wild double-counting): Pair AA + Single 6 when only 1 Heart wild remains unseen -> Forced 1-2 Checkmate', () => {
    // Only 1 wild 2H + 3 low cards remain unseen (all 4 Jokers and the other seven 2s are already played!).
    // No opponent can form Pair 22 from a SINGLE unseen 2H -> Pair AA is 100% unbeatable!
    const { input } = buildScenario({
      seat: 0, // Partner North (2) already #1 OUT
      handTokens: 'AS AD 6C',
      level: 2,
      handCounts: [3, 2, 0, 2],
      finishOrder: [2],
      extraPlayedTokens: 'RJ RJ BJ BJ 2S 2S 2D 2D 2C 2C 2H',
      reserveUnseenTokens: '2H 3S 4D 5C',
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('PAIR');
    expect(res.recommended.tags).toContain('Forced 1-2 Checkmate');
  }, 30000);
});

// ============================================================================
// 8. TRIBUTE & ANTI-TRIBUTE RETURN ADVICE
// ============================================================================
describe('8. Tribute & Anti-Tribute Return Advice', () => {
  it('8.1 Lv 8 Tribute Return: never return wild 8♥, Jokers, or break 4-Bomb; cleanly shed low singleton 3♣', () => {
    const pool = new DeckPool();
    const hand = pool.take(
      'RJ BJ 8H 8S 6S 6H 6D 6C 9S 9D JS JD QS QD KS KD AS AD 3C'
    );
    const received = hand[0]; // RJ received as tribute
    const recs = recommendTributeReturn(hand, received.id, 8, PAGAT_MAIN_RULES);
    expect(recs.length).toBeGreaterThan(0);
    const top = recs[0].card;
    expect(top.id).not.toBe(received.id);
    expect(isWildCard(top, 8)).toBe(false);
    expect(isJoker(top)).toBe(false);
    expect(top.rank).not.toBe(8);
    expect(top.rank).not.toBe(6); // Must not break 4-Bomb of 6s
    expect(top.rank).toBe(3); // Clean low singleton 3C
  });

  it('8.2 Lv 2 Tribute Return: never return wild 2♥, level 2s, Jokers, or break 4-Bomb; shed low singleton 4♣', () => {
    const pool = new DeckPool();
    const hand = pool.take('RJ BJ 2H 2S 2D 5S 5H 5D 5C 7S 7D 9S 9D QS QD KS KD 4C');
    const received = hand[0]; // RJ
    const recs = recommendTributeReturn(hand, received.id, 2, PAGAT_MAIN_RULES);
    const top = recs[0].card;
    expect(top.id).not.toBe(received.id);
    expect(isWildCard(top, 2)).toBe(false);
    expect(isJoker(top)).toBe(false);
    expect(top.rank).not.toBe(2);
    expect(top.rank).not.toBe(5);
    expect(top.rank).toBe(4);
  });

  it('8.3 Variant returnTributeMaxTen=true: obeys <= 10 constraint and never returns received card or wild', () => {
    const pool = new DeckPool();
    const hand = pool.take('KS QS JS 9D 7S 7H 7D 7C 2H AS AD 10S 10D');
    const received = hand[0]; // KS
    const recs = recommendTributeReturn(hand, received.id, 2, {
      ...PAGAT_MAIN_RULES,
      returnTributeMaxTen: true,
    });
    expect(recs.length).toBeGreaterThan(0);
    const top = recs[0].card;
    expect(top.id).not.toBe(received.id);
    expect(top.rank).toBeLessThanOrEqual(10);
    expect(isWildCard(top, 2)).toBe(false);
    expect(top.rank).not.toBe(7); // Preserve 4-Bomb of 7s
    expect(top.rank).toBe(9);
  });

  it('8.4 Never break a 4-Bomb of 3s or Straight Flush 4-8♠ to return a lower card; shed standalone 9♦ instead', () => {
    const pool = new DeckPool();
    const hand = pool.take(
      'RJ 3S 3H 3D 3C 4S 5S 6S 7S 8S QS QD KS KD AS AD 9D'
    );
    const received = hand[0]; // RJ
    const recs = recommendTributeReturn(hand, received.id, 2, PAGAT_MAIN_RULES);
    const top = recs[0].card;
    expect(top.rank).not.toBe(3); // Do NOT break 4-Bomb of 3s!
    expect(maxBombTierOf(recs[0].postPartition.groups)).toBeGreaterThanOrEqual(3); // Keep SF 4-8S!
    expect(top.rank).toBe(9);
  });
});

// ============================================================================
// 9. BELIEF-DRIVEN DECISIONS (PASS HISTORY)
// ============================================================================
describe('9. Belief-Driven Decisions (Pass History)', () => {
  it('9.1 2-card rightOpp who passed a Single -> solver strongly rejects leading low Pair', () => {
    const { input } = buildScenario({
      seat: 3, // West -> rightOpp is South (0) with 2 cards
      handTokens: '5S 5D 9C 9H QD KS AS 3C',
      level: 2,
      handCounts: [2, 6, 7, 8],
      reserveUnseenTokens: '10S 10D JH JD',
      historyBuilder: (pool, lv) => {
        const c1 = pool.combo('6S', lv, 'SINGLE');
        const c2 = pool.combo('JS', lv, 'SINGLE');
        const c3 = pool.combo('2S', lv, 'SINGLE');
        return [
          { seat: 3, combo: c1, trickNumber: 8, remainingAfter: 10, timestamp: 1 },
          // South (rightOpp of West) PASSES West's Single 6 while holding 2 cards -> strong Pair belief!
          { seat: 0, combo: null, trickNumber: 8, remainingAfter: 2, timestamp: 2 },
          { seat: 1, combo: c2, trickNumber: 8, remainingAfter: 6, timestamp: 3 },
          { seat: 2, combo: null, trickNumber: 8, remainingAfter: 7, timestamp: 4 },
          { seat: 3, combo: c3, trickNumber: 8, remainingAfter: 8, timestamp: 5 },
          { seat: 0, combo: null, trickNumber: 8, remainingAfter: 2, timestamp: 6 },
          { seat: 1, combo: null, trickNumber: 8, remainingAfter: 6, timestamp: 7 },
          { seat: 2, combo: null, trickNumber: 8, remainingAfter: 7, timestamp: 8 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.type === 'PAIR' && rec.primaryRank <= 11).toBe(false);
  }, 30000);

  it('9.2 3-card rightOpp who passed both a Single and a Pair -> belief warns of Triple, avoids leading low Triple', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp is East (1) with 3 cards
      handTokens: '4S 4H 4D 7C 7S 9D 10H JS QD KS',
      level: 2,
      handCounts: [10, 3, 9, 8],
      reserveUnseenTokens: 'QS QH QD 8S 8H 8D',
      historyBuilder: (pool, lv) => {
        const s5 = pool.combo('5S', lv, 'SINGLE');
        const p6 = pool.combo('6S 6D', lv, 'PAIR');
        return [
          { seat: 0, combo: s5, trickNumber: 6, remainingAfter: 12, timestamp: 1 },
          { seat: 1, combo: null, trickNumber: 6, remainingAfter: 3, timestamp: 2 },
          { seat: 2, combo: null, trickNumber: 6, remainingAfter: 9, timestamp: 3 },
          { seat: 3, combo: null, trickNumber: 6, remainingAfter: 8, timestamp: 4 },
          { seat: 0, combo: p6, trickNumber: 7, remainingAfter: 10, timestamp: 5 },
          { seat: 1, combo: null, trickNumber: 7, remainingAfter: 3, timestamp: 6 },
          { seat: 2, combo: null, trickNumber: 7, remainingAfter: 9, timestamp: 7 },
          { seat: 3, combo: null, trickNumber: 7, remainingAfter: 8, timestamp: 8 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.type === 'TRIPLE' && rec.primaryRank <= 11).toBe(false);
  }, 30000);

  it('9.3 Pass-history belief actually influences rollout evaluation (2-card rightOpp passing Single 4 penalizes low Pair vs no-history baseline)', () => {
    // Compare Pair 55 candidate evaluation WITH vs WITHOUT pass history showing 2-card rightOpp passed Single 4!
    const buildWithHistory = (includePassHistory: boolean) =>
      buildScenario({
        seat: 3, // West -> rightOpp is South (0)
        handTokens: '5S 5D 9C 9H QD KS AS 3C',
        level: 2,
        handCounts: [2, 6, 7, 8],
        reserveUnseenTokens: '10S 10D JH JD 8S 8D',
        historyBuilder: includePassHistory
          ? (pool, lv) => {
              const s4 = pool.combo('4S', lv, 'SINGLE');
              return [
                { seat: 3, combo: s4, trickNumber: 8, remainingAfter: 8, timestamp: 1 },
                { seat: 0, combo: null, trickNumber: 8, remainingAfter: 2, timestamp: 2 },
                { seat: 1, combo: null, trickNumber: 8, remainingAfter: 6, timestamp: 3 },
                { seat: 2, combo: null, trickNumber: 8, remainingAfter: 7, timestamp: 4 },
              ];
            }
          : (pool, lv) => {
              // Consume the exact same card '4S' into playedCards so unseen pool is identical,
              // but without South passing a single!
              const s4 = pool.combo('4S', lv, 'SINGLE');
              return [{ seat: 3, combo: s4, trickNumber: 8, remainingAfter: 8, timestamp: 1 }];
            },
        rollouts: 16,
      });

    const withHist = buildWithHistory(true);
    const withoutHist = buildWithHistory(false);

    const pair55With = classifyCards(withHist.input.hand.slice(0, 2), 2);
    const p55A = withHist.input.hand.filter((c) => c.rank === 5);
    const p55B = withoutHist.input.hand.filter((c) => c.rank === 5);
    const candA = classifyCards(p55A, 2).find((c) => c.type === 'PAIR')!;
    const candB = classifyCards(p55B, 2).find((c) => c.type === 'PAIR')!;
    expect(pair55With).toBeDefined();

    const resWith = solvePosition({ ...withHist.input, userCandidate: candA });
    const resWithout = solvePosition({ ...withoutHist.input, userCandidate: candB });

    // Both must refuse to recommend Pair 55, AND with pass history Pair 55 must incur a strictly larger blunder penalty (evDelta)
    expect(resWith.recommended.combo?.label).not.toBe('Pair 55');
    expect(resWith.userComparison).not.toBeNull();
    expect(resWithout.userComparison).not.toBeNull();
    expect(resWith.userComparison!.evDelta).toBeLessThan(-1.0);
    // Belief-aware solver reflects pass history: opponent trapped with a Pair raises #1 lead EV while crushing Pair 55's relative evDelta
    expect(resWith.userComparison!.evDelta).toBeLessThan(resWithout.userComparison!.evDelta);
  }, 30000);

  it('9.4 Bayesian buildSeatBeliefs tracks all combo types, ignores partner yields, and infers low-card & bomb posteriors', () => {
    const pool = new DeckPool();
    const lv: LevelRank = 2;
    const s8 = pool.combo('8S', lv, 'SINGLE');
    const p9 = pool.combo('9S 9D', lv, 'PAIR');
    const t7 = pool.combo('7S 7H 7D', lv, 'TRIPLE');
    const st10 = pool.combo('6S 7C 8D 9H 10S', lv, 'STRAIGHT');
    const fhJ = pool.combo('JS JH JD 4S 4D', lv, 'FULL_HOUSE');
    const b4 = pool.combo('5S 5H 5D 5C', lv, 'BOMB_4');

    const history: PlayRecord[] = [
      // Trick 1: South(0) plays Single 8 -> East(1, opp, 2c) passes; North(2, partner, 5c) yields (MUST BE IGNORED!); West(3, opp, 5c) passes
      { seat: 0, combo: s8, trickNumber: 1, remainingAfter: 12, timestamp: 1 },
      { seat: 1, combo: null, trickNumber: 1, remainingAfter: 2, timestamp: 2 },
      { seat: 2, combo: null, trickNumber: 1, remainingAfter: 5, timestamp: 3 },
      { seat: 3, combo: null, trickNumber: 1, remainingAfter: 5, timestamp: 4 },
      // Trick 2: South(0) plays Pair 99 -> West(3, 5c) passes -> 5-card seat passed Single & Pair!
      { seat: 0, combo: p9, trickNumber: 2, remainingAfter: 10, timestamp: 5 },
      { seat: 3, combo: null, trickNumber: 2, remainingAfter: 5, timestamp: 6 },
      // Trick 3: South(0) plays Triple 777, Straight 6-10, Full House J/4, 4-Bomb of 5s -> East(1) & West(3) pass
      { seat: 0, combo: t7, trickNumber: 3, remainingAfter: 7, timestamp: 7 },
      { seat: 3, combo: null, trickNumber: 3, remainingAfter: 5, timestamp: 8 },
      { seat: 0, combo: st10, trickNumber: 4, remainingAfter: 5, timestamp: 9 },
      { seat: 3, combo: null, trickNumber: 4, remainingAfter: 5, timestamp: 10 },
      { seat: 0, combo: fhJ, trickNumber: 5, remainingAfter: 5, timestamp: 11 },
      { seat: 3, combo: null, trickNumber: 5, remainingAfter: 5, timestamp: 12 },
      { seat: 0, combo: b4, trickNumber: 6, remainingAfter: 4, timestamp: 13 },
      { seat: 3, combo: null, trickNumber: 6, remainingAfter: 5, timestamp: 14 },
    ];

    const beliefs = buildSeatBeliefs(history, [4, 2, 5, 5]);
    // Partner North (seat 2) only yielded to partner South -> must remain completely unconstrained!
    expect(beliefs[2].passedSingleRank).toBe(17);
    expect(beliefs[2].likelyFiveCardProb).toBe(0);
    // East (seat 1, 2 cards) passed Single 8 -> likelyPair2 & high likelyPairProb
    expect(beliefs[1].passedSingleRank).toBe(s8.primaryRank);
    expect(beliefs[1].likelyPair2).toBe(true);
    expect(beliefs[1].likelyPairProb).toBeGreaterThanOrEqual(0.75);
    // West (seat 3, 5 cards) passed Single, Pair, Triple, Straight, FH, and 4-Bomb of 5s
    expect(beliefs[3].passedSingleRank).toBe(s8.primaryRank);
    expect(beliefs[3].passedPairRank).toBe(p9.primaryRank);
    expect(beliefs[3].passedTripleRank).toBe(t7.primaryRank);
    expect(beliefs[3].passedStraightRank).toBe(st10.primaryRank);
    expect(beliefs[3].passedFullHouseRank).toBe(fhJ.primaryRank);
    expect(beliefs[3].likelyFiveCardProb).toBeGreaterThanOrEqual(0.8);
    expect(beliefs[3].maxBombTier).toBe(1);
    expect(beliefs[3].noBombProb).toBeGreaterThanOrEqual(0.6);
  });

  it('9.5 5-card rightOpp who passed Single & Pair (high 5-card belief): avoids leading low 5-card Straight', () => {
    const { input } = buildScenario({
      seat: 0, // South -> rightOpp East (1) has 5 cards
      handTokens: '3S 4D 5C 6H 7S 8D 8C 10S 10H QD QC AS',
      level: 2,
      handCounts: [12, 5, 11, 10],
      reserveUnseenTokens: '9S 9H 9D KC KD',
      historyBuilder: (pool, lv) => {
        const s6 = pool.combo('6S', lv, 'SINGLE');
        const p7 = pool.combo('7D 7C', lv, 'PAIR');
        return [
          { seat: 0, combo: s6, trickNumber: 5, remainingAfter: 14, timestamp: 1 },
          { seat: 1, combo: null, trickNumber: 5, remainingAfter: 5, timestamp: 2 },
          { seat: 0, combo: p7, trickNumber: 6, remainingAfter: 12, timestamp: 3 },
          { seat: 1, combo: null, trickNumber: 6, remainingAfter: 5, timestamp: 4 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.cards.length === 5 && rec.primaryRank <= 9).toBe(false);
  }, 30000);
});

// ============================================================================
// 10. STRICT SCORE INVARIANTS & LIVE WIN-RATE SANITY
// ============================================================================
describe('10. Strict Score Invariants & Live Win-Rate Sanity', () => {
  it('10.1 Strict monotonicity of topMoves (#1 >= #2 >= ...) across Lv 2, Lv 8, and Lv A', () => {
    const configs: Array<{ level: LevelRank; lastTokens?: string; lastSeat?: Seat }> = [
      { level: 2 },
      { level: 8, lastTokens: '10S', lastSeat: 1 },
      { level: 14 },
    ];
    for (const cfg of configs) {
      const { input } = buildScenario({
        seat: 0,
        handTokens: 'AS AD KS KD QS JC 10D 9S 9H 8C 7D 6S 5H 4C 3D BJ',
        level: cfg.level,
        handCounts: [16, 15, 16, 14],
        lastComboTokens: cfg.lastTokens,
        lastComboType: cfg.lastTokens ? 'SINGLE' : undefined,
        lastComboSeat: cfg.lastSeat,
        rollouts: 10,
      });
      const res = solvePosition(input);
      expect(res.topMoves.length).toBeGreaterThan(1);
      for (let i = 0; i < res.topMoves.length; i++) {
        const m = res.topMoves[i];
        expect(m.rolloutWinProb).toBeGreaterThan(0);
        expect(m.rolloutWinProb).toBeLessThan(1);
        expect(m.expectedLevelGain).toBeGreaterThanOrEqual(-4);
        expect(m.expectedLevelGain).toBeLessThanOrEqual(4);
        expect(m.prob12 + m.prob13 + m.prob14).toBeLessThanOrEqual(m.rolloutWinProb + 0.02);
        if (i > 0) {
          expect(res.topMoves[i - 1].expectedLevelGain).toBeGreaterThanOrEqual(
            m.expectedLevelGain - 1e-4
          );
          expect(res.topMoves[i - 1].rolloutWinProb).toBeGreaterThanOrEqual(
            m.rolloutWinProb - 1e-4
          );
          expect(res.topMoves[i - 1].qValue).toBeGreaterThanOrEqual(m.qValue - 1e-4);
        }
      }
    }
  }, 30000);

  it('10.2 Live win-rate sanity: 0 < wp < 1 always, >85% when partner is #1 OUT and you hold bomb + short hand', () => {
    const pool = new DeckPool();
    const southHand = pool.take('AS AH AD AC KS KD'); // 4-Bomb of As + Pair KK (6 cards!)
    const eastHand = pool.take('3S 4D 5C 6H 7S 8D 9C 10H JS QD 3C 4H 5D 7C 9H 10C'); // 16 cards
    const westHand = pool.take('3D 4S 5H 6C 7D 8S 9D 10S JC QH 6D 8H JD QC 3H 5S'); // 16 cards
    const state: GameState = {
      matchId: 'live_wp_test',
      handNumber: 1,
      rules: PAGAT_MAIN_RULES,
      teamLevels: [2, 2],
      aceAttempts: [0, 0],
      declarers: 0,
      currentLevel: 2,
      phase: 'PLAYING',
      hands: [southHand, eastHand, [], westHand], // North (seat 2, partner) is #1 OUT!
      faceUpCard: null,
      faceUpHolder: null,
      currentTurn: 0,
      trickNumber: 12,
      lastCombo: null,
      lastComboSeat: null,
      consecutivePasses: 0,
      finishOrder: [2],
      firstFinisherLastCombo: null,
      playedCards: [],
      playedBySeat: [[], [], [], []],
      history: [],
      tribute: null,
      lastHandSummary: null,
      matchHistory: [],
      matchWinner: null,
    };

    const wpNS = estimateLiveWinProbNS(state);
    expect(wpNS).toBeGreaterThan(0.85);
    expect(wpNS).toBeLessThan(1);

    // Symmetric flip: East (seat 1) is #1 OUT, West (seat 3) holds the bomb + short hand
    const flipped: GameState = {
      ...state,
      hands: [eastHand, [], westHand, southHand],
      currentTurn: 3,
      finishOrder: [1],
    };
    const wpFlipped = estimateLiveWinProbNS(flipped);
    expect(wpFlipped).toBeGreaterThan(0);
    expect(wpFlipped).toBeLessThan(0.15);
  });

  it('10.3 Move grader (userComparison): #1 move is Optimal (evDelta=0), bombing partner is Blunder', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: '9S 9H 9D 9C 4S 4D 7H 8C 10S JD',
      level: 2,
      handCounts: [10, 12, 9, 11],
      lastComboTokens: 'AS',
      lastComboType: 'SINGLE',
      lastComboSeat: 2, // Partner North played Single A
      rollouts: 8,
    });
    const base = solvePosition(input);
    const optGraded = solvePosition({ ...input, userCandidate: base.recommended.combo });
    expect(optGraded.userComparison?.rank).toBe(1);
    expect(optGraded.userComparison?.verdict).toBe('Optimal');
    expect(optGraded.userComparison?.evDelta).toBe(0);

    const bomb9s = classifyCards(
      input.hand.filter((c) => c.rank === 9),
      2
    ).find((c) => c.type === 'BOMB_4')!;
    const blunderGraded = solvePosition({ ...input, userCandidate: bomb9s });
    expect(blunderGraded.userComparison).not.toBeNull();
    expect(blunderGraded.userComparison!.verdict).toBe('Blunder');
    expect(blunderGraded.userComparison!.evDelta).toBeLessThan(-1.0);
  }, 30000);

  it('10.4 Strict determinism: identical inputs + history produce bit-for-bit identical solver output', () => {
    const { input } = buildScenario({
      seat: 3,
      handTokens: '4H 4D 6S 6C 8H 8D 9S 10S JS QS KS AD 3C 5D',
      level: 2,
      handCounts: [2, 2, 20, 14],
      historyBuilder: (pool, lv) => {
        const s7 = pool.combo('7S', lv, 'SINGLE');
        return [
          { seat: 3, combo: s7, trickNumber: 5, remainingAfter: 14, timestamp: 1 },
          { seat: 0, combo: null, trickNumber: 5, remainingAfter: 2, timestamp: 2 },
        ];
      },
      rollouts: 10,
    });
    const r1 = solvePosition(input);
    const r2 = solvePosition(input);
    expect(r1.recommended.combo?.label).toBe(r2.recommended.combo?.label);
    expect(r1.recommended.expectedLevelGain).toBe(r2.recommended.expectedLevelGain);
    expect(r1.recommended.rolloutWinProb).toBe(r2.recommended.rolloutWinProb);
    expect(r1.topMoves.map((m) => m.combo?.label ?? 'PASS')).toEqual(
      r2.topMoves.map((m) => m.combo?.label ?? 'PASS')
    );
  }, 30000);
});

// ============================================================================
// 11. EXACT MULTI-TURN ENDGAME SOLVER (<= 16 TOTAL ACTIVE CARDS)
// ============================================================================
describe('11. Exact Multi-Turn Endgame Solver (<= 16 Active Cards)', () => {
  it('11.1 Exact 3-turn 1-2 checkmate (8 active cards, Lv 2): MUST break Pair 22 into separate stoppers, NEVER lead greedy Pair 22', () => {
    // North (#2) is #1 OUT. Total active = 4 + 2 + 0 + 2 = 8 cards!
    // Exact unseen pool for East(2) + West(2) = {AS, 10S, 10D, 8C} (all other Jokers, 2s, Aces played!).
    // Minimax proof across ALL 3 unseen splits:
    //   - Leading greedy Pair 22 leaves {KS, 3C}; holder of AS beats KS/3C and goes out 2nd -> 0% 1-2 (+2).
    //   - Breaking Pair 22 (leading a Single: KS, 2S, or 3C) keeps two unbeatable 2-stoppers against the sole AS -> 100% 1-2 (+4)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '2S 2D KS 3C',
      level: 2,
      handCounts: [4, 2, 0, 2],
      finishOrder: [2],
      reserveUnseenTokens: 'AS 10S 10D 8C',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('SINGLE');
  }, 30000);

  it('11.2 Exact 3-turn 1-2 checkmate (9 active cards, Lv 2): MUST lead unbeatable Pair 22 or AA BEFORE Single 4C', () => {
    // North (#2) is #1 OUT. Total active = 5 + 2 + 0 + 2 = 9 cards!
    // Exact unseen pool = {RJ, BJ, KS, 9D} (no valid unseen pairs!).
    //   - Leading Single 4C (or any single) loses immediately to RJ -> opponent drops to 1 card & exits 2nd (1-3, +2).
    //   - Leading Pair 22 or Pair AA -> other Pair -> Single 4C is a 100% FORCED 3-turn 1-2 checkmate (+4)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '2S 2D AS AD 4C',
      level: 2,
      handCounts: [5, 2, 0, 2],
      finishOrder: [2],
      reserveUnseenTokens: 'RJ BJ KS 9D',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('PAIR');
  }, 30000);

  it('11.3 Exact 3-turn Lv 8 1-2 checkmate (12 active cards): MUST lead unbeatable Pair 88 or Straight 10-A BEFORE Single 4C', () => {
    // North (#2) is #1 OUT. Total active = 8 + 2 + 0 + 2 = 12 cards at Level 8!
    // Hand = Pair 88 (Lv 8 = rank 14, unbeatable) + Straight 10-J-Q-K-A (unbeatable since maxOpp=2) + Single 4C.
    // Exact unseen pool = {RJ, BJ, KS, QS} (all distinct singles, no pair/5-card combo!).
    // Leading any single walks into RJ (0% 1-2); leading Pair 88 or Straight 10-A -> other -> 4C forces 100% 1-2 (+4)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '8S 8D 10S JD QC KH AS 4C',
      level: 8,
      handCounts: [8, 2, 0, 2],
      finishOrder: [2],
      reserveUnseenTokens: 'RJ BJ KS QS',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(['PAIR', 'STRAIGHT']).toContain(res.recommended.combo!.type);
  }, 30000);

  it('11.4 Exact 3-turn defensive checkmate (12 active cards, Lv 2): prevent Opponent 1-2 double loss (-4 -> -2) by leading Bomb/RJ before Single 3D', () => {
    // West (#3) is #1 OUT; East (#1) has 1 card! Total active = 6 + 1 + 5 + 0 = 12 cards!
    // Exact unseen pool = {AS, KS, QS, JS, 10S, 9D} (every unseen card > 3D, no other RJs, East has 1 card!).
    //   - Leading Single 3D lets 1-card East go out 2nd IMMEDIATELY -> -4 (1-2 loss)!
    //   - Leading 4-Bomb 8888 or Single RJ -> the other -> 3D guarantees 2nd place (-2, saving +2 full levels)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '8S 8H 8D 8C RJ 3D',
      level: 2,
      handCounts: [6, 1, 5, 0],
      finishOrder: [3],
      reserveUnseenTokens: 'AS KS QS JS 10S 9D',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    const rec = res.recommended.combo!;
    expect(rec.bombTier >= 1 || (rec.type === 'SINGLE' && rec.primaryRank === 16)).toBe(true);
  }, 30000);

  it('11.5 Exact 4-seat endgame follow (12 active cards, Lv 2): block 1-card rightOpp with unbeatable 2S/RJ on leftOpp Single 6S', () => {
    // Total active = 5 + 1 + 3 + 3 = 12 cards! West leads 6S trying to feed 1-card East!
    // Exact unseen pool = {AS, KS, QS, JS, 10S, 9D, 9C} (all >= 9 > 8C, none >= 2S!).
    // Playing 8C or PASS hands 1-card East an immediate #1 exit; playing 2S/RJ locks a forced 3-turn sequence (2S -> RJ -> Pair 55)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'RJ 2S 8C 5S 5D',
      level: 2,
      handCounts: [5, 1, 3, 3],
      lastComboTokens: '6S',
      lastComboType: 'SINGLE',
      lastComboSeat: 3,
      reserveUnseenTokens: 'AS KS QS JS 10S 9D 9C',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('SINGLE');
    expect(res.recommended.combo!.primaryRank).toBeGreaterThanOrEqual(14); // 2S or RJ!
  }, 30000);

  it('11.6 Exact 3-turn Lv 5 1-2 checkmate (12 active cards): lead Straight 7-J or RJ FIRST instead of walking Pair 44 into 2-card KK/QQ', () => {
    // North (#2) is #1 OUT. Total active = 8 + 2 + 0 + 2 = 12 cards at Level 5!
    // Hand = Straight 7-8-9-10-J (unbeatable since maxOpp=2) + Single RJ (unbeatable) + Pair 44 (beaten by KK/QQ).
    // Exact unseen pool = {KS, KD, QS, QD}. Leading Pair 44 loses 1-2 immediately in 2/3 of deals;
    // leading Straight 7-J or Single RJ -> the other -> Pair 44 is a 100% FORCED 3-turn 1-2 checkmate (+4)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '7S 8D 9C 10H JS RJ 4S 4D',
      level: 5,
      handCounts: [8, 2, 0, 2],
      finishOrder: [2],
      reserveUnseenTokens: 'KS KD QS QD',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    const rec = res.recommended.combo!;
    expect(rec.type === 'STRAIGHT' || (rec.type === 'SINGLE' && rec.primaryRank === 16)).toBe(true);
  }, 30000);

  it('11.7 Exact 4-seat Lv A endgame (14 active cards): MUST bomb 2-card opponent Pair KK to prevent instant exit & force 3-turn #1 win', () => {
    // Total active = 6 + 2 + 4 + 2 = 14 cards at Level A (14)!
    // East (2 cards) just played Pair KK. Unseen pool = {QS, QD, JS, JD, 9S, 9D, 8S, 8D} (no Jokers or Aces unseen!).
    // Passing hands 2-card East #1 OUT; bombing 10-10-10-10 -> unbeatable Lv-A AS -> 4C forces #1 OUT!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '10S 10H 10D 10C AS 4C',
      level: 14,
      handCounts: [6, 2, 4, 2],
      lastComboTokens: 'KS KD',
      lastComboType: 'PAIR',
      lastComboSeat: 1,
      reserveUnseenTokens: 'QS QD JS JD 9S 9D 8S 8D',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBeGreaterThanOrEqual(1);
  }, 30000);

  it('11.8 Exact 3-turn 1-2 checkmate without rightOpp=2 heuristic (10 active cards, 3+3 opps, Lv 2): MUST break Pair 22 into singles', () => {
    // North (#2) is #1 OUT. East(3) and West(3) -> rightOpp has 3 cards, so NO rightOpp=2 pair-avoidance applies!
    // Exact unseen pool = {AS, 10S, 10D, 9S, 9D, 8C} (sole AS, no other 2s/Jokers/triples/bombs!).
    //   - Leading Pair 22 leaves {KS, 3C}: holder of AS beats KS/3C and runs out with remaining 2 cards (all >= 8 > 3C) -> 0% 1-2 (+2)!
    //   - Breaking Pair 22 (leading KS/2S/3C) keeps two unbeatable 2-stoppers to beat AS and win -> 100% 1-2 (+4)!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '2S 2D KS 3C',
      level: 2,
      handCounts: [4, 3, 0, 3],
      finishOrder: [2],
      reserveUnseenTokens: 'AS 10S 10D 9S 9D 8C',
      rollouts: 16,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.type).toBe('SINGLE');
  }, 30000);
});

// ============================================================================
// 12. 2v2 PARTNER-SIGNAL & COOPERATION INTELLIGENCE
// ============================================================================
describe('12. 2v2 Partner-Signal & Cooperation Intelligence', () => {
  it('12.1 Partner bombed & raced down to 4 cards, then leads Pair QQ: South (12 cards) MUST yield (PASS) instead of overtaking with Pair AA', () => {
    const { input } = buildScenario({
      seat: 0, // Partner is North (2)
      handTokens: 'AS AD 10S 10D 8H 8C 6S 6D 4H 4C 3S 7D',
      level: 2,
      handCounts: [12, 15, 4, 14],
      lastComboTokens: 'QS QD',
      lastComboType: 'PAIR',
      lastComboSeat: 2,
      historyBuilder: (pool, lv, lastCombo) => {
        const oppKK = pool.combo('KS KD', lv, 'PAIR');
        const pBomb = pool.combo('9S 9H 9D 9C', lv, 'BOMB_4');
        return [
          { seat: 1, combo: oppKK, trickNumber: 8, remainingAfter: 15, timestamp: 1 },
          { seat: 2, combo: pBomb, trickNumber: 8, remainingAfter: 6, timestamp: 2 },
          { seat: 3, combo: null, trickNumber: 8, remainingAfter: 14, timestamp: 3 },
          { seat: 0, combo: null, trickNumber: 8, remainingAfter: 12, timestamp: 4 },
          { seat: 1, combo: null, trickNumber: 8, remainingAfter: 15, timestamp: 5 },
          { seat: 2, combo: lastCombo, trickNumber: 9, remainingAfter: 4, timestamp: 6 },
          { seat: 3, combo: null, trickNumber: 9, remainingAfter: 14, timestamp: 7 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).toBeNull(); // Yield cleanly to racing partner!
  }, 30000);

  it('12.2 Partner bombed & raced down to 3 cards, then leads Single 10S: South (13 cards, slow hand) yields (PASS) instead of overtaking with JS/KS', () => {
    const { input } = buildScenario({
      seat: 0, // Partner is North (2)
      handTokens: 'KS JS 9C 9D 7S 7H 6C 6D 4S 4H 3C 3D 8H',
      level: 2,
      handCounts: [13, 14, 3, 15],
      lastComboTokens: '10S',
      lastComboType: 'SINGLE',
      lastComboSeat: 2,
      historyBuilder: (pool, lv, lastCombo) => {
        const oppAA = pool.combo('AS AD', lv, 'PAIR');
        const pBomb = pool.combo('5S 5H 5D 5C', lv, 'BOMB_4');
        return [
          { seat: 3, combo: oppAA, trickNumber: 7, remainingAfter: 15, timestamp: 1 },
          { seat: 0, combo: null, trickNumber: 7, remainingAfter: 13, timestamp: 2 },
          { seat: 1, combo: null, trickNumber: 7, remainingAfter: 14, timestamp: 3 },
          { seat: 2, combo: pBomb, trickNumber: 7, remainingAfter: 4, timestamp: 4 },
          { seat: 3, combo: null, trickNumber: 7, remainingAfter: 15, timestamp: 5 },
          { seat: 0, combo: null, trickNumber: 7, remainingAfter: 13, timestamp: 6 },
          { seat: 1, combo: null, trickNumber: 7, remainingAfter: 14, timestamp: 7 },
          { seat: 2, combo: lastCombo, trickNumber: 8, remainingAfter: 3, timestamp: 8 },
          { seat: 3, combo: null, trickNumber: 8, remainingAfter: 15, timestamp: 9 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).toBeNull(); // Must yield so 3-card partner keeps tempo!
  }, 30000);

  it('12.3 Partner bombed & dropped to 3 cards while rightOpp has 14 cards: South on fresh lead safely feeds partner exact count (low Triple 444)', () => {
    const { input } = buildScenario({
      seat: 0, // rightOpp East(1) = 14 cards, partner North(2) = 3 cards
      handTokens: '4S 4H 4D 8S 8D 10C 10H JS JD KS AD 2C',
      level: 2,
      handCounts: [12, 14, 3, 13],
      reserveUnseenTokens: 'QS QH QD',
      historyBuilder: (pool, lv) => {
        const pBomb = pool.combo('6S 6H 6D 6C', lv, 'BOMB_4');
        const oppK = pool.combo('KH', lv, 'SINGLE');
        const myRJ = pool.combo('RJ', lv, 'SINGLE');
        return [
          { seat: 2, combo: pBomb, trickNumber: 7, remainingAfter: 3, timestamp: 1 },
          { seat: 3, combo: null, trickNumber: 7, remainingAfter: 13, timestamp: 2 },
          { seat: 0, combo: null, trickNumber: 7, remainingAfter: 13, timestamp: 3 },
          { seat: 1, combo: null, trickNumber: 7, remainingAfter: 15, timestamp: 4 },
          { seat: 1, combo: oppK, trickNumber: 8, remainingAfter: 14, timestamp: 5 },
          { seat: 2, combo: null, trickNumber: 8, remainingAfter: 3, timestamp: 6 },
          { seat: 3, combo: null, trickNumber: 8, remainingAfter: 13, timestamp: 7 },
          { seat: 0, combo: myRJ, trickNumber: 8, remainingAfter: 12, timestamp: 8 },
          { seat: 1, combo: null, trickNumber: 8, remainingAfter: 14, timestamp: 9 },
          { seat: 2, combo: null, trickNumber: 8, remainingAfter: 3, timestamp: 10 },
          { seat: 3, combo: null, trickNumber: 8, remainingAfter: 13, timestamp: 11 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.type).toBe('TRIPLE');
    expect(rec.primaryRank).toBeLessThanOrEqual(9);
  }, 30000);

  it('12.4 Partner bombed & dropped to 2 cards at Lv 8 while rightOpp has 15 cards: South on fresh lead safely feeds low Pair 33', () => {
    const { input } = buildScenario({
      seat: 0, // rightOpp East(1) = 15 cards, partner North(2) = 2 cards
      handTokens: '3S 3D 7C 7H 9S 9D JS JD KS AD 8C',
      level: 8,
      handCounts: [11, 15, 2, 14],
      reserveUnseenTokens: 'QS QD',
      historyBuilder: (pool, lv) => {
        const pBomb = pool.combo('5S 5H 5D 5C', lv, 'BOMB_4');
        const myBJ = pool.combo('BJ', lv, 'SINGLE');
        return [
          { seat: 2, combo: pBomb, trickNumber: 8, remainingAfter: 2, timestamp: 1 },
          { seat: 3, combo: null, trickNumber: 8, remainingAfter: 14, timestamp: 2 },
          { seat: 0, combo: myBJ, trickNumber: 9, remainingAfter: 11, timestamp: 3 },
          { seat: 1, combo: null, trickNumber: 9, remainingAfter: 15, timestamp: 4 },
          { seat: 2, combo: null, trickNumber: 9, remainingAfter: 2, timestamp: 5 },
          { seat: 3, combo: null, trickNumber: 9, remainingAfter: 14, timestamp: 6 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo!;
    expect(rec).not.toBeNull();
    expect(rec.type).toBe('PAIR');
    expect(rec.primaryRank).toBeLessThanOrEqual(9);
  }, 30000);

  it('12.5 Partner passed early with 21+ cards while South holds a fast 4-turn hand: South takes over lead aggressively on partner Single 5S', () => {
    // South holds 4-turn powerhouse: 4-Bomb 10s + Full House QQQ44 + Single A + Single 2 (11 cards, 4 turns!).
    // Partner North passed early mid/low plays with 22 cards, then leads low Single 5S (21 cards left).
    // South MUST overtake with a non-bomb single (AS or 2S) to drop to 3 turns & drive the hand!
    const { input } = buildScenario({
      seat: 0,
      handTokens: '10S 10H 10D 10C QS QH QD 4S 4D AS 2S',
      level: 2,
      handCounts: [11, 20, 21, 19],
      lastComboTokens: '5S',
      lastComboType: 'SINGLE',
      lastComboSeat: 2,
      historyBuilder: (pool, lv, lastCombo) => {
        const s8 = pool.combo('8S', lv, 'SINGLE');
        const p6 = pool.combo('6S 6D', lv, 'PAIR');
        return [
          { seat: 1, combo: s8, trickNumber: 2, remainingAfter: 22, timestamp: 1 },
          { seat: 2, combo: null, trickNumber: 2, remainingAfter: 22, timestamp: 2 }, // Partner passes mid single early!
          { seat: 1, combo: p6, trickNumber: 3, remainingAfter: 20, timestamp: 3 },
          { seat: 2, combo: null, trickNumber: 3, remainingAfter: 22, timestamp: 4 }, // Partner passes low pair early!
          { seat: 2, combo: lastCombo, trickNumber: 4, remainingAfter: 21, timestamp: 5 },
          { seat: 3, combo: null, trickNumber: 4, remainingAfter: 19, timestamp: 6 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBe(0);
    expect(res.recommended.combo!.type).toBe('SINGLE');
    expect(res.recommended.postMovePartition.turns).toBeLessThanOrEqual(3);
  }, 30000);

  it('12.6 Partner passed early with 22+ cards while South holds a fast 4-turn hand: South overtakes partner low Pair 44 with Pair AA', () => {
    // South holds 4-turn hand: 4-Bomb Js + Full House 99966 + Pair AA + Single 2 (12 cards, 4 turns!).
    // Partner North passed early mid/low plays with 24 cards, then leads Pair 44 (22 cards left).
    // South overtakes cleanly with Pair AA (non-bomb) to drop to 3 turns & control tempo!
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'JS JH JD JC 9S 9H 9D 6S 6D AS AD 2S',
      level: 2,
      handCounts: [12, 21, 22, 20],
      lastComboTokens: '4S 4D',
      lastComboType: 'PAIR',
      lastComboSeat: 2,
      historyBuilder: (pool, lv, lastCombo) => {
        const s7 = pool.combo('7S', lv, 'SINGLE');
        const p6 = pool.combo('6C 6H', lv, 'PAIR');
        return [
          { seat: 1, combo: s7, trickNumber: 2, remainingAfter: 21, timestamp: 1 },
          { seat: 2, combo: null, trickNumber: 2, remainingAfter: 24, timestamp: 2 },
          { seat: 3, combo: p6, trickNumber: 3, remainingAfter: 20, timestamp: 3 },
          { seat: 2, combo: null, trickNumber: 3, remainingAfter: 24, timestamp: 4 },
          { seat: 2, combo: lastCombo, trickNumber: 4, remainingAfter: 22, timestamp: 5 },
          { seat: 3, combo: null, trickNumber: 4, remainingAfter: 20, timestamp: 6 },
        ];
      },
      rollouts: 14,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBe(0);
    expect(res.recommended.combo!.type).toBe('PAIR');
    expect(res.recommended.postMovePartition.turns).toBeLessThanOrEqual(3);
  }, 30000);
});

// ============================================================================
// 13. MULTI-LEVEL CONSISTENCY (Lv 2, Lv 5, Lv 8, Lv J, Lv A) & TRIBUTE SAFETY
// ============================================================================
describe('13. Multi-Level Consistency (Lv 2, Lv 5, Lv 8, Lv J, Lv A) & Tribute Safety', () => {
  it('13.1 Exact levelOrderValue / rankFromLevelOrder bijection and wild-card properties across Lv 2, 5, 8, J, A', () => {
    const levels: LevelRank[] = [2, 5, 8, 11, 14];
    for (const lv of levels) {
      expect(levelOrderValue(lv, lv)).toBe(14);
      expect(levelOrderValue(15, lv)).toBe(15);
      expect(levelOrderValue(16, lv)).toBe(16);
      for (let r = 2; r <= 16; r++) {
        expect(rankFromLevelOrder(levelOrderValue(r as CardRank, lv), lv)).toBe(r);
      }
      const pool = new DeckPool();
      const rankTok = lv === 14 ? 'A' : lv === 11 ? 'J' : String(lv);
      const wildCard = pool.take(`${rankTok}H`)[0];
      const levelSpade = pool.take(`${rankTok}S`)[0];
      expect(isWildCard(wildCard, lv)).toBe(true);
      expect(isWildCard(levelSpade, lv)).toBe(false);
    }
  });

  it('13.2 Solver legality, 108-card unseen accounting, zero Trick-1 bomb lead, and monotonic topMoves across Lv 2, 5, 8, J, A', () => {
    const levels: LevelRank[] = [2, 5, 8, 11, 14];
    for (const lv of levels) {
      const { input } = buildScenario({
        seat: 0,
        handTokens:
          'RJ BJ AS AD KS KD QS QC JS JH JD JC 10S 9D 9C 8S 8D 7H 7C 6S 5H 5D 4S 4C 3H 3D 2S',
        level: lv,
        handCounts: [27, 27, 27, 27],
        rollouts: 6,
      });
      const res = solvePosition(input);
      expect(res.recommended.combo).not.toBeNull();
      // Never lead a bomb on Trick 1 at any level!
      expect(res.recommended.combo!.bombTier).toBe(0);
      // Recommended move must classify validly at this level
      const rec = res.recommended.combo!;
      const valid = classifyCards(rec.cards, lv, PAGAT_MAIN_RULES);
      expect(valid.some((v) => v.type === rec.type && v.primaryRank === rec.primaryRank)).toBe(true);
      // Unseen summary totals 108 cards and places current level rank at levelOrder 14
      const totalAccounted = res.unseenSummary.reduce((a, u) => a + u.myCount + u.unseenCount + u.playedCount, 0);
      expect(totalAccounted).toBe(108);
      const lvEntry = res.unseenSummary.find((u) => u.levelOrder === 14);
      expect(lvEntry?.rank).toBe(lv);
      // Strictly monotonic topMoves
      for (let i = 1; i < res.topMoves.length; i++) {
        expect(res.topMoves[i - 1].expectedLevelGain).toBeGreaterThanOrEqual(
          res.topMoves[i].expectedLevelGain - 1e-4
        );
        expect(res.topMoves[i - 1].rolloutWinProb).toBeGreaterThanOrEqual(
          res.topMoves[i].rolloutWinProb - 1e-4
        );
      }
    }
  }, 45000);

  it('13.3 Level A (14) wild AH & Ace-bomb ranking consistency in solvePosition', () => {
    // At Level A (14), AH is wild and 4-Bomb of Aces (AS AD AC AH) is highest 4-Bomb (primaryRank = 14).
    // Following 2-card opponent Pair KK, South holding 4-Bomb of Aces + Single 5C MUST bomb to lock win!
    const { input } = buildScenario({
      seat: 0,
      handTokens: 'AS AD AC AH 5C',
      level: 14,
      handCounts: [5, 2, 7, 6],
      lastComboTokens: 'KS KD',
      lastComboType: 'PAIR',
      lastComboSeat: 1,
      rollouts: 12,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBeGreaterThanOrEqual(1);
    expect(res.recommended.combo!.primaryRank).toBe(14);
  }, 30000);

  it('13.4 Seat-order blocking (顶下家) consistency at Lv 5 and Lv J (11)', () => {
    for (const lv of [5, 11] as LevelRank[]) {
      // 2-card rightOpp: never lead low pair
      const pairCase = buildScenario({
        seat: 0,
        handTokens: '3S 3D 6C 6H 7S 8D 9C 10H QS KD AS 2C 4D',
        level: lv,
        handCounts: [13, 2, 10, 12],
        reserveUnseenTokens: 'QH QD JH JD',
        rollouts: 10,
      });
      const pairRes = solvePosition(pairCase.input);
      const pRec = pairRes.recommended.combo!;
      expect(pRec).not.toBeNull();
      expect(pRec.type === 'PAIR' && pRec.primaryRank <= 11).toBe(false);

      // 1-card rightOpp: never lead low single when multi-card leads exist
      const singleCase = buildScenario({
        seat: 0,
        handTokens: '3C 4D 6S 7H 7D 9S 9H 9C 10S 10D QS KD',
        level: lv,
        handCounts: [12, 1, 11, 13],
        reserveUnseenTokens: 'AS KS',
        rollouts: 10,
      });
      const singleRes = solvePosition(singleCase.input);
      const sRec = singleRes.recommended.combo!;
      expect(sRec).not.toBeNull();
      expect(sRec.type === 'SINGLE' && sRec.primaryRank <= 12).toBe(false);
    }
  }, 45000);

  it('13.5 Tribute return avoids middle straight connectors and level cards when clean low singleton 3C exists (Lv 5 & Lv J)', () => {
    for (const lv of [5, 11] as LevelRank[]) {
      const pool = new DeckPool();
      const lvTok = lv === 11 ? 'J' : '5';
      const hand = pool.take(
        `RJ BJ ${lvTok}H ${lvTok}S 4S 4H 4D 4C 9S 9D QS QD KS KD AS AD 7S 8D 3C`
      );
      const received = hand[0]; // RJ
      const recs = recommendTributeReturn(hand, received.id, lv, PAGAT_MAIN_RULES);
      expect(recs.length).toBeGreaterThan(0);
      const top = recs[0].card;
      expect(top.id).not.toBe(received.id);
      expect(isWildCard(top, lv)).toBe(false);
      expect(isJoker(top)).toBe(false);
      expect(top.rank).not.toBe(lv);
      expect(top.rank).not.toBe(4); // Must not break 4-Bomb of 4s
      expect(top.rank).toBe(3); // Clean disconnected low singleton 3C (beats middle connectors 7S/8D!)
    }
  });

  it('13.6 Tribute return at Level A (14): never returns wild AH, any Ace (level rank), Joker, or breaks bomb; sheds clean low singleton 3D', () => {
    const pool = new DeckPool();
    const hand = pool.take(
      'RJ BJ AH AS AD 6S 6H 6D 6C 9S 9D JS JD QS QD KS KD 3D'
    );
    const received = hand[0]; // RJ
    const recs = recommendTributeReturn(hand, received.id, 14, PAGAT_MAIN_RULES);
    expect(recs.length).toBeGreaterThan(0);
    const top = recs[0].card;
    expect(top.id).not.toBe(received.id);
    expect(isWildCard(top, 14)).toBe(false);
    expect(isJoker(top)).toBe(false);
    expect(top.rank).not.toBe(14); // Never return level-rank Ace!
    expect(top.rank).not.toBe(6);  // Never break 4-Bomb of 6s!
    expect(top.rank).toBe(3);      // Clean low singleton 3D
  });
});

// ============================================================================
// 14. DANZERO-V6 BELIEFS, HAND-RESTRUCTURING & SEARCH INVARIANTS
// ============================================================================
describe('14. DanZero-v6 Beliefs, Hand-Restructuring & Search Invariants', () => {
  it('14.1 Upgraded buildSeatBeliefs tracks positive plays, Tube/Plate passes, stale-pass relaxation, and strict partner-yield separation', () => {
    const pool = new DeckPool();
    const lv: LevelRank = 2;
    const s6 = pool.combo('6S', lv, 'SINGLE');
    const sK = pool.combo('KS', lv, 'SINGLE');
    const tube5 = pool.combo('3S 3D 4S 4D 5S 5D', lv, 'TUBE');
    const plate7 = pool.combo('6H 6C 6D 7H 7C 7D', lv, 'PLATE');
    const b4 = pool.combo('8S 8H 8D 8C', lv, 'BOMB_4');

    const history: PlayRecord[] = [
      // Trick 1: South(0) plays Single 6 -> East(1, 14c) passes (old pass), North(2, partner, 16c) yields low!
      { seat: 0, combo: s6, trickNumber: 1, remainingAfter: 14, timestamp: 1 },
      { seat: 1, combo: null, trickNumber: 1, remainingAfter: 14, timestamp: 2 },
      { seat: 2, combo: null, trickNumber: 1, remainingAfter: 16, timestamp: 3 },
      // Trick 2: East(1) later plays Single K (13c) -> relaxes stale Trick-1 single pass bound!
      { seat: 1, combo: sK, trickNumber: 2, remainingAfter: 13, timestamp: 4 },
      // Trick 3: East(1) plays 4-Bomb of 8s (9c)
      { seat: 1, combo: b4, trickNumber: 3, remainingAfter: 9, timestamp: 5 },
      // Trick 4: South(0) plays Tube 3-5 & Plate 6-7 -> West(3, 6c) passes both at current count!
      { seat: 0, combo: tube5, trickNumber: 4, remainingAfter: 8, timestamp: 6 },
      { seat: 3, combo: null, trickNumber: 4, remainingAfter: 6, timestamp: 7 },
      { seat: 0, combo: plate7, trickNumber: 5, remainingAfter: 2, timestamp: 8 },
      { seat: 3, combo: null, trickNumber: 5, remainingAfter: 6, timestamp: 9 },
    ];

    const beliefs = buildSeatBeliefs(history, [2, 9, 16, 6]);
    // East(1): positive plays & bomb tracked, stale Single 6 pass relaxed after playing Single K
    expect(beliefs[1].positivePlaysCount).toBe(2);
    expect(beliefs[1].positivePlaysByType.SINGLE).toBe(1);
    expect(beliefs[1].bombsPlayedCount).toBe(1);
    expect(beliefs[1].maxBombTierPlayed).toBe(1);
    expect(beliefs[1].highestOrdinarySinglePlayed).toBe(sK.primaryRank);
    expect(beliefs[1].passedSingleRank).toBeGreaterThan(sK.primaryRank);
    // North(2, partner): yielded to partner -> tracked separately WITHOUT polluting opponent pass bounds!
    expect(beliefs[2].yieldedToPartnerCount).toBe(1);
    expect(beliefs[2].yieldedToPartnerLow).toBe(true);
    expect(beliefs[2].passedSingleRank).toBe(17);
    // West(3, 6 cards): passed both low Tube and low Plate at current count -> low likelySixCardProb & high void probs
    expect(beliefs[3].passedTubeAtCurrent).toBe(true);
    expect(beliefs[3].passedPlateAtCurrent).toBe(true);
    expect(beliefs[3].voidProbByType.TUBE).toBeGreaterThan(0.6);
    expect(beliefs[3].voidProbByType.PLATE).toBeGreaterThan(0.6);
    expect(beliefs[3].likelySixCardProb).toBeLessThanOrEqual(0.2);
  });

  it('14.2 Hand-restructuring & Straight Flush preservation: keeps Tier-3 SF 10-A♠ intact while cleanly regrouping midgame hand', () => {
    // 23-card hand with SF 10-A♠, Tube 8-10, 666 + 33 + 55 + 22 + AD + 4C (overlapping A-5 straight vs clean pairs/FH!)
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        '10S JS QS KS AS 8H 8D 9H 9D 10H 10D 6S 6H 6D 3C 3D 5C 5D 2C 2D AD 4C 7H',
      level: 2,
      handCounts: [23, 24, 22, 23],
      rollouts: 10,
    });
    const res = solvePosition(input);
    expect(res.recommended.combo).not.toBeNull();
    expect(res.recommended.combo!.bombTier).toBe(0);
    // Must preserve the Tier-3 Straight Flush 10-A♠ and never blow up turn count
    expect(maxBombTierOf(res.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(3);
    expect(res.recommended.postMovePartition.turns).toBeLessThanOrEqual(res.handPartition.turns);
  }, 30000);

  it('14.3 Control preservation on Lv 5 midgame follow: beats opponent Single 9 without burning RJ or breaking Straight Flush', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens:
        'RJ 5H 6S 7S 8S 9S 10S QS QH QD 4S 4D KS 10C 3H 3D 2S',
      level: 5,
      handCounts: [17, 18, 17, 19],
      lastComboTokens: '9D',
      lastComboType: 'SINGLE',
      lastComboSeat: 3,
      rollouts: 10,
    });
    const res = solvePosition(input);
    const rec = res.recommended.combo;
    // Must NOT burn Red Joker (16), wild 5H (14), or break the 6-10♠ Straight Flush!
    if (rec !== null) {
      expect(rec.bombTier).toBe(0);
      expect(rec.primaryRank).toBeLessThan(15);
      expect(maxBombTierOf(res.recommended.postMovePartition.groups)).toBeGreaterThanOrEqual(3);
    }
  }, 30000);

  it('14.4 PIMC Alpha-Beta determinism, monotonicity & latency sanity with abMaxActiveCards=22 and leafNeuralWeight', () => {
    const { input } = buildScenario({
      seat: 0,
      handTokens: '2S 2D AS KD QS 7C',
      level: 2,
      handCounts: [6, 5, 5, 5], // 21 active cards!
      reserveUnseenTokens: 'RJ BJ AH KH QH JH 10S 10D 9S 9D 8S 8D 6S 6D 4S',
      rollouts: 36,
    });
    const rA = solvePosition({ ...input, abMaxActiveCards: 22, leafNeuralWeight: 0.65 });
    const rB = solvePosition({ ...input, abMaxActiveCards: 22, leafNeuralWeight: 0.65 });
    const rStatic = solvePosition({ ...input, abMaxActiveCards: 22, leafNeuralWeight: 0.0 });
    expect(rA.recommended.combo?.label).toBe(rB.recommended.combo?.label);
    expect(rA.recommended.expectedLevelGain).toBe(rB.recommended.expectedLevelGain);
    expect(rStatic.recommended.combo).not.toBeNull();
    for (let i = 1; i < rA.topMoves.length; i++) {
      expect(rA.topMoves[i - 1].expectedLevelGain).toBeGreaterThanOrEqual(
        rA.topMoves[i].expectedLevelGain - 1e-4
      );
    }
  }, 30000);

  it('14.5 Zero-blunder hard safety floors remain 100% enforced even at priorScale=0 (zero soft priors)', () => {
    // (a) Never bomb active partner
    const pBomb = buildScenario({
      seat: 0,
      handTokens: '9S 9H 9D 9C 4S 4D 7H 8C 10S JD',
      level: 2,
      handCounts: [10, 12, 9, 11],
      lastComboTokens: 'AS',
      lastComboType: 'SINGLE',
      lastComboSeat: 2,
      rollouts: 0,
    });
    const r1 = solvePosition({ ...pBomb.input, priorScale: 0 });
    expect(r1.recommended.combo?.bombTier ?? 0).toBe(0);

    // (b) Never lead a bomb on Trick 1
    const t1 = buildScenario({
      seat: 0,
      handTokens:
        'JS JH JD JC 6S 6H 6D 6C 6S RJ BJ AS KD QC 10S 9D 9C 7H 7D 5S 5C 4H 4D 3S 3D 3C 10H',
      level: 2,
      handCounts: [27, 27, 27, 27],
      rollouts: 0,
    });
    const r2 = solvePosition({ ...t1.input, priorScale: 0 });
    expect(r2.recommended.combo?.bombTier ?? 0).toBe(0);

    // (c) Never pass against 1-card opponent when holding a legal beat
    const pass1 = buildScenario({
      seat: 0,
      handTokens: '6S 6H 6D 6C 3S 4D 7H 9C AS',
      level: 2,
      handCounts: [9, 1, 10, 12],
      lastComboTokens: 'KS KD',
      lastComboType: 'PAIR',
      lastComboSeat: 1,
      rollouts: 0,
    });
    const r3 = solvePosition({ ...pass1.input, priorScale: 0 });
    expect(r3.recommended.combo).not.toBeNull();

    // (d) Never lead a low pair into a 2-card rightOpp
    const pair2 = buildScenario({
      seat: 3,
      handTokens: '4H 4D 6S 6C 8H 8D 9S 10S JS QS KS AD 3C 5D',
      level: 2,
      handCounts: [2, 2, 20, 14],
      reserveUnseenTokens: '10H 10D JH JD',
      rollouts: 0,
    });
    const r4 = solvePosition({ ...pair2.input, priorScale: 0 });
    expect(r4.recommended.combo).not.toBeNull();
    const rec4 = r4.recommended.combo!;
    expect(rec4.type === 'PAIR' && rec4.primaryRank <= 11).toBe(false);
  }, 30000);
});
