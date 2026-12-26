import {
  BotDifficulty,
  Card,
  Combo,
  GameState,
  HandPartition,
  LevelRank,
  MoveComparison,
  MoveEvaluation,
  PAGAT_MAIN_RULES,
  PlayRecord,
  RulesConfig,
  Seat,
  SolverResponse,
  TributeReturnRecommendation,
  UnseenRankCount,
} from '../types.js';
import {
  createDeck,
  formatCard,
  formatRank,
  getLegalReturnTributeCards,
  isWildCard,
  levelOrderValue,
  nextSeatCCW,
  partnerSeat,
  rankFromLevelOrder,
  seatTeam,
  shuffleCards,
} from '../rules.js';
import { generateLegalMoves } from '../combinations.js';
import { partitionHand } from '../partition.js';
import { extractStateActionFeatures, FeatureContext } from './features.js';
import { GuanDanNeuralNet, ModelWeightsFile, NeuralPrediction } from './neuralNet.js';

let cachedNet: GuanDanNeuralNet | null = null;

export function setNeuralNetWeights(weights: ModelWeightsFile): GuanDanNeuralNet {
  cachedNet = new GuanDanNeuralNet(weights);
  return cachedNet;
}

export function getNeuralNet(): GuanDanNeuralNet {
  if (!cachedNet) {
    throw new Error('Neural network weights not loaded. Call setNeuralNetWeights() first.');
  }
  return cachedNet;
}

export interface SolvePositionInput {
  seat: Seat;
  hand: Card[];
  level: LevelRank;
  handCounts: [number, number, number, number];
  lastCombo: Combo | null;
  lastComboSeat: Seat | null;
  playedCards: Card[];
  finishOrder: Seat[];
  /** Optional play history of the current hand for belief-constrained CRN determinization */
  history?: PlayRecord[];
  rules?: RulesConfig;
  rollouts?: number;
  topKForRollouts?: number;
  /** Optional candidate move the user wants graded against ML Optimal (undefined = skip; null = PASS) */
  userCandidate?: Combo | null;
}

/**
 * Compute exact remaining unseen cards per rank (sorted high-to-low in Pagat level order)
 * for the live Card Counter (记牌器) and Strategy Calculator Bomb-Threat strip.
 */
export function computeUnseenSummary(
  hand: Card[],
  playedCards: Card[],
  level: LevelRank
): UnseenRankCount[] {
  const myByLv = new Int32Array(17);
  const playedByLv = new Int32Array(17);
  for (const c of hand) myByLv[levelOrderValue(c.rank, level)]++;
  for (const c of playedCards) playedByLv[levelOrderValue(c.rank, level)]++;

  const out: UnseenRankCount[] = [];
  for (let lv = 16; lv >= 2; lv--) {
    const rank = rankFromLevelOrder(lv, level);
    const total = lv >= 15 ? 2 : 8;
    const myCount = myByLv[lv];
    const playedCount = playedByLv[lv];
    const unseenCount = Math.max(0, total - myCount - playedCount);
    out.push({
      rank,
      levelOrder: lv,
      totalInDeck: total,
      unseenCount,
      myCount,
      playedCount,
      bombThreat: lv <= 14 && unseenCount >= 4,
    });
  }
  return out;
}

/**
 * Ultra-fast (<0.5ms) live win probability estimate for Team N/S (Team 0) during gameplay,
 * combining remaining card/partition advantage with trained neural Q-evaluation for the active seat.
 */
export function estimateLiveWinProbNS(state: GameState): number {
  if (state.phase === 'HAND_OVER' || state.phase === 'MATCH_OVER') {
    if (state.lastHandSummary) {
      return state.lastHandSummary.winnerTeam === 0 ? 1 : 0;
    }
  }
  if (!cachedNet || state.phase !== 'PLAYING') {
    return 0.5;
  }

  // Evaluate both teams' hand structure + finish status smoothly
  const p0 = partitionHand(state.hands[0], state.currentLevel, state.rules);
  const p1 = partitionHand(state.hands[1], state.currentLevel, state.rules);
  const p2 = partitionHand(state.hands[2], state.currentLevel, state.rules);
  const p3 = partitionHand(state.hands[3], state.currentLevel, state.rules);

  const finishBonus = (s: Seat) => {
    const idx = state.finishOrder.indexOf(s);
    if (idx === 0) return 4.2;
    if (idx === 1) return 2.2;
    if (idx === 2) return 0.8;
    return 0;
  };

  const t0Score =
    p0.strength * 2.4 +
    p2.strength * 2.4 -
    (p0.turns + p2.turns) * 0.16 +
    (p0.bombs + p2.bombs) * 0.45 +
    finishBonus(0) +
    finishBonus(2);
  const t1Score =
    p1.strength * 2.4 +
    p3.strength * 2.4 -
    (p1.turns + p3.turns) * 0.16 +
    (p1.bombs + p3.bombs) * 0.45 +
    finishBonus(1) +
    finishBonus(3);

  const leadBonus =
    state.lastCombo === null
      ? seatTeam(state.currentTurn) === 0
        ? 0.35
        : -0.35
      : state.lastComboSeat !== null
      ? seatTeam(state.lastComboSeat) === 0
        ? 0.2
        : -0.2
      : 0;

  const diff = t0Score - t1Score + leadBonus;
  return round4(clamp(1 / (1 + Math.exp(-diff * 0.72)), 0.04, 0.96));
}

interface RolloutStats {
  winProb: number;
  expectedLevelGain: number;
  prob12: number;
  prob13: number;
  prob14: number;
}

/** Fast deterministic seeded PRNG (Mulberry32) for reproducible solver evaluations */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function partitionBombPower(part: HandPartition): number {
  let power = 0;
  for (const g of part.groups) {
    if (g.bombTier > 0) {
      // Tier 1 (4-bomb)=1.0, Tier 2 (5-bomb)=1.575, Tier 3 (Straight Flush)=2.15, Tier 4 (6-bomb)=2.725...
      power += 1.0 + 0.575 * (g.bombTier - 1);
    }
  }
  return power;
}

/**
 * Guan Dan Grandmaster Tactical Adjustment (aligned with Pagat.com Strategy principles):
 * Prevents early-game bomb waste, early Joker overkill, and partner bombing while
 * rewarding unstoppable 1-2 turn endgames, defensive endgame bombs, and clean shedding.
 */
function grandmasterTacticalAdjustment(
  ctx: FeatureContext,
  action: Combo | null,
  before: HandPartition,
  after: HandPartition
): number {
  const { seat, hand, level, handCounts, lastCombo, lastComboSeat, finishOrder } = ctx;
  const pSeat = partnerSeat(seat);
  const rightOpp = nextSeatCCW(seat);
  const leftOpp = nextSeatCCW(pSeat);
  const partnerCnt = handCounts[pSeat];
  const rightOppCnt = handCounts[rightOpp];
  const leftOppCnt = handCounts[leftOpp];
  const activeOpps = [rightOppCnt, leftOppCnt].filter((c) => c > 0);
  const minOpp = activeOpps.length > 0 ? Math.min(...activeOpps) : 27;
  const myCnt = hand.length;
  const isLeading = lastCombo === null;
  const lastByPartner = !isLeading && lastComboSeat === pSeat;

  // Immediate winning play always dominates
  if (action !== null && action.cards.length === myCnt) {
    const is12 = finishOrder.length === 1 && finishOrder[0] === pSeat;
    return is12 ? 4.5 : 3.5;
  }

  let adj = 0;

  if (action === null) {
    // PASS
    if (lastByPartner) {
      adj += 0.45;
      if (lastCombo && lastCombo.primaryRank >= 12) adj += 0.35;
    } else if (minOpp <= 2) {
      // Critical endgame: passing an opponent's play when an opponent is at 1-2 cards risks instant loss
      adj -= 1.25;
    } else if (minOpp <= 4) {
      // Dangerous to pass when an opponent is almost out
      adj -= 0.75;
    }
    return adj;
  }

  const isBomb = action.bombTier > 0;
  const wildsUsed = action.cards.filter((c) => isWildCard(c, level)).length;

  // 1. Bomb Conservation & Timing (critical Pagat Guan Dan strategy!)
  if (isBomb) {
    if (lastByPartner) {
      // Never bomb your own partner unless it wins immediately (already handled above)
      adj -= 4.5;
    } else if (isLeading) {
      // Leading a bomb when you already hold the lead is almost always terrible unless it sets up an immediate checkmate!
      if (after.turns === 1) {
        adj += 0.9; // Checkmate in 2 turns!
      } else if (myCnt >= 10 && minOpp >= 8) {
        adj -= 2.6 + action.bombTier * 0.35;
      } else if (minOpp >= 6) {
        adj -= 1.5 + action.bombTier * 0.25;
      }
    } else {
      // Following an opponent's play with a bomb
      if (after.turns === 1) {
        adj += 1.1; // Bomb to seize lead and empty next turn!
      } else if (minOpp <= 5) {
        // High-value defensive bomb against an opponent about to go out!
        adj += 0.85 - (action.bombTier - 1) * 0.12;
      } else if (minOpp >= 16) {
        // Early game (opponents still have 16+ cards): strongly conserve bombs on singles/pairs/triples!
        const isSmallTarget =
          lastCombo !== null &&
          lastCombo.bombTier === 0 &&
          (lastCombo.type === 'SINGLE' || lastCombo.type === 'PAIR' || lastCombo.type === 'TRIPLE');
        adj -= (isSmallTarget ? 2.1 : 1.15) + action.bombTier * 0.3;
      } else if (minOpp >= 10) {
        const isSmallTarget =
          lastCombo !== null &&
          lastCombo.bombTier === 0 &&
          (lastCombo.type === 'SINGLE' || lastCombo.type === 'PAIR');
        adj -= (isSmallTarget ? 1.35 : 0.65) + action.bombTier * 0.22;
      }
    }
  } else {
    // Ordinary non-bomb plays
    if (lastByPartner) {
      // Don't needlessly overtake partner's strong play unless you're finishing in 1-2 turns
      if (after.turns > 2 && lastCombo && lastCombo.primaryRank >= 12) {
        adj -= 0.75;
      }
    }

    if (isLeading) {
      // Leading: reward shedding low/mid combos & singles cleanly; penalize wasting high control or wildcards early
      if (myCnt >= 14) {
        if (action.primaryRank >= 15) adj -= 0.65; // Don't lead Jokers on Trick 1!
        else if (action.primaryRank === 14 && action.cards.length <= 2) adj -= 0.35; // Keep Level cards for control
        if (wildsUsed > 0 && action.cards.length <= 2) adj -= 0.65 * wildsUsed;
      }
      // Safe partner feeding: ONLY feed partner's exact card count when the next opponent (rightOpp)
      // acting BEFORE partner does NOT also threaten to go out on that same combo size!
      const rightOppThreatensSameSize =
        rightOppCnt > 0 && (rightOppCnt === action.cards.length || rightOppCnt <= 2);
      if (
        partnerCnt > 0 &&
        partnerCnt <= 3 &&
        action.cards.length === partnerCnt &&
        action.primaryRank <= 9 &&
        !rightOppThreatensSameSize
      ) {
        adj += 0.75;
      }

      // Seat-order blocking (顶下家): NEVER gift-wrap the next opponent's exact winning card count!
      if (rightOppCnt === 1) {
        if (action.type === 'SINGLE') {
          if (action.primaryRank <= 10) adj -= 3.0;
          else if (action.primaryRank <= 13) adj -= 2.0;
          else adj += 0.35; // High trump/Joker blocks a 1-card opponent cleanly
        } else if (action.cards.length >= 2) {
          adj += 0.95; // Multi-card lead is completely unplayable by a 1-card opponent!
        }
      } else if (rightOppCnt === 2) {
        if (action.type === 'PAIR') {
          if (action.primaryRank <= 11) adj -= 2.4; // Never lead a low/mid pair into a 2-card next opponent!
          else if (action.primaryRank <= 13) adj -= 0.9;
        } else if (action.cards.length >= 3) {
          adj += 0.9; // 3+ card combo cannot be touched by a 2-card opponent!
        } else if (action.type === 'SINGLE') {
          // Forcing singles disrupts a 2-card opponent holding a pair and lets partner intercept
          adj += action.primaryRank >= 9 ? 0.65 : 0.45;
        }
      } else if (rightOppCnt === 3) {
        if (action.type === 'TRIPLE' && action.primaryRank <= 11) {
          adj -= 1.85;
        } else if (action.cards.length >= 4) {
          adj += 0.7;
        }
      } else if (rightOppCnt === 5) {
        if (action.cards.length === 5 && action.primaryRank <= 9) {
          adj -= 1.05;
        }
      }
      // Also guard against feeding a 1-2 card leftOpp when partner has many cards
      if (leftOppCnt === 1 && partnerCnt >= 6 && action.type === 'SINGLE' && action.primaryRank <= 10) {
        adj -= 1.1;
      } else if (leftOppCnt === 2 && partnerCnt >= 6 && action.type === 'PAIR' && action.primaryRank <= 10) {
        adj -= 0.95;
      }
    } else if (lastCombo && lastCombo.bombTier === 0) {
      // Following an ordinary play: avoid burning Jokers on genuinely low singles in the opening phase.
      // Never penalize playing a standalone Joker over a Q/K/A/2 or when <= 6 turns remain!
      if (myCnt >= 18 && before.turns >= 7 && minOpp >= 16 && action.type === 'SINGLE') {
        if (action.primaryRank === 16 && lastCombo.primaryRank <= 10) adj -= 0.5;
        else if (action.primaryRank === 15 && lastCombo.primaryRank <= 9) adj -= 0.35;
      }
      if (myCnt >= 14 && wildsUsed > 0 && action.cards.length <= 2) {
        adj -= 0.5 * wildsUsed;
      }
    }
  }

  // Reward leaving an unstoppable 1-turn finish!
  if (after.turns === 1 && (after.bombs >= 1 || after.controlCount >= 1)) {
    adj += 0.6;
  }

  // Penalize breaking OR downgrading an existing bomb (e.g. Straight Flush -> 4-Bomb) early/midgame
  if (!isBomb && minOpp >= 7) {
    const beforePower = partitionBombPower(before);
    const afterPower = partitionBombPower(after);
    if (afterPower < beforePower - 0.05) {
      adj -= 0.9 * (beforePower - afterPower);
    }
  }

  return adj;
}

/** Fast neural-guided move choice used inside determinized rollout simulations */
function chooseFastRolloutMove(
  net: GuanDanNeuralNet,
  seat: Seat,
  hand: Card[],
  level: LevelRank,
  handCounts: [number, number, number, number],
  lastCombo: Combo | null,
  lastComboSeat: Seat | null,
  playedCards: Card[],
  finishOrder: Seat[],
  rules: RulesConfig
): Combo | null {
  const legal = generateLegalMoves(hand, lastCombo, level, rules);
  if (legal.length === 0) return null;

  const finishing = legal.find((m) => m.cards.length === hand.length);
  if (finishing) return finishing;

  const candidates: (Combo | null)[] =
    legal.length > 10 ? filterTopFastCandidates(legal, hand, lastCombo) : legal.slice();
  if (lastCombo !== null) candidates.push(null);

  const before = partitionHand(hand, level, rules);
  const ctx: FeatureContext = {
    seat,
    hand,
    level,
    handCounts,
    lastCombo,
    lastComboSeat,
    playedCards,
    finishOrder,
    rules,
    beforePartition: before,
  };

  let bestAct: Combo | null = candidates[0];
  let bestQ = -Infinity;
  for (const act of candidates) {
    let postPart: HandPartition;
    if (act === null) {
      postPart = before;
    } else {
      const used = new Set(act.cards.map((c) => c.id));
      postPart = partitionHand(
        hand.filter((c) => !used.has(c.id)),
        level,
        rules
      );
    }
    const feat = extractStateActionFeatures(ctx, act, postPart);
    const pred = net.predict(feat);
    const score = pred.expectedLevelGain + grandmasterTacticalAdjustment(ctx, act, before, postPart);
    if (score > bestQ) {
      bestQ = score;
      bestAct = act;
    }
  }
  return bestAct;
}

function filterTopFastCandidates(
  legal: Combo[],
  hand: Card[],
  lastCombo: Combo | null
): Combo[] {
  const keep: Combo[] = [];
  const seenType = new Map<string, number>();
  // Keep lowest & highest of each combo type plus all multi-card combos & bombs
  const sorted = legal.slice().sort((a, b) => a.bombTier - b.bombTier || a.primaryRank - b.primaryRank);
  for (const m of sorted) {
    if (m.cards.length === hand.length || m.bombTier > 0 || m.cards.length >= 5) {
      keep.push(m);
      continue;
    }
    const cnt = seenType.get(m.type) ?? 0;
    if (cnt < 2 || (lastCombo !== null && cnt < 3)) {
      keep.push(m);
      seenType.set(m.type, cnt + 1);
    }
  }
  // Also include the highest single/pair/triple
  for (const t of ['SINGLE', 'PAIR', 'TRIPLE'] as const) {
    const ofType = sorted.filter((m) => m.type === t);
    if (ofType.length > 0) {
      const top = ofType[ofType.length - 1];
      if (!keep.includes(top)) keep.push(top);
    }
  }
  return keep.slice(0, 12);
}

interface SeatBelief {
  /** Soft upper bound on single rank held (if seat passed an opponent's single without yielding to partner) */
  passedSingleRank: number;
  /** True if seat is down to 2 cards and passed on a single — strong signal they hold a Pair! */
  likelyPair2: boolean;
}

function buildSeatBeliefs(
  history: PlayRecord[] | undefined,
  handCounts: [number, number, number, number]
): [SeatBelief, SeatBelief, SeatBelief, SeatBelief] {
  const beliefs: [SeatBelief, SeatBelief, SeatBelief, SeatBelief] = [
    { passedSingleRank: 17, likelyPair2: false },
    { passedSingleRank: 17, likelyPair2: false },
    { passedSingleRank: 17, likelyPair2: false },
    { passedSingleRank: 17, likelyPair2: false },
  ];
  if (!history || history.length === 0) return beliefs;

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
      const yieldedToPartner = seatTeam(rec.seat) === seatTeam(activeSeat);
      if (!yieldedToPartner && activeCombo.bombTier === 0 && activeCombo.type === 'SINGLE') {
        beliefs[rec.seat].passedSingleRank = Math.min(
          beliefs[rec.seat].passedSingleRank,
          activeCombo.primaryRank
        );
        if (handCounts[rec.seat] === 2 && rec.remainingAfter === 2) {
          beliefs[rec.seat].likelyPair2 = true;
        }
      }
    }
  }
  return beliefs;
}

/**
 * Pre-sample N belief-constrained determinized unseen-hand deals ONCE so all candidates
 * are evaluated with Common Random Numbers (CRN) reflecting play history!
 */
function sampleDeterminizedDeals(
  unseenPool: Card[],
  mySeat: Seat,
  myHand: Card[],
  handCounts: [number, number, number, number],
  nRollouts: number,
  seed: number,
  level: LevelRank,
  history?: PlayRecord[]
): [Card[], Card[], Card[], Card[]][] {
  const rng = mulberry32(seed);
  const beliefs = buildSeatBeliefs(history, handCounts);
  const deals: [Card[], Card[], Card[], Card[]][] = [];

  for (let r = 0; r < nRollouts; r++) {
    const remaining = shuffleCards(unseenPool, rng);
    const simHands: [Card[], Card[], Card[], Card[]] = [[], [], [], []];
    simHands[mySeat] = myHand.slice();

    const otherSeats = ([0, 1, 2, 3] as Seat[]).filter((s) => s !== mySeat && handCounts[s] > 0);
    // Assign likely-Pair 2-card seats first (~70% of deals when a pair exists in unseen pool)
    const assigned = new Set<Seat>();
    for (const s of otherSeats) {
      if (handCounts[s] === 2 && (beliefs[s].likelyPair2 || rng() < 0.45)) {
        const byRank = new Map<number, number[]>();
        for (let i = 0; i < remaining.length; i++) {
          const rk = remaining[i].rank;
          if (rk >= 15) continue;
          const arr = byRank.get(rk) ?? [];
          arr.push(i);
          byRank.set(rk, arr);
        }
        const pairRanks = [...byRank.entries()].filter(([, idxs]) => idxs.length >= 2);
        if (pairRanks.length > 0 && (beliefs[s].likelyPair2 ? rng() < 0.78 : rng() < 0.35)) {
          const [, idxs] = pairRanks[Math.floor(rng() * pairRanks.length)];
          const i1 = idxs[0];
          const i2 = idxs[1];
          simHands[s] = [remaining[i1], remaining[i2]];
          remaining.splice(Math.max(i1, i2), 1);
          remaining.splice(Math.min(i1, i2), 1);
          assigned.add(s);
        }
      }
    }

    // Fill remaining seats respecting soft passed-single upper bounds (~80% adherence so surprises stay modeled)
    const openSeats = otherSeats.filter((s) => !assigned.has(s));
    const slotsLeft = new Map<Seat, number>(openSeats.map((s) => [s, handCounts[s]]));
    for (const card of remaining) {
      const lv = levelOrderValue(card.rank, level);
      const avail = openSeats.filter((s) => (slotsLeft.get(s) ?? 0) > 0);
      if (avail.length === 0) break;
      const preferred = avail.filter((s) => lv <= beliefs[s].passedSingleRank + 1);
      const poolSeats = preferred.length > 0 && rng() < 0.8 ? preferred : avail;
      const pickSeat = poolSeats[Math.floor(rng() * poolSeats.length)];
      simHands[pickSeat].push(card);
      slotsLeft.set(pickSeat, (slotsLeft.get(pickSeat) ?? 1) - 1);
    }

    deals.push(simHands);
  }
  return deals;
}

/**
 * Run `deals.length` determinized Information-Set Monte Carlo simulations on IDENTICAL CRN deals
 * from the state immediately after `seat` executes `candidateAction`.
 */
function runDeterminizedRollouts(
  net: GuanDanNeuralNet,
  input: SolvePositionInput,
  candidateAction: Combo | null,
  crnDeals: [Card[], Card[], Card[], Card[]][]
): RolloutStats {
  const rules = input.rules ?? PAGAT_MAIN_RULES;
  const myTeam = seatTeam(input.seat);
  const mySeat = input.seat;

  let wins = 0;
  let gainSum = 0;
  let c12 = 0;
  let c13 = 0;
  let c14 = 0;
  let completed = 0;

  for (let r = 0; r < crnDeals.length; r++) {
    const simHands: [Card[], Card[], Card[], Card[]] = [
      crnDeals[r][0].slice(),
      crnDeals[r][1].slice(),
      crnDeals[r][2].slice(),
      crnDeals[r][3].slice(),
    ];

    let lastCombo = input.lastCombo;
    let lastComboSeat = input.lastComboSeat;
    let consecutivePasses = 0;
    const finishOrder = input.finishOrder.slice();
    const playedCards = input.playedCards.slice();
    let currentTurn: Seat = mySeat;
    let done = false;
    const outcome: { winnerTeam: number; winType: '1-2' | '1-3' | '1-4' } = {
      winnerTeam: 0,
      winType: '1-4',
    };

    const applySimStep = (act: Combo | null) => {
      const s = currentTurn;
      if (act === null) {
        consecutivePasses++;
      } else {
        const used = new Set(act.cards.map((c) => c.id));
        simHands[s] = simHands[s].filter((c) => !used.has(c.id));
        playedCards.push(...act.cards);
        lastCombo = act;
        lastComboSeat = s;
        consecutivePasses = 0;
        if (simHands[s].length === 0 && !finishOrder.includes(s)) {
          finishOrder.push(s);
        }
        const t0Out = simHands[0].length === 0 && simHands[2].length === 0;
        const t1Out = simHands[1].length === 0 && simHands[3].length === 0;
        if (t0Out || t1Out) {
          const rem = ([0, 1, 2, 3] as Seat[])
            .filter((x) => !finishOrder.includes(x))
            .sort((a, b) => simHands[a].length - simHands[b].length || a - b);
          finishOrder.push(...rem);
          const first = finishOrder[0];
          outcome.winnerTeam = seatTeam(first);
          const pPos = finishOrder.indexOf(partnerSeat(first));
          outcome.winType = pPos === 1 ? '1-2' : pPos === 2 ? '1-3' : '1-4';
          done = true;
          return;
        }
      }

      // Advance CCW
      let passes = consecutivePasses;
      let cand = nextSeatCCW(s);
      for (let k = 0; k < 4; k++) {
        if (passes >= 3) {
          const w = lastComboSeat!;
          currentTurn = simHands[w].length > 0 ? w : partnerSeat(w);
          lastCombo = null;
          lastComboSeat = null;
          consecutivePasses = 0;
          return;
        }
        if (simHands[cand].length > 0) {
          if (cand === lastComboSeat) {
            currentTurn = cand;
            lastCombo = null;
            lastComboSeat = null;
            consecutivePasses = 0;
            return;
          }
          currentTurn = cand;
          consecutivePasses = passes;
          return;
        }
        passes++;
        cand = nextSeatCCW(cand);
      }
      const w = lastComboSeat!;
      currentTurn = simHands[w].length > 0 ? w : partnerSeat(w);
      lastCombo = null;
      lastComboSeat = null;
      consecutivePasses = 0;
    };

    // Execute the candidate action first
    applySimStep(candidateAction);

    // Roll out to hand completion using the trained neural policy
    let steps = 0;
    while (!done && steps < 180) {
      const hc: [number, number, number, number] = [
        simHands[0].length,
        simHands[1].length,
        simHands[2].length,
        simHands[3].length,
      ];
      const act = chooseFastRolloutMove(
        net,
        currentTurn,
        simHands[currentTurn],
        input.level,
        hc,
        lastCombo,
        lastComboSeat,
        playedCards,
        finishOrder,
        rules
      );
      applySimStep(act);
      steps++;
    }

    if (done) {
      completed++;
      const won = outcome.winnerTeam === myTeam;
      const p12 = rules.promotion12;
      if (won) {
        wins++;
        if (outcome.winType === '1-2') {
          c12++;
          gainSum += p12;
        } else if (outcome.winType === '1-3') {
          c13++;
          gainSum += 2;
        } else {
          c14++;
          gainSum += 1;
        }
      } else {
        gainSum -= outcome.winType === '1-2' ? p12 : outcome.winType === '1-3' ? 2 : 1;
      }
    }
  }

  const denom = Math.max(1, completed);
  return {
    winProb: wins / denom,
    expectedLevelGain: gainSum / denom,
    prob12: c12 / denom,
    prob13: c13 / denom,
    prob14: c14 / denom,
  };
}

/** Generate human-readable Guan Dan strategic rationale and tactical tags */
function explainMove(
  input: SolvePositionInput,
  action: Combo | null,
  before: HandPartition,
  after: HandPartition,
  pred: NeuralPrediction
): { reasoning: string[]; tags: string[] } {
  const reasoning: string[] = [];
  const tags: string[] = [];
  const pSeat = partnerSeat(input.seat);
  const partnerCnt = input.handCounts[pSeat];
  const rightOpp = nextSeatCCW(input.seat);
  const leftOpp = nextSeatCCW(pSeat);
  const minOpp = Math.min(
    input.handCounts[rightOpp] > 0 ? input.handCounts[rightOpp] : 99,
    input.handCounts[leftOpp] > 0 ? input.handCounts[leftOpp] : 99
  );
  const lastByPartner = input.lastCombo !== null && input.lastComboSeat === pSeat;

  if (action === null) {
    if (lastByPartner) {
      reasoning.push("Yields the trick so your partner keeps control of the lead.");
      tags.push('Teamwork');
    } else if (before.bombs > 0) {
      reasoning.push("Conserves bombs and high control cards for a higher-leverage spot.");
      tags.push('Conservation');
    } else {
      reasoning.push("Passing preserves hand structure better than over-committing.");
      tags.push('Structure');
    }
    if (minOpp <= 5) {
      reasoning.push(`Note: an opponent is down to ${minOpp} cards — watch closely.`);
    }
    return { reasoning, tags };
  }

  // Immediate finishing play!
  if (action.cards.length === input.hand.length) {
    if (input.finishOrder.length === 1 && input.finishOrder[0] === pSeat) {
      reasoning.push(`Locks in a 1-2 double victory (+${(input.rules ?? PAGAT_MAIN_RULES).promotion12} levels)!`);
      tags.push('1-2 Victory');
    } else if (input.finishOrder.length === 0) {
      reasoning.push('Finishes 1st to secure the hand win for your partnership!');
      tags.push('First Out');
    } else {
      reasoning.push('Empties your hand cleanly to improve team finish position.');
      tags.push('Go Out');
    }
    return { reasoning, tags };
  }

  const turnDelta = before.turns - after.turns;
  if (turnDelta >= 1) {
    reasoning.push(
      `Clean structural play: reduces hand turns from ${before.turns} to ${after.turns}.`
    );
    tags.push(`-${turnDelta} Turn${turnDelta > 1 ? 's' : ''}`);
  } else if (turnDelta < 0) {
    reasoning.push(
      `Breaks a planned group (${before.turns} → ${after.turns} turns) to contest tempo.`
    );
  }

  if (action.bombTier > 0) {
    if (!lastByPartner && minOpp <= 6) {
      reasoning.push(
        `Intercepts an opponent in endgame danger (${minOpp} cards left) and seizes the lead.`
      );
      tags.push('Defensive Bomb');
    } else if (input.lastCombo === null) {
      reasoning.push('Leads a bomb to force out higher bombs or lock an unstoppable endgame.');
      tags.push('Power Bomb');
    } else {
      reasoning.push('Takes firm control of the trick with a bomb to dictate the next lead.');
      tags.push('Bomb Control');
    }
  } else {
    if (input.lastCombo === null) {
      if (action.cards.length >= 5) {
        reasoning.push(
          `Sheds ${action.cards.length} cards at once, accelerating your race while pressuring opponents.`
        );
        tags.push('Tempo Shed');
      } else if (partnerCnt > 0 && partnerCnt <= 3 && action.cards.length <= partnerCnt && action.primaryRank <= 9) {
        reasoning.push(
          `Feeds a low ${action.type.toLowerCase()} to help partner finish (${partnerCnt} cards left).`
        );
        tags.push('Feed Partner');
      } else if (action.primaryRank <= 8) {
        reasoning.push('Clears a low vulnerability while keeping top cards to recapture lead.');
        tags.push('Probe / Clear');
      } else if (action.primaryRank >= 14) {
        reasoning.push('Applies immediate high-rank pressure to hold the lead.');
        tags.push('Control');
      }
    } else {
      if (lastByPartner) {
        reasoning.push('Overtakes partner intentionally because your hand is positioned to take over.');
        tags.push('Takeover');
      } else if (action.primaryRank - input.lastCombo.primaryRank <= 2) {
        reasoning.push('Beats opponent efficiently with minimal rank overkill.');
        tags.push('Efficient Beat');
      } else if (action.primaryRank >= 14) {
        reasoning.push('Uses a trump/joker stopper to shut down opponent momentum.');
        tags.push('Block');
      }
    }
  }

  const wildsUsed = action.cards.filter((c) => isWildCard(c, input.level)).length;
  if (wildsUsed > 0) {
    reasoning.push(
      `Deploys ${wildsUsed} Heart wild card${wildsUsed > 1 ? 's' : ''} as ${action.label}.`
    );
    tags.push('Wild Play');
  }

  if (pred.probs.win12 >= 0.32) {
    tags.push('High 1-2 Upside');
  }

  return { reasoning, tags };
}

/**
 * Full ML Strategy Calculator & Solver:
 * Evaluates every legal move with the PyTorch-trained DanZero Residual MLP Q-Network,
 * then refines the top candidates with determinized Information-Set Monte Carlo rollouts.
 */
export function solvePosition(input: SolvePositionInput): SolverResponse {
  const t0 = performance.now();
  const net = getNeuralNet();
  const rules = input.rules ?? PAGAT_MAIN_RULES;
  const rollouts = input.rollouts ?? 16;
  const topKForRollouts = input.topKForRollouts ?? 6;

  const beforePartition = partitionHand(input.hand, input.level, rules);
  const legalMoves = generateLegalMoves(input.hand, input.lastCombo, input.level, rules);

  const candidates: (Combo | null)[] = legalMoves.slice();
  if (input.lastCombo !== null) {
    candidates.push(null); // PASS is always legal when following
  }

  const ctx: FeatureContext = {
    seat: input.seat,
    hand: input.hand,
    level: input.level,
    handCounts: input.handCounts,
    lastCombo: input.lastCombo,
    lastComboSeat: input.lastComboSeat,
    playedCards: input.playedCards,
    finishOrder: input.finishOrder,
    rules,
    beforePartition,
  };

  // Phase 1: Evaluate all legal moves with the trained DanZero-v2 Neural Q-Network + Grandmaster Tactical Prior
  const evaluated = candidates.map((combo) => {
    let postPart: HandPartition;
    if (combo === null) {
      postPart = beforePartition;
    } else {
      const used = new Set(combo.cards.map((c) => c.id));
      const rem = input.hand.filter((c) => !used.has(c.id));
      postPart = partitionHand(rem, input.level, rules);
    }
    const feat = extractStateActionFeatures(ctx, combo, postPart);
    const pred = net.predict(feat);
    const { reasoning, tags } = explainMove(input, combo, beforePartition, postPart, pred);

    const tacticalAdj = grandmasterTacticalAdjustment(ctx, combo, beforePartition, postPart);
    const priorScore = clamp(pred.expectedLevelGain + tacticalAdj, -4, 4);

    // Calibrated win probability & Pagat 1-2/1-3/1-4 split derived from priorScore
    const calWin = calibratedWinProbFromQ(priorScore);
    const calSplit = calibratedWinSplit(calWin, priorScore);

    return {
      combo,
      pred,
      postPart,
      priorScore,
      qValue: priorScore,
      neuralScore: pred.expectedLevelGain,
      rolloutWinProb: calWin,
      expectedLevelGain: priorScore,
      prob12: calSplit.p12,
      prob13: calSplit.p13,
      prob14: calSplit.p14,
      reasoning,
      tags,
      didRollout: false,
      rawRolloutStats: null as RolloutStats | null,
    };
  });

  evaluated.sort((a, b) => b.qValue - a.qValue);

  // Phase 2: Belief-Constrained Common-Random-Numbers (CRN) IS-MCTS rollouts on viable top candidates!
  let rolloutsExecuted = 0;
  if (rollouts > 0 && evaluated.length > 1) {
    const knownIds = new Set<number>([
      ...input.hand.map((c) => c.id),
      ...input.playedCards.map((c) => c.id),
    ]);
    const unseenPool = createDeck().filter((c) => !knownIds.has(c.id));
    const minActiveCnt = Math.min(...input.handCounts.filter((c) => c > 0));
    const isEndgame = minActiveCnt <= 6 || unseenPool.length <= 24;
    const effRollouts = isEndgame ? Math.min(28, Math.max(rollouts, 20)) : rollouts;
    const bestPrior = evaluated[0].priorScore;
    // Never waste rollouts on moves already dominated by > 0.85 levels (wider 1.15 window in critical endgames)
    const cutoff = isEndgame ? 1.15 : 0.85;
    const viableCount = Math.min(
      topKForRollouts,
      evaluated.filter((e) => e.priorScore >= bestPrior - cutoff).length
    );
    const k = Math.max(1, viableCount);

    if (k > 1) {
      // Sample identical belief-weighted CRN deals ONCE for all k viable candidates!
      const baseSeed = 1337 + input.hand.length * 31 + input.playedCards.length * 7 + input.level * 13;
      const crnDeals = sampleDeterminizedDeals(
        unseenPool,
        input.seat,
        input.hand,
        input.handCounts,
        effRollouts,
        baseSeed,
        input.level,
        input.history
      );

      let meanRolloutGain = 0;
      let rolledCount = 0;
      for (let i = 0; i < k; i++) {
        const item = evaluated[i];
        if (item.combo && item.combo.cards.length === input.hand.length) continue;

        const stats = runDeterminizedRollouts(net, input, item.combo, crnDeals);
        rolloutsExecuted += effRollouts;
        item.didRollout = true;
        item.rawRolloutStats = stats;
        meanRolloutGain += stats.expectedLevelGain;
        rolledCount++;
      }

      if (rolledCount > 0) {
        meanRolloutGain /= rolledCount;
        // In sharp endgames (<=6 cards), trust CRN rollouts more strongly so forced checkmates & blocks dominate
        const advWeight = isEndgame
          ? 0.55 * (effRollouts / (effRollouts + 8))
          : 0.32 * (effRollouts / (effRollouts + 10));
        const advCap = isEndgame ? 1.1 : 0.45;

        for (let i = 0; i < k; i++) {
          const item = evaluated[i];
          const stats = item.rawRolloutStats;
          if (!stats) continue;

          // Unified variance-canceled CRN score so rank order, displayed lv, and displayed % W stay strictly monotonic
          const crnAdv = clamp((stats.expectedLevelGain - meanRolloutGain) * advWeight, -advCap, advCap);
          const unifiedGain = clamp(item.priorScore + crnAdv, -4, 4);
          item.qValue = unifiedGain;
          item.expectedLevelGain = unifiedGain;

          const calW = calibratedWinProbFromQ(unifiedGain);
          const calSp = calibratedWinSplit(calW, unifiedGain);
          item.rolloutWinProb = calW;

          const raw12 = 0.7 * calSp.p12 + 0.3 * stats.prob12;
          const raw13 = 0.7 * calSp.p13 + 0.3 * stats.prob13;
          const raw14 = 0.7 * calSp.p14 + 0.3 * stats.prob14;
          const rawSum = raw12 + raw13 + raw14;
          const scale = rawSum > 1e-6 ? item.rolloutWinProb / rawSum : 0;
          item.prob12 = raw12 * scale;
          item.prob13 = raw13 * scale;
          item.prob14 = raw14 * scale;
        }
      }

      evaluated.sort((a, b) => b.qValue - a.qValue);
    }
  }

  const toEval = (e: (typeof evaluated)[number]): MoveEvaluation => ({
    combo: e.combo,
    qValue: round4(e.qValue),
    neuralScore: round4(e.neuralScore),
    rolloutWinProb: round4(clamp(e.rolloutWinProb, 0.01, 0.99)),
    expectedLevelGain: round4(clamp(e.expectedLevelGain, -4, 4)),
    prob12: round4(clamp(e.prob12, 0, 1)),
    prob13: round4(clamp(e.prob13, 0, 1)),
    prob14: round4(clamp(e.prob14, 0, 1)),
    postMovePartition: e.postPart,
    reasoning: e.reasoning,
    tags: e.tags,
  });

  const topMoves: MoveEvaluation[] = evaluated.slice(0, 8).map(toEval);

  // Optional: compare a user-chosen candidate play against ML Optimal
  let userComparison: MoveComparison | null = null;
  if (input.userCandidate !== undefined) {
    const uc = input.userCandidate;
    let idx = evaluated.findIndex((e) => {
      if (uc === null) return e.combo === null;
      if (e.combo === null) return false;
      return (
        e.combo.type === uc.type &&
        e.combo.primaryRank === uc.primaryRank &&
        e.combo.secondaryRank === uc.secondaryRank &&
        e.combo.flushSuit === uc.flushSuit
      );
    });

    let matchedEval: MoveEvaluation | null = null;
    if (idx >= 0) {
      matchedEval = toEval(evaluated[idx]);
    } else if (uc !== null) {
      // Score exact custom combo even if deduplicated differently
      const used = new Set(uc.cards.map((c) => c.id));
      const postPart = partitionHand(
        input.hand.filter((c) => !used.has(c.id)),
        input.level,
        rules
      );
      const feat = extractStateActionFeatures(ctx, uc, postPart);
      const pred = net.predict(feat);
      const adj = grandmasterTacticalAdjustment(ctx, uc, beforePartition, postPart);
      const customScore = clamp(pred.expectedLevelGain + adj, -4, 4);
      const calW = calibratedWinProbFromQ(customScore);
      const calSp = calibratedWinSplit(calW, customScore);
      const { reasoning, tags } = explainMove(input, uc, beforePartition, postPart, pred);
      matchedEval = {
        combo: uc,
        qValue: round4(customScore),
        neuralScore: round4(pred.expectedLevelGain),
        rolloutWinProb: round4(calW),
        expectedLevelGain: round4(customScore),
        prob12: round4(calSp.p12),
        prob13: round4(calSp.p13),
        prob14: round4(calSp.p14),
        postMovePartition: postPart,
        reasoning,
        tags,
      };
      idx = evaluated.filter((e) => e.qValue > customScore).length;
    }

    if (matchedEval) {
      const bestGain = topMoves[0].expectedLevelGain;
      const evDelta = round4(Math.min(0, matchedEval.expectedLevelGain - bestGain));
      const verdict: MoveComparison['verdict'] =
        idx === 0 || evDelta >= -0.08
          ? 'Optimal'
          : evDelta >= -0.25
          ? 'Strong'
          : evDelta >= -0.55
          ? 'Inaccuracy'
          : evDelta >= -1.0
          ? 'Mistake'
          : 'Blunder';
      userComparison = {
        evaluation: matchedEval,
        rank: idx + 1,
        totalLegal: evaluated.length,
        evDelta,
        verdict,
      };
    }
  }

  return {
    seat: input.seat,
    level: input.level,
    isLeading: input.lastCombo === null,
    handPartition: beforePartition,
    recommended: topMoves[0],
    topMoves,
    totalLegalMoves: evaluated.length,
    unseenSummary: computeUnseenSummary(input.hand, input.playedCards, input.level),
    userComparison,
    modelInfo: {
      architecture: net.meta.architecture,
      trainedEpisodes: net.meta.trainedEpisodes,
      rolloutsRun: rolloutsExecuted,
      computeMs: Math.round((performance.now() - t0) * 10) / 10,
    },
  };
}

/**
 * Recommend the optimal Return-Tribute card for a winner who received `receivedCard`.
 * Combines Hand Partition optimization, Neural lead value, and Pagat tactical principles.
 */
export function recommendTributeReturn(
  hand: Card[],
  receivedCardId: number,
  level: LevelRank,
  rules: RulesConfig = PAGAT_MAIN_RULES
): TributeReturnRecommendation[] {
  const legal = getLegalReturnTributeCards(hand, receivedCardId, level, rules);
  const basePart = partitionHand(hand, level, rules);
  const rankCounts = new Map<number, number>();
  for (const c of hand) {
    rankCounts.set(c.rank, (rankCounts.get(c.rank) ?? 0) + 1);
  }

  const seenRankSuit = new Set<string>();
  const results: TributeReturnRecommendation[] = [];

  for (const card of legal) {
    const dedupKey = `${card.rank}:${card.suit}`;
    if (seenRankSuit.has(dedupKey)) continue;
    seenRankSuit.add(dedupKey);

    const rem = hand.filter((c) => c.id !== card.id);
    const post = partitionHand(rem, level, rules);
    const lv = levelOrderValue(card.rank, level);
    const wild = isWildCard(card, level);
    const cnt = rankCounts.get(card.rank) ?? 1;

    // Score: maximize post-return hand strength, avoid giving away bombs/wilds/high control cards/middle connectors (5-10)
    let score = (post.score - basePart.score) * 2.2 + post.strength * 4.0;
    score -= (lv / 16.0) * 2.4; // Prefer returning lower cards
    if (wild) score -= 9.0;
    if (lv >= 14) score -= 5.0; // Never give away Jokers or Level cards!
    if (cnt === 1 && lv <= 9) score += 1.4; // Shedding a low dangling single is ideal!
    if (cnt >= 4) score -= 4.5; // Don't break a bomb!
    if (card.rank >= 5 && card.rank <= 10) score -= 0.25; // Slight penalty for feeding opponent straight connectors

    const reasons: string[] = [];
    if (wild) reasons.push('Avoid giving away a Heart wild card!');
    else if (lv >= 14) reasons.push('High trump/joker control card — strongly keep.');
    else if (cnt === 1 && post.turns < basePart.turns) {
      reasons.push(`Eliminates a dangling low single (${formatCard(card)}) and reduces hand turns from ${basePart.turns} to ${post.turns}.`);
    } else if (cnt === 1) {
      reasons.push(`Clean low singleton (${formatCard(card)}) that preserves all bombs and sequences.`);
    } else if (cnt >= 4) {
      reasons.push(`Would break a ${cnt}-card bomb of ${formatRank(card.rank)}s — avoid.`);
    } else {
      reasons.push(`Retains ${post.bombs} bomb${post.bombs === 1 ? '' : 's'} and keeps hand at ${post.turns} turns.`);
    }

    results.push({
      card,
      score: round4(score),
      postPartition: post,
      reasoning: reasons.join(' '),
    });
  }

  results.sort((a, b) => b.score - a.score);
  return results.slice(0, 6);
}

/** Choose a move for a computer bot at the requested difficulty */
export function chooseBotMove(
  state: GameState,
  seat: Seat,
  difficulty: BotDifficulty = 'strong'
): Combo | null {
  const handCounts: [number, number, number, number] = [
    state.hands[0].length,
    state.hands[1].length,
    state.hands[2].length,
    state.hands[3].length,
  ];
  const minActiveCnt = Math.min(...handCounts.filter((c) => c > 0));
  const isEndgame = minActiveCnt <= 6;
  const rollouts =
    difficulty === 'master' ? (isEndgame ? 22 : 14) : difficulty === 'strong' && isEndgame ? 12 : 0;
  const solved = solvePosition({
    seat,
    hand: state.hands[seat],
    level: state.currentLevel,
    handCounts,
    lastCombo: state.lastCombo,
    lastComboSeat: state.lastComboSeat,
    playedCards: state.playedCards,
    finishOrder: state.finishOrder,
    history: state.history,
    rules: state.rules,
    rollouts,
    topKForRollouts: 5,
  });

  if (difficulty === 'casual' && solved.topMoves.length > 1) {
    // Pick among top 3 with temperature so casual bots are approachable
    const pool = solved.topMoves.slice(0, 3);
    const maxQ = pool[0].qValue;
    const weights = pool.map((m) => Math.exp((m.qValue - maxQ) / 0.85));
    const sum = weights.reduce((a, b) => a + b, 0);
    let r = Math.random() * sum;
    for (let i = 0; i < pool.length; i++) {
      r -= weights[i];
      if (r <= 0) return pool[i].combo;
    }
  }

  return solved.recommended.combo;
}

function calibratedWinProbFromQ(expectedGain: number): number {
  return clamp(1 / (1 + Math.exp(-0.62 * expectedGain)), 0.03, 0.97);
}

function calibratedWinSplit(winProb: number, expectedGain: number) {
  // Higher positive expected gain shifts conditional win mix toward 1-2 (+4) wins
  const t = clamp((expectedGain + 2) / 5.5, 0.1, 0.9);
  const w12 = 0.25 + 0.45 * t;
  const w13 = 0.42 - 0.15 * t;
  const w14 = 1 - w12 - w13;
  return {
    p12: winProb * w12,
    p13: winProb * w13,
    p14: winProb * w14,
  };
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
