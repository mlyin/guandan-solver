import { describe, expect, it } from 'vitest';
import {
  Card,
  CardRank,
  GameState,
  LevelRank,
  PAGAT_MAIN_RULES,
  Suit,
} from '../shared/types.js';
import {
  createDeck,
  getLegalReturnTributeCards,
  getLegalTributeCards,
  isWildCard,
  levelOrderValue,
  nextSeatCCW,
  rankFromLevelOrder,
} from '../shared/rules.js';
import {
  canBeat,
  classifyCards,
  generateLegalMoves,
  isAllAcesCombo,
} from '../shared/combinations.js';
import {
  applyPlay,
  createMatch,
  dealNextHand,
  submitTributeLeadChoice,
  submitTributePay,
  submitTributePick,
  submitTributeReturn,
} from '../shared/gameEngine.js';
import { partitionHand } from '../shared/partition.js';

let nextTestCardId = 1000;
function mk(rank: CardRank, suit: Suit = 'S', deck: 0 | 1 = 0): Card {
  return { id: nextTestCardId++, rank, suit, deck };
}

describe('Pagat Guan Dan Rules Engine', () => {
  it('creates an exact 108-card double deck with 4 jokers', () => {
    const deck = createDeck();
    expect(deck.length).toBe(108);
    expect(deck.filter((c) => c.rank === 15).length).toBe(2);
    expect(deck.filter((c) => c.rank === 16).length).toBe(2);
    expect(new Set(deck.map((c) => c.id)).size).toBe(108);
  });

  it('orders cards strictly by Pagat level order', () => {
    // At level 2: 3 < ... < A < 2 < BJ < RJ
    expect(levelOrderValue(3, 2)).toBeLessThan(levelOrderValue(14, 2));
    expect(levelOrderValue(14, 2)).toBeLessThan(levelOrderValue(2, 2));
    expect(levelOrderValue(2, 2)).toBeLessThan(levelOrderValue(15, 2));
    expect(levelOrderValue(15, 2)).toBeLessThan(levelOrderValue(16, 2));

    // At level 8: 2 < 7 < 9 < A < 8 < BJ < RJ
    expect(levelOrderValue(7, 8)).toBeLessThan(levelOrderValue(9, 8));
    expect(levelOrderValue(14, 8)).toBeLessThan(levelOrderValue(8, 8));
    expect(levelOrderValue(8, 8)).toBeLessThan(levelOrderValue(15, 8));
  });

  it('enforces all 7 ordinary combinations and Pagat wildcard disambiguation', () => {
    // Pagat exact example: at level 4, 4H 4H 8 8 9 9 can be Tube 7-8-9, Tube 8-9-10, OR Plate 8-9!
    const cards = [
      mk(4, 'H', 0),
      mk(4, 'H', 1),
      mk(8, 'S', 0),
      mk(8, 'C', 0),
      mk(9, 'D', 0),
      mk(9, 'S', 0),
    ];
    const interps = classifyCards(cards, 4);
    const typesAndRanks = interps.map((c) => `${c.type}:${c.declaredRank}`);
    expect(typesAndRanks).toContain('TUBE:9');
    expect(typesAndRanks).toContain('TUBE:10');
    expect(typesAndRanks).toContain('PLATE:9');

    // Wild card single equals level card (neither beats the other)
    const wild6 = classifyCards([mk(6, 'H')], 6)[0];
    const spade6 = classifyCards([mk(6, 'S')], 6)[0];
    expect(canBeat(wild6, spade6)).toBe(false);
    expect(canBeat(spade6, wild6)).toBe(false);

    // Pair of BJ + RJ is NOT valid; BJ + BJ and RJ + RJ ARE valid; wild + joker is NOT valid
    expect(classifyCards([mk(15, 'J'), mk(16, 'J')], 2)).toHaveLength(0);
    expect(classifyCards([mk(15, 'J', 0), mk(15, 'J', 1)], 2)[0].type).toBe('PAIR');
    expect(classifyCards([mk(2, 'H'), mk(16, 'J')], 2)).toHaveLength(0);

    // Full house ranked by triple ONLY: 8-8-8-K-K cannot beat 8-8-8-5-5
    const fh1 = classifyCards([mk(8,'S'), mk(8,'C'), mk(8,'D'), mk(5,'S'), mk(5,'C')], 2)[0];
    const fh2 = classifyCards([mk(8,'S'), mk(8,'C'), mk(8,'D'), mk(13,'S'), mk(13,'C')], 2)[0];
    expect(fh1.type).toBe('FULL_HOUSE');
    expect(canBeat(fh2, fh1)).toBe(false);

    // Level cards take natural position in straights: at level 7, 6-7-8-9-10 is valid, 6-8-9-10-J is NOT
    const stGood = classifyCards([mk(6,'S'), mk(7,'C'), mk(8,'D'), mk(9,'S'), mk(10,'C')], 7);
    expect(stGood.some((c) => c.type === 'STRAIGHT' && c.primaryRank === 10)).toBe(true);
    const stBad = classifyCards([mk(6,'S'), mk(8,'C'), mk(9,'D'), mk(10,'S'), mk(11,'C')], 7);
    expect(stBad).toHaveLength(0);

    // A-2-3-4-5 is lowest straight (rank 5), K-A-2-3-4 is illegal
    const lowSt = classifyCards([mk(14,'S'), mk(2,'C'), mk(3,'D'), mk(4,'S'), mk(5,'C')], 7);
    expect(lowSt[0].type).toBe('STRAIGHT');
    expect(lowSt[0].primaryRank).toBe(5);
    expect(classifyCards([mk(13,'S'), mk(14,'C'), mk(2,'D'), mk(3,'S'), mk(4,'C')], 7)).toHaveLength(0);

    // Low tube A-A-2-2-3-3 and low plate A-A-A-2-2-2 are valid
    const lowTube = classifyCards([mk(14,'S'), mk(14,'C'), mk(2,'D'), mk(2,'S'), mk(3,'C'), mk(3,'D')], 7);
    expect(lowTube.some((c) => c.type === 'TUBE' && c.primaryRank === 3)).toBe(true);
    const lowPlate = classifyCards([mk(14,'S'), mk(14,'C'), mk(14,'D'), mk(2,'S'), mk(2,'C'), mk(2,'D')], 7);
    expect(lowPlate.some((c) => c.type === 'PLATE' && c.primaryRank === 2)).toBe(true);
  });

  it('enforces the exact 9-tier Pagat bomb hierarchy', () => {
    // At level 4: AAAA < 4444 < 22222 < 44444 < Straight Flush A-2-3-4-5 < 222222 < ... < 4-Jokers
    const level: LevelRank = 4;
    const b4A = classifyCards([mk(14,'S'), mk(14,'C'), mk(14,'D'), mk(14,'H')], level)[0];
    const b4Lv = classifyCards([mk(4,'S'), mk(4,'C'), mk(4,'D'), mk(4,'H')], level)[0];
    const b5Low = classifyCards([mk(2,'S'), mk(2,'C'), mk(2,'D'), mk(2,'H'), mk(2,'S',1)], level)[0];
    const b5Lv = classifyCards([mk(4,'S'), mk(4,'C'), mk(4,'D'), mk(4,'H'), mk(4,'S',1)], level)[0];
    const sfLow = classifyCards([mk(14,'S'), mk(2,'S'), mk(3,'S'), mk(4,'S'), mk(5,'S')], level)[0];
    const b6Low = classifyCards([mk(2,'S'), mk(2,'C'), mk(2,'D'), mk(2,'H'), mk(2,'S',1), mk(2,'C',1)], level)[0];
    const b10 = classifyCards([
      mk(9,'S',0), mk(9,'C',0), mk(9,'D',0), mk(9,'H',0),
      mk(9,'S',1), mk(9,'C',1), mk(9,'D',1), mk(9,'H',1),
      mk(4,'H',0), mk(4,'H',1),
    ], level)[0];
    const j4 = classifyCards([mk(15,'J',0), mk(15,'J',1), mk(16,'J',0), mk(16,'J',1)], level)[0];

    expect(sfLow.type).toBe('STRAIGHT_FLUSH');
    expect(b10.type).toBe('BOMB_10');
    expect(j4.type).toBe('FOUR_JOKERS');

    expect(canBeat(b4Lv, b4A)).toBe(true);
    expect(canBeat(b5Low, b4Lv)).toBe(true);
    expect(canBeat(b5Lv, b5Low)).toBe(true);
    expect(canBeat(sfLow, b5Lv)).toBe(true);
    expect(canBeat(b6Low, sfLow)).toBe(true);
    expect(canBeat(b10, b6Low)).toBe(true);
    expect(canBeat(j4, b10)).toBe(true);
    expect(canBeat(b10, j4)).toBe(false);
  });

  it('handles counterclockwise play, passing, partner inheriting lead, and 1-2 (+4) promotion', () => {
    expect(nextSeatCCW(0)).toBe(1); // S -> E
    expect(nextSeatCCW(1)).toBe(2); // E -> N
    expect(nextSeatCCW(2)).toBe(3); // N -> W
    expect(nextSeatCCW(3)).toBe(0); // W -> S

    let state = createMatch(PAGAT_MAIN_RULES, () => 0.42);
    // Construct a clean miniature endgame to verify partner lead inheritance ("jie feng") & 1-2 promotion
    const cS = mk(16, 'J'); // South plays RJ and empties hand!
    const cN = mk(5, 'S');  // North holds 5S
    const cE = mk(3, 'S');  // East cannot beat RJ
    const cW = mk(4, 'S');  // West cannot beat RJ
    state = {
      ...state,
      currentLevel: 2,
      currentTurn: 0,
      lastCombo: null,
      lastComboSeat: null,
      hands: [[cS], [cE], [cN], [cW]],
    };

    const playRJ = classifyCards([cS], 2)[0];
    state = applyPlay(state, 0, playRJ);
    expect(state.finishOrder).toEqual([0]);
    expect(state.currentTurn).toBe(1); // East
    state = applyPlay(state, 1, null); // East passes
    expect(state.currentTurn).toBe(2); // North
    state = applyPlay(state, 2, null); // North passes
    expect(state.currentTurn).toBe(3); // West
    state = applyPlay(state, 3, null); // West passes -> 3 consecutive passes -> South won trick -> Partner North inherits lead!
    expect(state.currentTurn).toBe(2);
    expect(state.lastCombo).toBeNull();

    // North plays 5S -> Team 0 gets 1-2 win -> +4 levels from 2 to 6!
    const play5 = classifyCards([cN], 2)[0];
    state = applyPlay(state, 2, play5);
    expect(state.phase).toBe('HAND_OVER');
    expect(state.lastHandSummary?.winType).toBe('1-2');
    expect(state.lastHandSummary?.promotion).toBe(4);
    expect(state.teamLevels[0]).toBe(6);
    expect(state.declarers).toBe(0);
  });

  it('enforces Pagat Level A special rules: 3-attempt demotion & all-Aces finish demotion', () => {
    // 1. All-Aces finish demotion: Team 0 is declarer on A, Team 1 finishes 1st with pair of Aces
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.1);
    const a1 = mk(14, 'S', 0);
    const a2 = mk(14, 'C', 0);
    const k1 = mk(13, 'S', 0);
    let state: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [14, 10],
      currentLevel: 14,
      currentTurn: 1, // East (Team 1)
      lastCombo: null,
      lastComboSeat: null,
      hands: [[mk(3, 'S')], [a1, a2], [mk(4, 'S')], [k1]],
    };
    const pairA = classifyCards([a1, a2], 14)[0];
    expect(isAllAcesCombo(pairA)).toBe(true);
    state = applyPlay(state, 1, pairA); // East finishes 1st with Pair of Aces
    state = applyPlay(state, 2, null);
    state = applyPlay(state, 3, null);
    state = applyPlay(state, 0, null); // West (partner of East) inherits lead
    expect(state.currentTurn).toBe(3);
    state = applyPlay(state, 3, classifyCards([k1], 14)[0]); // West finishes 2nd -> Team 1 1-2 win!
    expect(state.teamLevels[0]).toBe(2); // Demoted to Level 2!
    expect(state.teamLevels[1]).toBe(14); // Team 1 promoted 10 -> A!
    expect(state.lastHandSummary?.demotedTeam).toBe(0);

    // 2. 3 unsuccessful Level A attempts (winning 1-4 for 3rd time) -> demoted to 2 as declarers
    let st3: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [14, 5],
      aceAttempts: [2, 0], // Already failed twice
      currentLevel: 14,
      currentTurn: 0,
      finishOrder: [0, 1], // South 1st, East 2nd already
      hands: [[], [], [mk(3, 'S')], [mk(10, 'S')]],
      lastCombo: null,
      lastComboSeat: null,
    };
    st3.currentTurn = 3; // West plays 10S to finish 3rd -> South(1)-North(4) = 1-4 win on 3rd attempt!
    st3 = applyPlay(st3, 3, classifyCards([st3.hands[3][0]], 14)[0]);
    expect(st3.lastHandSummary?.winType).toBe('1-4');
    expect(st3.lastHandSummary?.demotedTeam).toBe(0);
    expect(st3.teamLevels[0]).toBe(2);
    expect(st3.aceAttempts[0]).toBe(0);
    expect(st3.declarers).toBe(0); // Still declarers, now at level 2!
  });

  it('enforces Pagat Tribute, Anti-Tribute, Return Tribute, and Tied-Rank choice', () => {
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.25);
    // Simulate a finished 1-2 hand where Team 0 (South=1st, North=2nd) beat Team 1 (East, West)
    const handOver: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [6, 2],
      phase: 'HAND_OVER',
      lastHandSummary: {
        handNumber: 1,
        level: 2,
        declarersBefore: null,
        finishOrder: [0, 2, 1, 3],
        winnerTeam: 0,
        winType: '1-2',
        promotion: 4,
        demotedTeam: null,
        teamLevelsAfter: [6, 2],
        matchWinner: null,
      },
    };
    const next = dealNextHand(handOver, () => 0.33);
    expect(next.currentLevel).toBe(6);

    if (next.tribute?.antiTribute) {
      expect(next.phase).toBe('PLAYING');
      expect(next.currentTurn).toBe(0); // 1st finisher leads on anti-tribute!
    } else {
      expect(next.phase).toBe('TRIBUTE_PAY');
      // Legal tribute cards exclude wild 6H!
      let st = next;
      while (st.phase === 'TRIBUTE_PAY') {
        const seat = st.tribute!.pendingPaySeats[0];
        const legal = getLegalTributeCards(st.hands[seat], st.currentLevel);
        expect(legal.every((c) => !(c.suit === 'H' && c.rank === 6))).toBe(true);
        st = submitTributePay(st, seat, legal[0].id);
      }
      if (st.phase === 'TRIBUTE_PICK') {
        st = submitTributePick(st, st.tribute!.tiedRankChoiceSeat!, st.tribute!.paid[0].card.id);
      }
      expect(st.phase).toBe('TRIBUTE_RETURN');
      while (st.phase === 'TRIBUTE_RETURN') {
        const seat = st.tribute!.pendingReturnSeats[0];
        const received = st.tribute!.paid.find((p) => p.toSeat === seat)!;
        const retCard = st.hands[seat].find((c) => c.id !== received.card.id)!;
        st = submitTributeReturn(st, seat, retCard.id);
      }
      if (st.phase === 'TRIBUTE_LEAD_CHOICE') {
        st = submitTributeLeadChoice(st, st.tribute!.tiedLeadChoiceSeat!, st.tribute!.liableSeats[0]);
      }
      expect(st.phase).toBe('PLAYING');
      expect(st.hands.every((h) => h.length === 27)).toBe(true);
    }
  });

  it('generates legal moves and partitions a 27-card hand cleanly', () => {
    const state = createMatch(PAGAT_MAIN_RULES, () => 0.5);
    const hand = state.hands[0];
    const part = partitionHand(hand, state.currentLevel);
    expect(part.turns).toBeGreaterThan(0);
    expect(part.turns).toBeLessThanOrEqual(27);
    const totalGroupedCards = part.groups.reduce((acc, g) => acc + g.cards.length, 0);
    expect(totalGroupedCards).toBe(27);

    const leadMoves = generateLegalMoves(hand, null, state.currentLevel);
    expect(leadMoves.length).toBeGreaterThan(5);
    // Every generated move must pass classifyCards!
    for (const m of leadMoves) {
      const checked = classifyCards(m.cards, state.currentLevel);
      expect(checked.some((c) => c.type === m.type && c.primaryRank === m.primaryRank)).toBe(true);
    }
  });

  it('enforces Level A clearing rules: 1-2 & 1-3 clear under main rules, only12WinsLevelA blocks 1-3, 1-4 increments aceAttempts', () => {
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.15);

    // A) Declarer Team 0 on Level A wins 1-2 -> MATCH_OVER, matchWinner = 0
    let st12: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [14, 10],
      aceAttempts: [1, 0],
      currentLevel: 14,
      finishOrder: [0],
      hands: [[], [mk(7, 'S')], [mk(9, 'S')], [mk(8, 'S')]],
      currentTurn: 2,
      lastCombo: null,
      lastComboSeat: null,
    };
    st12 = applyPlay(st12, 2, classifyCards([st12.hands[2][0]], 14)[0]);
    expect(st12.phase).toBe('MATCH_OVER');
    expect(st12.matchWinner).toBe(0);
    expect(st12.lastHandSummary?.winType).toBe('1-2');

    // B) Declarer Team 0 on Level A wins 1-3 under PAGAT_MAIN_RULES (only12WinsLevelA: false) -> MATCH_OVER!
    let st13Main: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [14, 10],
      aceAttempts: [0, 0],
      currentLevel: 14,
      finishOrder: [0, 1], // South 1st, East 2nd
      hands: [[], [], [mk(9, 'S')], [mk(8, 'S')]],
      currentTurn: 2, // North finishes 3rd -> 1-3 win!
      lastCombo: null,
      lastComboSeat: null,
    };
    st13Main = applyPlay(st13Main, 2, classifyCards([st13Main.hands[2][0]], 14)[0]);
    expect(st13Main.phase).toBe('MATCH_OVER');
    expect(st13Main.matchWinner).toBe(0);
    expect(st13Main.lastHandSummary?.winType).toBe('1-3');

    // C) Same 1-3 win under variant only12WinsLevelA: true -> does NOT win match, increments aceAttempts!
    let st13Var: GameState = {
      ...base,
      rules: { ...PAGAT_MAIN_RULES, only12WinsLevelA: true },
      declarers: 0,
      teamLevels: [14, 10],
      aceAttempts: [0, 0],
      currentLevel: 14,
      finishOrder: [0, 1],
      hands: [[], [], [mk(9, 'S')], [mk(8, 'S')]],
      currentTurn: 2,
      lastCombo: null,
      lastComboSeat: null,
    };
    st13Var = applyPlay(st13Var, 2, classifyCards([st13Var.hands[2][0]], 14)[0]);
    expect(st13Var.phase).toBe('HAND_OVER');
    expect(st13Var.matchWinner).toBeNull();
    expect(st13Var.teamLevels[0]).toBe(14);
    expect(st13Var.aceAttempts[0]).toBe(1);
    expect(st13Var.declarers).toBe(0);

    // D) Declarer Team 0 on Level A wins 1-4 (attempt 1 -> 2) -> stays on A, aceAttempts increments
    let st14: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [14, 8],
      aceAttempts: [1, 0],
      currentLevel: 14,
      finishOrder: [0, 1], // South 1st, East 2nd
      hands: [[], [], [mk(3, 'S')], [mk(10, 'S')]],
      currentTurn: 3, // West finishes 3rd -> South(1)-North(4) = 1-4!
      lastCombo: null,
      lastComboSeat: null,
    };
    st14 = applyPlay(st14, 3, classifyCards([st14.hands[3][0]], 14)[0]);
    expect(st14.phase).toBe('HAND_OVER');
    expect(st14.matchWinner).toBeNull();
    expect(st14.lastHandSummary?.winType).toBe('1-4');
    expect(st14.teamLevels[0]).toBe(14);
    expect(st14.aceAttempts[0]).toBe(2);
    expect(st14.declarers).toBe(0);
  });

  it('requires being declarer on Level A to clear the match (non-declarer on A winning 1-2 only captures declarership)', () => {
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.19);
    let st: GameState = {
      ...base,
      declarers: 1, // Team 1 is declarer on Level 12, while Team 0 is already on Level A!
      teamLevels: [14, 12],
      aceAttempts: [0, 0],
      currentLevel: 12,
      finishOrder: [0],
      hands: [[], [mk(6, 'S')], [mk(10, 'S')], [mk(7, 'S')]],
      currentTurn: 2, // North finishes 2nd -> Team 0 wins 1-2 while NOT declarer!
      lastCombo: null,
      lastComboSeat: null,
    };
    st = applyPlay(st, 2, classifyCards([st.hands[2][0]], 12)[0]);
    expect(st.phase).toBe('HAND_OVER');
    expect(st.matchWinner).toBeNull();
    expect(st.declarers).toBe(0);
    expect(st.teamLevels[0]).toBe(14);
    expect(st.aceAttempts[0]).toBe(0);
  });

  it('enforces 3-attempt Level A reset across non-consecutive losses and demotion variants (2, K, opponents)', () => {
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.21);

    // Variant '2': Team 0 on A already has 2 prior (non-consecutive) failures and loses hand to Team 1 (non-Ace finish)
    let st2: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [14, 9],
      aceAttempts: [2, 0],
      currentLevel: 14,
      finishOrder: [1], // East 1st (non-Aces finish)
      firstFinisherLastCombo: classifyCards([mk(13, 'S')], 14)[0],
      hands: [[mk(4, 'S')], [], [mk(5, 'S')], [mk(10, 'S')]],
      currentTurn: 3, // West finishes 2nd -> Team 1 wins 1-2!
      lastCombo: null,
      lastComboSeat: null,
    };
    st2 = applyPlay(st2, 3, classifyCards([st2.hands[3][0]], 14)[0]);
    expect(st2.lastHandSummary?.demotedTeam).toBe(0);
    expect(st2.teamLevels[0]).toBe(2);
    expect(st2.aceAttempts[0]).toBe(0);
    expect(st2.teamLevels[1]).toBe(13); // Team 1 promoted 9 -> 13 (+4)
    expect(st2.declarers).toBe(1);

    // Variant 'K': 3rd failed Level A attempt demotes to K (13)
    let stK: GameState = {
      ...st2,
      rules: { ...PAGAT_MAIN_RULES, threeFailedADemotion: 'K' },
      declarers: 0,
      teamLevels: [14, 7],
      aceAttempts: [2, 0],
      phase: 'PLAYING',
      finishOrder: [0, 1],
      hands: [[], [], [mk(3, 'S')], [mk(10, 'S')]],
      currentTurn: 3,
      lastCombo: null,
      lastComboSeat: null,
    };
    stK = applyPlay(stK, 3, classifyCards([stK.hands[3][0]], 14)[0]);
    expect(stK.lastHandSummary?.demotedTeam).toBe(0);
    expect(stK.teamLevels[0]).toBe(13);
    expect(stK.aceAttempts[0]).toBe(0);

    // Variant 'opponents': 3rd failed Level A attempt demotes to opponents' level (7)
    let stOpp: GameState = {
      ...st2,
      rules: { ...PAGAT_MAIN_RULES, threeFailedADemotion: 'opponents' },
      declarers: 0,
      teamLevels: [14, 7],
      aceAttempts: [2, 0],
      phase: 'PLAYING',
      finishOrder: [0, 1],
      hands: [[], [], [mk(3, 'S')], [mk(10, 'S')]],
      currentTurn: 3,
      lastCombo: null,
      lastComboSeat: null,
    };
    stOpp = applyPlay(stOpp, 3, classifyCards([stOpp.hands[3][0]], 14)[0]);
    expect(stOpp.lastHandSummary?.demotedTeam).toBe(0);
    expect(stOpp.teamLevels[0]).toBe(7);
    expect(stOpp.aceAttempts[0]).toBe(0);
  });

  it('deterministically verifies Anti-Tribute (2 Red Jokers) for 1-2 (single loser & split losers) and 1-3/1-4 wins', () => {
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.11);
    const makeHandOver = (winType: '1-2' | '1-3' | '1-4', finishOrder: [0|1|2|3, 0|1|2|3, 0|1|2|3, 0|1|2|3]): GameState => ({
      ...base,
      declarers: 0,
      teamLevels: [6, 2],
      phase: 'HAND_OVER',
      lastHandSummary: {
        handNumber: 1,
        level: 2,
        declarersBefore: null,
        finishOrder,
        winnerTeam: 0,
        winType,
        promotion: winType === '1-2' ? 4 : winType === '1-3' ? 2 : 1,
        demotedTeam: null,
        teamLevelsAfter: [6, 2],
        matchWinner: null,
      },
    });

    // Search deterministic seeds to hit ALL 4 concrete Anti-Tribute & non-Anti-Tribute cases cleanly
    let saw12SingleLoser2RJ = false;
    let saw12SplitLosers2RJ = false;
    let saw13Fourth2RJ = false;
    let saw13Fourth1RJStillPays = false;
    let saw14PartnerTribute = false;

    const seededRng = (seed: number) => {
      let a = seed >>> 0;
      return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    };

    const ho12 = makeHandOver('1-2', [0, 2, 1, 3]);
    const ho13 = makeHandOver('1-3', [0, 1, 2, 3]);
    const ho14 = makeHandOver('1-4', [0, 1, 3, 2]); // North(2) is 4th & South(0)'s partner!

    for (let s = 1; s <= 400; s++) {
      if (!saw12SingleLoser2RJ || !saw12SplitLosers2RJ) {
        const next12 = dealNextHand(ho12, seededRng(s));
        const rjE = next12.hands[1].filter((c) => c.rank === 16).length;
        const rjW = next12.hands[3].filter((c) => c.rank === 16).length;
        if (rjE === 2 || rjW === 2) {
          expect(next12.tribute?.antiTribute).toBe(true);
          expect(next12.phase).toBe('PLAYING');
          expect(next12.currentTurn).toBe(0); // 1st place leads on anti-tribute!
          saw12SingleLoser2RJ = true;
        } else if (rjE === 1 && rjW === 1) {
          expect(next12.tribute?.antiTribute).toBe(true);
          expect(next12.phase).toBe('PLAYING');
          expect(next12.currentTurn).toBe(0);
          saw12SplitLosers2RJ = true;
        }
      }
      if (!saw13Fourth2RJ || !saw13Fourth1RJStillPays) {
        const next13 = dealNextHand(ho13, seededRng(s + 1000));
        const rj4 = next13.hands[3].filter((c) => c.rank === 16).length;
        if (rj4 === 2) {
          expect(next13.tribute?.antiTribute).toBe(true);
          expect(next13.phase).toBe('PLAYING');
          expect(next13.currentTurn).toBe(0);
          saw13Fourth2RJ = true;
        } else if (rj4 === 1) {
          expect(next13.tribute?.antiTribute).toBe(false);
          expect(next13.phase).toBe('TRIBUTE_PAY');
          expect(next13.tribute?.liableSeats).toEqual([3]);
          const legal = getLegalTributeCards(next13.hands[3], next13.currentLevel);
          expect(legal.every((c) => c.rank === 16)).toBe(true); // Must pay the single RJ!
          saw13Fourth1RJStillPays = true;
        }
      }
      if (!saw14PartnerTribute) {
        const next14 = dealNextHand(ho14, seededRng(s + 2000));
        if (!next14.tribute?.antiTribute) {
          expect(next14.phase).toBe('TRIBUTE_PAY');
          expect(next14.tribute?.liableSeats).toEqual([2]); // Partner in 4th pays 1st!
          expect(next14.tribute?.receivers).toEqual([0]);
          const legal = getLegalTributeCards(next14.hands[2], next14.currentLevel);
          let st = submitTributePay(next14, 2, legal[0].id);
          expect(st.phase).toBe('TRIBUTE_RETURN');
          const rec = st.tribute!.paid[0];
          const ret = st.hands[0].find((c) => c.id !== rec.card.id)!;
          st = submitTributeReturn(st, 0, ret.id);
          expect(st.phase).toBe('PLAYING');
          expect(st.currentTurn).toBe(2); // 4th-place tribute payer leads!
          saw14PartnerTribute = true;
        }
      }
      if (
        saw12SingleLoser2RJ &&
        saw12SplitLosers2RJ &&
        saw13Fourth2RJ &&
        saw13Fourth1RJStillPays &&
        saw14PartnerTribute
      ) {
        break;
      }
    }

    expect(saw12SingleLoser2RJ).toBe(true);
    expect(saw12SplitLosers2RJ).toBe(true);
    expect(saw13Fourth2RJ).toBe(true);
    expect(saw13Fourth1RJStillPays).toBe(true);
    expect(saw14PartnerTribute).toBe(true);
  });

  it('deterministically exercises Tied 1-2 Tribute Choice (TRIBUTE_PICK) and Tied Lead Choice (TRIBUTE_LEAD_CHOICE)', () => {
    const base = createMatch(PAGAT_MAIN_RULES, () => 0.31);
    const ho12: GameState = {
      ...base,
      declarers: 0,
      teamLevels: [8, 2],
      phase: 'HAND_OVER',
      lastHandSummary: {
        handNumber: 1,
        level: 2,
        declarersBefore: null,
        finishOrder: [0, 2, 1, 3], // South 1st, North 2nd; East(1) & West(3) pay tribute!
        winnerTeam: 0,
        winType: '1-2',
        promotion: 4,
        demotedTeam: null,
        teamLevelsAfter: [8, 2],
        matchWinner: null,
      },
    };

    const seededRng = (seed: number) => {
      let a = seed >>> 0;
      return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    };

    let exercisedTiedFlow = false;
    for (let s = 1; s <= 400; s++) {
      let st = dealNextHand(ho12, seededRng(s));
      if (st.phase !== 'TRIBUTE_PAY') continue;

      const leg1 = getLegalTributeCards(st.hands[1], st.currentLevel);
      const leg3 = getLegalTributeCards(st.hands[3], st.currentLevel);
      const v1 = levelOrderValue(leg1[0].rank, st.currentLevel);
      const v3 = levelOrderValue(leg3[0].rank, st.currentLevel);
      if (v1 !== v3) continue; // Wait for an exact equal-rank tribute deal!

      // Pay both equal-rank tributes -> MUST enter TRIBUTE_PICK!
      st = submitTributePay(st, 1, leg1[0].id);
      expect(st.phase).toBe('TRIBUTE_PAY');
      st = submitTributePay(st, 3, leg3[0].id);
      expect(st.phase).toBe('TRIBUTE_PICK');
      expect(st.tribute?.tiedRankChoiceSeat).toBe(0); // 1st place (South) picks!
      expect(st.currentTurn).toBe(0);

      // South picks the second paid card (from West, seat 3); North receives East's card
      const pickedCard = st.tribute!.paid[1].card;
      st = submitTributePick(st, 0, pickedCard.id);
      expect(st.phase).toBe('TRIBUTE_RETURN');
      expect(st.tribute?.paid.find((p) => p.toSeat === 0)?.card.id).toBe(pickedCard.id);
      expect(st.hands[0].length).toBe(28);
      expect(st.hands[2].length).toBe(28);

      // Both winners return an unwanted card -> MUST enter TRIBUTE_LEAD_CHOICE!
      const ret0 = st.hands[0].find((c) => c.id !== pickedCard.id)!;
      st = submitTributeReturn(st, 0, ret0.id);
      expect(st.phase).toBe('TRIBUTE_RETURN');
      const northRec = st.tribute!.paid.find((p) => p.toSeat === 2)!.card;
      const ret2 = st.hands[2].find((c) => c.id !== northRec.id)!;
      st = submitTributeReturn(st, 2, ret2.id);

      expect(st.phase).toBe('TRIBUTE_LEAD_CHOICE');
      expect(st.tribute?.tiedLeadChoiceSeat).toBe(1);
      expect(st.currentTurn).toBe(1);

      // Losers choose West (seat 3) to lead -> enters PLAYING with seat 3 leading and all 27 cards!
      st = submitTributeLeadChoice(st, 1, 3);
      expect(st.phase).toBe('PLAYING');
      expect(st.currentTurn).toBe(3);
      expect(st.tribute?.openingLeader).toBe(3);
      expect(st.hands.every((h) => h.length === 27)).toBe(true);

      exercisedTiedFlow = true;
      break;
    }

    expect(exercisedTiedFlow).toBe(true);
  });

  it('excludes Heart wild cards from legal tributes and enforces returnTributeMaxTen variant', () => {
    // At Lv 8, hand holds two 8H wilds, one 8S level card, and low cards -> MUST pay 8S, never 8H!
    const handLv8 = [mk(8, 'H', 0), mk(8, 'H', 1), mk(8, 'S', 0), mk(14, 'S', 0), mk(3, 'C', 0)];
    const legalTrib = getLegalTributeCards(handLv8, 8);
    expect(legalTrib).toHaveLength(1);
    expect(legalTrib[0].rank).toBe(8);
    expect(legalTrib[0].suit).toBe('S');
    expect(isWildCard(legalTrib[0], 8)).toBe(false);

    // At Lv A (14), hand holds AH wild + KS + 10D -> MUST pay KS (not AH wild!)
    const handLvA = [mk(14, 'H', 0), mk(13, 'S', 0), mk(10, 'D', 0)];
    const legalTribA = getLegalTributeCards(handLvA, 14);
    expect(legalTribA).toHaveLength(1);
    expect(legalTribA[0].rank).toBe(13);

    // Return tribute with returnTributeMaxTen: true excludes received card, wilds, jokers, and >10
    const received = mk(16, 'J', 0);
    const winnerHand = [received, mk(15, 'J', 0), mk(8, 'H', 0), mk(14, 'S', 0), mk(11, 'D', 0), mk(10, 'C', 0), mk(4, 'S', 0)];
    const legalRet = getLegalReturnTributeCards(winnerHand, received.id, 8, {
      ...PAGAT_MAIN_RULES,
      returnTributeMaxTen: true,
    });
    expect(legalRet.map((c) => c.rank).sort((a, b) => a - b)).toEqual([4, 10]);
  });

  it('maintains exact levelOrderValue/rankFromLevelOrder bijection across Lv 2, Lv 5, Lv 8, Lv J, Lv A', () => {
    const levels: LevelRank[] = [2, 5, 8, 11, 14];
    for (const lv of levels) {
      const seen = new Set<number>();
      for (let r = 2; r <= 16; r++) {
        const order = levelOrderValue(r as CardRank, lv);
        expect(order).toBeGreaterThanOrEqual(2);
        expect(order).toBeLessThanOrEqual(16);
        seen.add(order);
        expect(rankFromLevelOrder(order, lv)).toBe(r);
      }
      expect(seen.size).toBe(15);
      expect(levelOrderValue(lv, lv)).toBe(14);
      expect(levelOrderValue(15, lv)).toBe(15);
      expect(levelOrderValue(16, lv)).toBe(16);
    }
  });
});
