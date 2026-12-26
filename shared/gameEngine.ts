import {
  Card,
  Combo,
  GameState,
  HandSummary,
  LevelRank,
  PAGAT_MAIN_RULES,
  RulesConfig,
  Seat,
  Team,
  TributeState,
  WinType,
} from './types.js';
import {
  advanceLevel,
  countRedJokers,
  createDeck,
  getLegalReturnTributeCards,
  getLegalTributeCards,
  getPromotionAmount,
  levelOrderValue,
  nextSeatCCW,
  partnerSeat,
  seatTeam,
  shuffleCards,
  sortHand,
} from './rules.js';
import { canBeat, classifyCards, isAllAcesCombo } from './combinations.js';

export function createMatch(
  rules: RulesConfig = PAGAT_MAIN_RULES,
  rng: () => number = Math.random,
  matchId: string = `match_${Date.now()}`
): GameState {
  const state: GameState = {
    matchId,
    handNumber: 0,
    rules: { ...rules },
    teamLevels: [2, 2],
    aceAttempts: [0, 0],
    declarers: null,
    currentLevel: 2,
    phase: 'PLAYING',
    hands: [[], [], [], []],
    faceUpCard: null,
    faceUpHolder: null,
    currentTurn: 0,
    trickNumber: 1,
    lastCombo: null,
    lastComboSeat: null,
    consecutivePasses: 0,
    finishOrder: [],
    firstFinisherLastCombo: null,
    playedCards: [],
    playedBySeat: [[], [], [], []],
    history: [],
    tribute: null,
    lastHandSummary: null,
    matchHistory: [],
    matchWinner: null,
  };
  return dealNextHand(state, rng);
}

/** Deal a fresh 108-card hand (27 cards per player counterclockwise) and set up tribute if hand >= 2 */
export function dealNextHand(
  prevState: GameState,
  rng: () => number = Math.random
): GameState {
  if (prevState.matchWinner !== null) return prevState;

  const handNumber = prevState.handNumber + 1;
  const currentLevel: LevelRank =
    prevState.declarers === null ? 2 : prevState.teamLevels[prevState.declarers];

  const deck = shuffleCards(createDeck(), rng);
  const hands: [Card[], Card[], Card[], Card[]] = [[], [], [], []];

  // Determine first drawer (Pagat: hand 1 random shuffler; hand 2+ last finisher draws first)
  let firstDrawer: Seat = Math.floor(rng() * 4) as Seat;
  if (handNumber > 1 && prevState.lastHandSummary) {
    const fo = prevState.lastHandSummary.finishOrder;
    if (fo.length >= 4) {
      firstDrawer = fo[3];
    }
  }

  let seat = firstDrawer;
  for (let i = 0; i < deck.length; i++) {
    hands[seat].push(deck[i]);
    seat = nextSeatCCW(seat);
  }
  for (let s = 0; s < 4; s++) {
    hands[s] = sortHand(hands[s], currentLevel);
  }

  // Hand 1: one random card in the interior is turned face up -> holder leads first trick
  if (handNumber === 1 || !prevState.lastHandSummary) {
    const faceUpIdx = 1 + Math.floor(rng() * (deck.length - 2));
    const faceUpCard = deck[faceUpIdx];
    const holder = hands.findIndex((h) => h.some((c) => c.id === faceUpCard.id)) as Seat;
    return {
      ...prevState,
      handNumber,
      currentLevel,
      phase: 'PLAYING',
      hands,
      faceUpCard,
      faceUpHolder: holder,
      currentTurn: holder,
      trickNumber: 1,
      lastCombo: null,
      lastComboSeat: null,
      consecutivePasses: 0,
      finishOrder: [],
      firstFinisherLastCombo: null,
      playedCards: [],
      playedBySeat: [[], [], [], []],
      history: [],
      tribute: null,
      lastHandSummary: null,
    };
  }

  // Hand 2+: Pagat Tribute & Anti-Tribute phase
  const prevSummary = prevState.lastHandSummary;
  const firstSeat = prevSummary.finishOrder[0];
  const secondSeat = prevSummary.finishOrder[1];
  const fourthSeat = prevSummary.finishOrder[3];
  const winType = prevSummary.winType;

  let tribute: TributeState;

  if (winType === '1-2') {
    const loserTeam = (1 - prevSummary.winnerTeam) as Team;
    const loserSeats: Seat[] = loserTeam === 0 ? [0, 2] : [1, 3];
    const totalRJs =
      countRedJokers(hands[loserSeats[0]]) + countRedJokers(hands[loserSeats[1]]);

    if (totalRJs >= 2) {
      // Pagat anti-tribute: if losers collectively hold both Red Jokers, tributes cancelled; 1st leads
      tribute = {
        winType,
        liableSeats: loserSeats,
        receivers: [firstSeat, secondSeat],
        antiTribute: true,
        antiTributeReason:
          countRedJokers(hands[loserSeats[0]]) === 2 || countRedJokers(hands[loserSeats[1]]) === 2
            ? 'One opponent holds both Red Jokers — Tribute cancelled!'
            : 'Opponents each hold a Red Joker — Tribute cancelled!',
        paid: [],
        returned: [],
        pendingPaySeats: [],
        pendingReturnSeats: [],
        tiedRankChoiceSeat: null,
        tiedLeadChoiceSeat: null,
        openingLeader: firstSeat,
      };
      return {
        ...prevState,
        handNumber,
        currentLevel,
        phase: 'PLAYING',
        hands,
        faceUpCard: null,
        faceUpHolder: null,
        currentTurn: firstSeat,
        trickNumber: 1,
        lastCombo: null,
        lastComboSeat: null,
        consecutivePasses: 0,
        finishOrder: [],
        firstFinisherLastCombo: null,
        playedCards: [],
        playedBySeat: [[], [], [], []],
        history: [],
        tribute,
        lastHandSummary: null,
      };
    }

    tribute = {
      winType,
      liableSeats: loserSeats,
      receivers: [firstSeat, secondSeat],
      antiTribute: false,
      paid: [],
      returned: [],
      pendingPaySeats: [...loserSeats],
      pendingReturnSeats: [],
      tiedRankChoiceSeat: null,
      tiedLeadChoiceSeat: null,
      openingLeader: null,
    };
  } else {
    // 1-3 or 1-4 win: 4th place pays tribute to 1st place (even in 1-4 when 4th is partner!)
    const rjCount = countRedJokers(hands[fourthSeat]);
    if (rjCount >= 2) {
      tribute = {
        winType,
        liableSeats: [fourthSeat],
        receivers: [firstSeat],
        antiTribute: true,
        antiTributeReason: 'Last-place player holds both Red Jokers — Tribute cancelled!',
        paid: [],
        returned: [],
        pendingPaySeats: [],
        pendingReturnSeats: [],
        tiedRankChoiceSeat: null,
        tiedLeadChoiceSeat: null,
        openingLeader: firstSeat,
      };
      return {
        ...prevState,
        handNumber,
        currentLevel,
        phase: 'PLAYING',
        hands,
        faceUpCard: null,
        faceUpHolder: null,
        currentTurn: firstSeat,
        trickNumber: 1,
        lastCombo: null,
        lastComboSeat: null,
        consecutivePasses: 0,
        finishOrder: [],
        firstFinisherLastCombo: null,
        playedCards: [],
        playedBySeat: [[], [], [], []],
        history: [],
        tribute,
        lastHandSummary: null,
      };
    }

    tribute = {
      winType,
      liableSeats: [fourthSeat],
      receivers: [firstSeat],
      antiTribute: false,
      paid: [],
      returned: [],
      pendingPaySeats: [fourthSeat],
      pendingReturnSeats: [],
      tiedRankChoiceSeat: null,
      tiedLeadChoiceSeat: null,
      openingLeader: fourthSeat,
    };
  }

  return {
    ...prevState,
    handNumber,
    currentLevel,
    phase: 'TRIBUTE_PAY',
    hands,
    faceUpCard: null,
    faceUpHolder: null,
    currentTurn: tribute.pendingPaySeats[0],
    trickNumber: 1,
    lastCombo: null,
    lastComboSeat: null,
    consecutivePasses: 0,
    finishOrder: [],
    firstFinisherLastCombo: null,
    playedCards: [],
    playedBySeat: [[], [], [], []],
    history: [],
    tribute,
    lastHandSummary: null,
  };
}

/** Submit a tribute card during TRIBUTE_PAY */
export function submitTributePay(
  state: GameState,
  seat: Seat,
  cardId: number
): GameState {
  if (state.phase !== 'TRIBUTE_PAY' || !state.tribute) {
    throw new Error('Not in TRIBUTE_PAY phase');
  }
  const trib = state.tribute;
  if (!trib.pendingPaySeats.includes(seat)) {
    throw new Error(`Seat ${seat} is not pending tribute payment`);
  }

  const legal = getLegalTributeCards(state.hands[seat], state.currentLevel);
  const chosen = legal.find((c) => c.id === cardId);
  if (!chosen) {
    throw new Error('Must pay your highest-ranked non-wild card as tribute');
  }

  const hands: [Card[], Card[], Card[], Card[]] = [
    state.hands[0].slice(),
    state.hands[1].slice(),
    state.hands[2].slice(),
    state.hands[3].slice(),
  ];
  hands[seat] = hands[seat].filter((c) => c.id !== chosen.id);

  const paid = [...trib.paid, { fromSeat: seat, toSeat: null as Seat | null, card: chosen }];
  const pendingPaySeats = trib.pendingPaySeats.filter((s) => s !== seat);

  if (pendingPaySeats.length > 0) {
    return {
      ...state,
      hands,
      currentTurn: pendingPaySeats[0],
      tribute: { ...trib, paid, pendingPaySeats },
    };
  }

  // All liable players have paid tribute!
  if (trib.winType === '1-2') {
    const [p0, p1] = paid;
    const v0 = levelOrderValue(p0.card.rank, state.currentLevel);
    const v1 = levelOrderValue(p1.card.rank, state.currentLevel);
    const [firstSeat, secondSeat] = trib.receivers;

    if (v0 === v1) {
      // Equal rank tributes: winners decide which card 1st place takes (Pagat main rule)
      return {
        ...state,
        phase: 'TRIBUTE_PICK',
        hands,
        currentTurn: firstSeat,
        tribute: {
          ...trib,
          paid,
          pendingPaySeats: [],
          tiedRankChoiceSeat: firstSeat,
        },
      };
    }

    // Higher tribute goes to 1st place and that payer leads trick 1
    const high = v0 > v1 ? p0 : p1;
    const low = v0 > v1 ? p1 : p0;
    const assigned = [
      { ...high, toSeat: firstSeat },
      { ...low, toSeat: secondSeat },
    ];
    hands[firstSeat] = sortHand([...hands[firstSeat], high.card], state.currentLevel);
    hands[secondSeat] = sortHand([...hands[secondSeat], low.card], state.currentLevel);

    return {
      ...state,
      phase: 'TRIBUTE_RETURN',
      hands,
      currentTurn: firstSeat,
      tribute: {
        ...trib,
        paid: assigned,
        pendingPaySeats: [],
        pendingReturnSeats: [firstSeat, secondSeat],
        openingLeader: high.fromSeat,
      },
    };
  }

  // 1-3 or 1-4 win: single tribute goes to 1st place, 4th place leads
  const firstSeat = trib.receivers[0];
  const assigned = [{ ...paid[0], toSeat: firstSeat }];
  hands[firstSeat] = sortHand([...hands[firstSeat], paid[0].card], state.currentLevel);

  return {
    ...state,
    phase: 'TRIBUTE_RETURN',
    hands,
    currentTurn: firstSeat,
    tribute: {
      ...trib,
      paid: assigned,
      pendingPaySeats: [],
      pendingReturnSeats: [firstSeat],
      openingLeader: paid[0].fromSeat,
    },
  };
}

/** In a 1-2 win with equal-ranked tributes, 1st place picks which card to take */
export function submitTributePick(
  state: GameState,
  seat: Seat,
  cardId: number
): GameState {
  if (state.phase !== 'TRIBUTE_PICK' || !state.tribute) {
    throw new Error('Not in TRIBUTE_PICK phase');
  }
  const trib = state.tribute;
  if (trib.tiedRankChoiceSeat !== seat) {
    throw new Error('Not your turn to pick tribute card');
  }
  const chosenIdx = trib.paid.findIndex((p) => p.card.id === cardId);
  if (chosenIdx === -1) throw new Error('Invalid tribute card choice');

  const otherIdx = 1 - chosenIdx;
  const [firstSeat, secondSeat] = trib.receivers;
  const assigned = [
    { ...trib.paid[chosenIdx], toSeat: firstSeat },
    { ...trib.paid[otherIdx], toSeat: secondSeat },
  ];

  const hands: [Card[], Card[], Card[], Card[]] = [
    state.hands[0].slice(),
    state.hands[1].slice(),
    state.hands[2].slice(),
    state.hands[3].slice(),
  ];
  hands[firstSeat] = sortHand([...hands[firstSeat], assigned[0].card], state.currentLevel);
  hands[secondSeat] = sortHand([...hands[secondSeat], assigned[1].card], state.currentLevel);

  return {
    ...state,
    phase: 'TRIBUTE_RETURN',
    hands,
    currentTurn: firstSeat,
    tribute: {
      ...trib,
      paid: assigned,
      tiedRankChoiceSeat: null,
      pendingReturnSeats: [firstSeat, secondSeat],
      // Opening leader still null -> losers decide after return (or first loser picks)
      openingLeader: null,
    },
  };
}

/** Winner returns an unwanted card face up to the player from whom they received tribute */
export function submitTributeReturn(
  state: GameState,
  seat: Seat,
  cardId: number
): GameState {
  if (state.phase !== 'TRIBUTE_RETURN' || !state.tribute) {
    throw new Error('Not in TRIBUTE_RETURN phase');
  }
  const trib = state.tribute;
  if (!trib.pendingReturnSeats.includes(seat)) {
    throw new Error(`Seat ${seat} is not pending tribute return`);
  }

  const received = trib.paid.find((p) => p.toSeat === seat);
  if (!received) throw new Error('No tribute received by this seat');

  const legal = getLegalReturnTributeCards(
    state.hands[seat],
    received.card.id,
    state.currentLevel,
    state.rules
  );
  const chosen = legal.find((c) => c.id === cardId);
  if (!chosen) {
    throw new Error('Invalid return tribute card (must differ from tribute card)');
  }

  const hands: [Card[], Card[], Card[], Card[]] = [
    state.hands[0].slice(),
    state.hands[1].slice(),
    state.hands[2].slice(),
    state.hands[3].slice(),
  ];
  hands[seat] = hands[seat].filter((c) => c.id !== chosen.id);
  hands[received.fromSeat] = sortHand(
    [...hands[received.fromSeat], chosen],
    state.currentLevel
  );

  const returned = [
    ...trib.returned,
    { fromSeat: seat, toSeat: received.fromSeat, card: chosen },
  ];
  const pendingReturnSeats = trib.pendingReturnSeats.filter((s) => s !== seat);

  if (pendingReturnSeats.length > 0) {
    return {
      ...state,
      hands,
      currentTurn: pendingReturnSeats[0],
      tribute: { ...trib, returned, pendingReturnSeats },
    };
  }

  // All returns complete! Check if opening leader needs to be chosen (tied 1-2 tributes)
  if (trib.openingLeader === null) {
    const chooser = trib.liableSeats[0];
    return {
      ...state,
      phase: 'TRIBUTE_LEAD_CHOICE',
      hands,
      currentTurn: chooser,
      tribute: {
        ...trib,
        returned,
        pendingReturnSeats: [],
        tiedLeadChoiceSeat: chooser,
      },
    };
  }

  return {
    ...state,
    phase: 'PLAYING',
    hands,
    currentTurn: trib.openingLeader,
    tribute: { ...trib, returned, pendingReturnSeats: [] },
  };
}

/** Losers choose opening leader when two 1-2 tributes had equal rank */
export function submitTributeLeadChoice(
  state: GameState,
  seat: Seat,
  leaderSeat: Seat
): GameState {
  if (state.phase !== 'TRIBUTE_LEAD_CHOICE' || !state.tribute) {
    throw new Error('Not in TRIBUTE_LEAD_CHOICE phase');
  }
  const trib = state.tribute;
  if (trib.tiedLeadChoiceSeat !== seat) {
    throw new Error('Not your turn to choose opening leader');
  }
  if (!trib.liableSeats.includes(leaderSeat)) {
    throw new Error('Opening leader must be one of the tribute-paying losers');
  }
  return {
    ...state,
    phase: 'PLAYING',
    currentTurn: leaderSeat,
    tribute: {
      ...trib,
      tiedLeadChoiceSeat: null,
      openingLeader: leaderSeat,
    },
  };
}

/**
 * Play a combo (or pass if `combo === null`) on behalf of `seat`.
 * Enforces every Pagat.com rule including counterclockwise turn advancement,
 * empty-hand auto-pass, partner lead inheritance ("jie feng"), hand termination
 * once both partners of a team are out, Level A rules, and match win.
 */
export function applyPlay(
  state: GameState,
  seat: Seat,
  combo: Combo | null
): GameState {
  if (state.phase !== 'PLAYING') {
    throw new Error(`Cannot play in phase ${state.phase}`);
  }
  if (state.currentTurn !== seat) {
    throw new Error(`It is seat ${state.currentTurn}'s turn, not ${seat}`);
  }
  if (state.hands[seat].length === 0) {
    throw new Error(`Seat ${seat} already has no cards`);
  }

  // PASS
  if (combo === null) {
    if (state.lastCombo === null) {
      throw new Error('Leader cannot pass on a fresh trick');
    }
    const nextHistory = [
      ...state.history,
      {
        seat,
        combo: null,
        trickNumber: state.trickNumber,
        remainingAfter: state.hands[seat].length,
        timestamp: Date.now(),
      },
    ];
    return advanceTurnAfterAction(
      {
        ...state,
        consecutivePasses: state.consecutivePasses + 1,
        history: nextHistory,
      },
      seat
    );
  }

  // Verify cards are actually in seat's hand
  const handIds = new Set(state.hands[seat].map((c) => c.id));
  const usedIds = new Set<number>();
  for (const c of combo.cards) {
    if (!handIds.has(c.id) || usedIds.has(c.id)) {
      throw new Error('Selected cards are not in your hand');
    }
    usedIds.add(c.id);
  }

  // Verify combo classification is legal under Pagat rules
  const validInterps = classifyCards(combo.cards, state.currentLevel, state.rules);
  const matched = validInterps.find(
    (v) =>
      v.type === combo.type &&
      v.primaryRank === combo.primaryRank &&
      v.secondaryRank === combo.secondaryRank &&
      v.flushSuit === combo.flushSuit
  );
  if (!matched) {
    throw new Error(`Illegal combination declaration: ${combo.label}`);
  }
  if (!canBeat(matched, state.lastCombo)) {
    throw new Error(`Combination ${matched.label} does not beat ${state.lastCombo?.label}`);
  }

  const hands: [Card[], Card[], Card[], Card[]] = [
    state.hands[0].slice(),
    state.hands[1].slice(),
    state.hands[2].slice(),
    state.hands[3].slice(),
  ];
  hands[seat] = hands[seat].filter((c) => !usedIds.has(c.id));

  const playedBySeat: [Card[], Card[], Card[], Card[]] = [
    state.playedBySeat[0].slice(),
    state.playedBySeat[1].slice(),
    state.playedBySeat[2].slice(),
    state.playedBySeat[3].slice(),
  ];
  playedBySeat[seat].push(...matched.cards);

  const finishOrder = state.finishOrder.slice();
  let firstFinisherLastCombo = state.firstFinisherLastCombo;

  if (hands[seat].length === 0 && !finishOrder.includes(seat)) {
    finishOrder.push(seat);
    if (finishOrder.length === 1) {
      firstFinisherLastCombo = matched;
    }
  }

  const nextState: GameState = {
    ...state,
    hands,
    lastCombo: matched,
    lastComboSeat: seat,
    consecutivePasses: 0,
    finishOrder,
    firstFinisherLastCombo,
    playedCards: [...state.playedCards, ...matched.cards],
    playedBySeat,
    history: [
      ...state.history,
      {
        seat,
        combo: matched,
        trickNumber: state.trickNumber,
        remainingAfter: hands[seat].length,
        timestamp: Date.now(),
      },
    ],
  };

  // Check if BOTH players of either partnership have now emptied their hands!
  const team0Out = hands[0].length === 0 && hands[2].length === 0;
  const team1Out = hands[1].length === 0 && hands[3].length === 0;
  if (team0Out || team1Out) {
    return finishHand(nextState);
  }

  return advanceTurnAfterAction(nextState, seat);
}

/**
 * Advance counterclockwise, automatically counting empty-handed players as passes.
 * When 3 consecutive passes occur, trick ends and lastComboSeat leads (or their partner if they have 0 cards).
 */
function advanceTurnAfterAction(state: GameState, actingSeat: Seat): GameState {
  let passes = state.consecutivePasses;
  let candidate = nextSeatCCW(actingSeat);

  for (let step = 0; step < 4; step++) {
    if (passes >= 3) {
      // Trick over! Last player to play leads next trick (or partner if out of cards)
      const winner = state.lastComboSeat!;
      const leader =
        state.hands[winner].length > 0 ? winner : partnerSeat(winner);
      return {
        ...state,
        currentTurn: leader,
        trickNumber: state.trickNumber + 1,
        lastCombo: null,
        lastComboSeat: null,
        consecutivePasses: 0,
      };
    }

    if (state.hands[candidate].length > 0) {
      // If we looped all the way back to lastComboSeat (everyone else is out/passed)
      if (candidate === state.lastComboSeat) {
        return {
          ...state,
          currentTurn: candidate,
          trickNumber: state.trickNumber + 1,
          lastCombo: null,
          lastComboSeat: null,
          consecutivePasses: 0,
        };
      }
      return {
        ...state,
        currentTurn: candidate,
        consecutivePasses: passes,
      };
    }

    // Empty-handed player automatically passes
    passes++;
    candidate = nextSeatCCW(candidate);
  }

  // Fallback: trick cleared, give lead to lastComboSeat or partner
  const winner = state.lastComboSeat!;
  const leader = state.hands[winner].length > 0 ? winner : partnerSeat(winner);
  return {
    ...state,
    currentTurn: leader,
    trickNumber: state.trickNumber + 1,
    lastCombo: null,
    lastComboSeat: null,
    consecutivePasses: 0,
  };
}

/** Score the completed hand strictly following Pagat.com Scoring & Level A rules */
function finishHand(state: GameState): GameState {
  const finishOrder = state.finishOrder.slice();
  // Append remaining seat(s) with cards left (ordered by fewest remaining cards, then seat order)
  const remaining: Seat[] = ([0, 1, 2, 3] as Seat[]).filter(
    (s) => !finishOrder.includes(s)
  );
  remaining.sort((a, b) => state.hands[a].length - state.hands[b].length || a - b);
  finishOrder.push(...remaining);

  const firstSeat = finishOrder[0];
  const winnerTeam = seatTeam(firstSeat);
  const partnerOfFirst = partnerSeat(firstSeat);
  const partnerPos = finishOrder.indexOf(partnerOfFirst); // 1 -> 1-2, 2 -> 1-3, 3 -> 1-4

  const winType: WinType =
    partnerPos === 1 ? '1-2' : partnerPos === 2 ? '1-3' : '1-4';

  const prevDeclarers = state.declarers;
  const teamLevels: [LevelRank, LevelRank] = [state.teamLevels[0], state.teamLevels[1]];
  const aceAttempts: [number, number] = [state.aceAttempts[0], state.aceAttempts[1]];

  let matchWinner: Team | null = null;
  let demotedTeam: Team | null = null;
  let demotionReason: string | undefined;
  let promotion = 0;

  // Check if declarers on Level A win the match
  const declarersOnA = prevDeclarers !== null && teamLevels[prevDeclarers] === 14;
  if (declarersOnA && prevDeclarers === winnerTeam) {
    const canWinOnA =
      winType === '1-2' || (winType === '1-3' && !state.rules.only12WinsLevelA);
    if (canWinOnA) {
      matchWinner = winnerTeam;
    }
  }

  if (matchWinner === null) {
    // Track Level A failures & demotions for prevDeclarers
    if (declarersOnA && prevDeclarers !== null) {
      const oppTeam = (1 - prevDeclarers) as Team;
      const oppLevelBefore = teamLevels[oppTeam];

      // 1. Pagat Aces-only finishing play demotion rule
      if (
        state.rules.aceFinishDemotes &&
        winnerTeam !== prevDeclarers &&
        state.firstFinisherLastCombo &&
        isAllAcesCombo(state.firstFinisherLastCombo)
      ) {
        teamLevels[prevDeclarers] = 2;
        aceAttempts[prevDeclarers] = 0;
        demotedTeam = prevDeclarers;
        demotionReason = 'Lost on Level A to an all-Aces finishing play — demoted to Level 2!';
      } else {
        // 2. Pagat 3 unsuccessful attempts as declarers on Level A
        aceAttempts[prevDeclarers] += 1;
        if (aceAttempts[prevDeclarers] >= 3) {
          if (state.rules.threeFailedADemotion === '2') {
            teamLevels[prevDeclarers] = 2;
            demotionReason = '3 unsuccessful attempts as declarers on Level A — demoted to Level 2!';
          } else if (state.rules.threeFailedADemotion === 'K') {
            teamLevels[prevDeclarers] = 13;
            demotionReason = '3 unsuccessful attempts on Level A — demoted to Level K!';
          } else {
            teamLevels[prevDeclarers] = oppLevelBefore;
            demotionReason = `3 unsuccessful attempts on Level A — demoted to opponents' level!`;
          }
          aceAttempts[prevDeclarers] = 0;
          demotedTeam = prevDeclarers;
        }
      }
    }

    // Promote winnerTeam (unless they were already on A — or if they just got demoted on a 1-4 failure!)
    if (demotedTeam === winnerTeam) {
      // Declarers won 1-4 on their 3rd Level A attempt: demoted, remain declarers at new level (2)
      promotion = 0;
    } else if (teamLevels[winnerTeam] === 14) {
      // Already on Level A (either declarers winning 1-4, or opponents winning on A to become declarers)
      promotion = 0;
    } else {
      const rawPromo = getPromotionAmount(winType, state.rules);
      const nextLv = advanceLevel(teamLevels[winnerTeam], rawPromo);
      promotion = nextLv - teamLevels[winnerTeam];
      teamLevels[winnerTeam] = nextLv;
    }
  }

  const summary: HandSummary = {
    handNumber: state.handNumber,
    level: state.currentLevel,
    declarersBefore: prevDeclarers,
    finishOrder,
    winnerTeam,
    winType,
    promotion,
    demotedTeam,
    demotionReason,
    teamLevelsAfter: [teamLevels[0], teamLevels[1]],
    matchWinner,
  };

  return {
    ...state,
    teamLevels,
    aceAttempts,
    declarers: winnerTeam,
    finishOrder,
    phase: matchWinner !== null ? 'MATCH_OVER' : 'HAND_OVER',
    lastHandSummary: summary,
    matchHistory: [...state.matchHistory, summary],
    matchWinner,
  };
}
