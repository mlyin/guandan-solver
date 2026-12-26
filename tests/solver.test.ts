import fs from 'fs';
import path from 'path';
import { describe, expect, it } from 'vitest';
import { createMatch } from '../shared/gameEngine.js';
import { PAGAT_MAIN_RULES } from '../shared/types.js';
import { parseCardTokens } from '../shared/rules.js';
import { canBeat, classifyCards } from '../shared/combinations.js';
import { ModelWeightsFile } from '../shared/ml/neuralNet.js';
import {
  chooseBotMove,
  computeUnseenSummary,
  estimateLiveWinProbNS,
  recommendTributeReturn,
  setNeuralNetWeights,
  solvePosition,
} from '../shared/ml/solver.js';

const weightsPath = path.resolve(process.cwd(), 'shared/ml/weights.json');

describe('PyTorch DanZero-v2 ML Solver, Card Counter & Move Grader', () => {
  it('loads trained 112D PyTorch weights, evaluates moves, and grades user candidate plays', () => {
    expect(fs.existsSync(weightsPath)).toBe(true);
    const weights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as ModelWeightsFile;
    expect(weights.inputDim).toBe(112);
    expect(weights.trainedEpisodes).toBeGreaterThan(900);
    expect(weights.benchmark.winRateVsGreedy).toBeGreaterThan(0.85);

    setNeuralNetWeights(weights);

    const state = createMatch(PAGAT_MAIN_RULES, () => 0.37);
    const seat = state.currentTurn;

    // First solve without candidate to grab a legal play
    const baseSolved = solvePosition({
      seat,
      hand: state.hands[seat],
      level: state.currentLevel,
      handCounts: [27, 27, 27, 27],
      lastCombo: null,
      lastComboSeat: null,
      playedCards: [],
      finishOrder: [],
      rollouts: 6,
    });

    expect(baseSolved.recommended.combo).not.toBeNull();
    expect(baseSolved.topMoves.length).toBeGreaterThan(1);
    expect(baseSolved.totalLegalMoves).toBeGreaterThanOrEqual(baseSolved.topMoves.length);
    expect(baseSolved.unseenSummary.length).toBe(15);
    expect(baseSolved.recommended.rolloutWinProb).toBeGreaterThan(0);
    expect(baseSolved.recommended.rolloutWinProb).toBeLessThan(1);
    expect(baseSolved.handPartition.turns).toBeGreaterThan(0);

    // Grade the #1 recommended move -> should return Optimal!
    const graded = solvePosition({
      seat,
      hand: state.hands[seat],
      level: state.currentLevel,
      handCounts: [27, 27, 27, 27],
      lastCombo: null,
      lastComboSeat: null,
      playedCards: [],
      finishOrder: [],
      rollouts: 6,
      userCandidate: baseSolved.recommended.combo,
    });
    expect(graded.userComparison).not.toBeNull();
    expect(graded.userComparison?.rank).toBe(1);
    expect(graded.userComparison?.verdict).toBe('Optimal');

    // Recommended lead move must be strictly valid under Pagat rules
    const rec = baseSolved.recommended.combo!;
    const check = classifyCards(rec.cards, state.currentLevel);
    expect(check.some((c) => c.type === rec.type && c.primaryRank === rec.primaryRank)).toBe(true);

    // Live win probability & card counter checks
    const liveWP = estimateLiveWinProbNS(state);
    expect(liveWP).toBeGreaterThan(0);
    expect(liveWP).toBeLessThan(1);

    const unseen = computeUnseenSummary(state.hands[seat], [], state.currentLevel);
    const totalAccounted = unseen.reduce((acc, u) => acc + u.myCount + u.unseenCount, 0);
    expect(totalAccounted).toBe(108);
  });

  it('beats an active trick or passes legally, and advises tribute returns', () => {
    const weights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as ModelWeightsFile;
    setNeuralNetWeights(weights);

    const state = createMatch(PAGAT_MAIN_RULES, () => 0.71);
    const leadSeat = state.currentTurn;
    const leadMove = chooseBotMove(state, leadSeat, 'strong');
    expect(leadMove).not.toBeNull();

    const followSeat = ((leadSeat + 1) % 4) as 0 | 1 | 2 | 3;
    const followSolved = solvePosition({
      seat: followSeat,
      hand: state.hands[followSeat],
      level: state.currentLevel,
      handCounts: [27, 27, 27, 27],
      lastCombo: leadMove,
      lastComboSeat: leadSeat,
      playedCards: leadMove!.cards,
      finishOrder: [],
      rollouts: 6,
    });
    if (followSolved.recommended.combo !== null) {
      expect(canBeat(followSolved.recommended.combo, leadMove)).toBe(true);
    }

    const recs = recommendTributeReturn(
      state.hands[leadSeat],
      state.hands[leadSeat][0].id,
      state.currentLevel
    );
    expect(recs.length).toBeGreaterThan(0);
    expect(recs[0].card.id).not.toBe(state.hands[leadSeat][0].id);
  });

  it('never recommends wasting a bomb on opening Trick 1 lead or early ordinary singles', () => {
    const weights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as ModelWeightsFile;
    setNeuralNetWeights(weights);

    const hand = parseCardTokens(
      'RJ BJ 2S 2C AS AD KS KD QS QC JS JC JD JH 10S 9D 9C 8S 7D 6C 6H 5S 5D 4C 3S 3D 3H'
    );

    // 1. Opening fresh lead with a 4-Bomb of Js: must NOT lead a bomb!
    const leadRes = solvePosition({
      seat: 0,
      hand,
      level: 2,
      handCounts: [27, 27, 27, 27],
      lastCombo: null,
      lastComboSeat: null,
      playedCards: [],
      finishOrder: [],
      rollouts: 14,
    });
    expect(leadRes.recommended.combo?.bombTier ?? 0).toBe(0);

    // 2. Following opponent's Single Ace on Trick 1: must NOT burn 4-Bomb of Js!
    const oppSingleA = {
      type: 'SINGLE' as const,
      cards: [],
      primaryRank: 13,
      declaredRank: 14,
      bombTier: 0,
      wildAssignments: [],
      label: 'Single A',
    };
    const followRes = solvePosition({
      seat: 0,
      hand,
      level: 2,
      handCounts: [27, 27, 27, 26],
      lastCombo: oppSingleA,
      lastComboSeat: 3,
      playedCards: [],
      finishOrder: [],
      rollouts: 14,
    });
    expect(followRes.recommended.combo?.bombTier ?? 0).toBe(0);
  });
});
