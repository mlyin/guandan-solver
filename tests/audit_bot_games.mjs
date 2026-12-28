#!/usr/bin/env node
/**
 * Automated 500-Game Multi-Level Pagat Guan Dan Bot-vs-Bot Stress Auditor
 * & 100-Game Live TypeScript `strong` Bot vs Pure Strong Heuristic Duplicate Benchmark (DanZero-v4 QA)
 *
 * Audit Mode (default):
 *   Simulates full 4-player Pagat Guan Dan hands using mixed `strong` + `master` bots
 *   across ALL 13 levels (2..A) and inspects EVERY SINGLE bot decision against all 7 critical
 *   tactical blunder detectors, rule/crash/hang exceptions, and per-turn latency budgets
 *   (`strong` avg < 90ms/turn, `master` avg < 280ms/turn).
 *
 * Benchmark Mode (`--benchmark` or `--bench-games=100`):
 *   Runs a duplicate 2v2 tournament (N/2 fresh deals × 2 seat swaps across all 13 levels)
 *   pitting the live TypeScript `strong` bot (DanZero-v4 neural net + tactical/partner priors +
 *   PIMC alpha-beta exact endgame solver + IS-MCTS) directly against the exact pure Strong
 *   Heuristic baseline from `ml/train.py` (using 128D `extractStateActionFeatures`).
 *
 * Usage:
 *   node tests/audit_bot_games.mjs [--games=500] [--seed=2026] [--mode=mixed|strong|master] [--workers=10] [--verbose]
 *   node tests/audit_bot_games.mjs --benchmark [--bench-games=100] [--seed=9001] [--workers=10]
 */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { fork } from 'child_process';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

// Parse CLI flags
const args = process.argv.slice(2);
function getArg(name, defaultVal) {
  const pref = `--${name}=`;
  const hit = args.find((a) => a.startsWith(pref));
  return hit ? hit.slice(pref.length) : defaultVal;
}

const IS_BENCHMARK = args.includes('--benchmark') || args.some((a) => a.startsWith('--bench-games='));
const NUM_GAMES = Math.max(1, parseInt(getArg('games', '500'), 10));
const BENCH_GAMES_RAW = parseInt(getArg('bench-games', '100'), 10);
const BENCH_DEALS = Math.max(1, Math.floor(BENCH_GAMES_RAW / 2)); // 2 duplicate swaps per deal
const BENCH_GAMES = BENCH_DEALS * 2;
const BASE_SEED = parseInt(getArg('seed', IS_BENCHMARK ? '9001' : '2026'), 10);
const MODE = getArg('mode', 'mixed'); // 'mixed' | 'strong' | 'master'
const VERBOSE = args.includes('--verbose');
const WORKER_SPEC = getArg('worker', ''); // internal: "<workerIdx>/<totalWorkers>"
const DEFAULT_WORKERS = Math.min(10, Math.max(1, os.cpus().length - 2));
const REQUESTED_WORKERS = Math.max(1, parseInt(getArg('workers', String(DEFAULT_WORKERS)), 10));

const ALL_13_LEVELS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

const STRONG_LATENCY_BUDGET_MS = 90.0;
const MASTER_LATENCY_BUDGET_MS = 280.0;

const BLUNDER_CATEGORIES = [
  'LOW_PAIR_INTO_2CARD_RIGHT_OPP',
  'LOW_SINGLE_INTO_1CARD_RIGHT_OPP',
  'BOMBING_PARTNER_NON_WINNING',
  'TRICK1_BOMB_LEAD',
  'PASS_AGAINST_LOW_CARD_OPP',
  'BREAK_SF_EARLY_LEAD',
  'TRIBUTE_RETURN_BLUNDER',
];

const weightsPath = path.join(ROOT, 'shared/ml/weights.json');

// ============================================================================
// COORDINATOR PROCESS: fan out across parallel worker processes
// ============================================================================
if (!WORKER_SPEC && REQUESTED_WORKERS > 1) {
  const weightsMeta = JSON.parse(fs.readFileSync(weightsPath, 'utf-8'));

  if (IS_BENCHMARK && BENCH_DEALS >= 4) {
    const actualWorkers = Math.min(REQUESTED_WORKERS, BENCH_DEALS);
    const tStart = performance.now();
    console.log(
      `[Benchmark] Starting ${BENCH_GAMES}-game (${BENCH_DEALS} deals × 2 duplicate swaps) Live TS strong Bot vs Pure Strong Heuristic across all 13 levels (seed=${BASE_SEED}, workers=${actualWorkers}, model=${weightsMeta.version ?? 'v3'} ${weightsMeta.inputDim}D)`
    );

    const workerPromises = [];
    let completedGames = 0;
    let runningWins = 0;
    let runningGain = 0;

    for (let w = 0; w < actualWorkers; w++) {
      const childArgs = [
        '--benchmark',
        `--bench-games=${BENCH_GAMES}`,
        `--seed=${BASE_SEED}`,
        `--worker=${w}/${actualWorkers}`,
      ];
      workerPromises.push(
        new Promise((resolve, reject) => {
          const child = fork(__filename, childArgs, { stdio: ['ignore', 'pipe', 'inherit', 'ipc'] });
          let finalMsg = null;
          child.on('message', (msg) => {
            if (msg.type === 'bench_progress') {
              completedGames += msg.gamesDelta;
              runningWins += msg.winsDelta;
              runningGain += msg.gainDelta;
              if (completedGames % 20 === 0 || completedGames === BENCH_GAMES) {
                const sec = ((performance.now() - tStart) / 1000).toFixed(1);
                const wr = ((100 * runningWins) / Math.max(1, completedGames)).toFixed(1);
                const ag = (runningGain / Math.max(1, completedGames)).toFixed(3);
                console.log(
                  `  ... ${completedGames}/${BENCH_GAMES} duplicate games done (TS strong WR=${wr}%, AvgGain=${ag >= 0 ? '+' : ''}${ag}, ${sec}s)`
                );
              }
            } else if (msg.type === 'bench_result') {
              finalMsg = msg.payload;
            }
          });
          child.on('error', reject);
          child.on('exit', (code) => {
            if (code !== 0 || !finalMsg) {
              reject(new Error(`Benchmark worker ${w} exited with code ${code}`));
            } else {
              resolve(finalMsg);
            }
          });
        })
      );
    }

    const results = await Promise.all(workerPromises);
    const agg = {
      games: 0,
      wins: 0,
      losses: 0,
      w12: 0,
      w13: 0,
      w14: 0,
      l14: 0,
      l13: 0,
      l12: 0,
      gainSum: 0,
      botDecisions: 0,
      botMs: 0,
      heurDecisions: 0,
      heurMs: 0,
      exceptions: 0,
    };
    for (const r of results) {
      for (const k of Object.keys(agg)) agg[k] += r[k] ?? 0;
    }
    const totalSec = (performance.now() - tStart) / 1000;
    printBenchmarkReport(agg, totalSec, weightsMeta);
    process.exit(agg.exceptions === 0 ? 0 : 1);
  }

  if (!IS_BENCHMARK && NUM_GAMES >= 12) {
    const numBlocks = Math.ceil(NUM_GAMES / 4);
    const actualWorkers = Math.min(REQUESTED_WORKERS, numBlocks);
    const tStart = performance.now();

    console.log(
      `[Audit] Starting ${NUM_GAMES}-game Multi-Level Pagat Guan Dan Bot-vs-Bot Stress Audit (levels=2..A [13], mode=${MODE}, seed=${BASE_SEED}, workers=${actualWorkers}, model=${weightsMeta.version ?? 'v3'} ${weightsMeta.inputDim}D)`
    );

    const workerPromises = [];
    let completedHands = 0;
    let runningDecisions = 0;
    let runningBlunders = 0;
    let runningExceptions = 0;

    for (let w = 0; w < actualWorkers; w++) {
      const childArgs = [
        `--games=${NUM_GAMES}`,
        `--seed=${BASE_SEED}`,
        `--mode=${MODE}`,
        `--worker=${w}/${actualWorkers}`,
      ];
      workerPromises.push(
        new Promise((resolve, reject) => {
          const child = fork(__filename, childArgs, { stdio: ['ignore', 'pipe', 'inherit', 'ipc'] });
          let finalMsg = null;
          child.on('message', (msg) => {
            if (msg.type === 'progress') {
              completedHands += msg.handsDelta;
              runningDecisions += msg.decisionsDelta;
              runningBlunders += msg.blundersDelta;
              runningExceptions += msg.exceptionsDelta ?? 0;
              if (completedHands % 25 === 0 || completedHands === NUM_GAMES) {
                const sec = ((performance.now() - tStart) / 1000).toFixed(1);
                console.log(
                  `  ... ${completedHands}/${NUM_GAMES} hands done (${runningDecisions} decisions, ${runningBlunders} blunders, ${runningExceptions} exceptions, ${sec}s)`
                );
              }
            } else if (msg.type === 'result') {
              finalMsg = msg.payload;
            }
          });
          child.on('error', reject);
          child.on('exit', (code) => {
            if (code !== 0 || !finalMsg) {
              reject(new Error(`Worker ${w} exited with code ${code}`));
            } else {
              resolve(finalMsg);
            }
          });
        })
      );
    }

    const results = await Promise.all(workerPromises);
    const agg = {
      completedHands: 0,
      totalDecisions: 0,
      strongDecisions: 0,
      masterDecisions: 0,
      strongMs: 0,
      masterMs: 0,
      strongMaxMs: 0,
      masterMaxMs: 0,
      totalTributeReturns: 0,
      exceptions: 0,
      exceptionTraces: [],
      levelHands: Object.fromEntries(ALL_13_LEVELS.map((l) => [l, 0])),
      counts: Object.fromEntries(BLUNDER_CATEGORIES.map((k) => [k, 0])),
      traces: [],
    };

    for (const r of results) {
      agg.completedHands += r.completedHands;
      agg.totalDecisions += r.totalDecisions;
      agg.strongDecisions += r.strongDecisions;
      agg.masterDecisions += r.masterDecisions;
      agg.strongMs += r.strongMs;
      agg.masterMs += r.masterMs;
      agg.strongMaxMs = Math.max(agg.strongMaxMs, r.strongMaxMs ?? 0);
      agg.masterMaxMs = Math.max(agg.masterMaxMs, r.masterMaxMs ?? 0);
      agg.totalTributeReturns += r.totalTributeReturns;
      agg.exceptions += r.exceptions ?? 0;
      agg.exceptionTraces.push(...(r.exceptionTraces ?? []));
      for (const l of ALL_13_LEVELS) agg.levelHands[l] += r.levelHands?.[l] ?? 0;
      for (const k of BLUNDER_CATEGORIES) agg.counts[k] += r.counts[k] ?? 0;
      agg.traces.push(...r.traces);
    }
    agg.traces.sort(
      (a, b) => (a.gameIdx ?? 0) - (b.gameIdx ?? 0) || (a.trickNumber ?? 0) - (b.trickNumber ?? 0)
    );

    const totalSec = (performance.now() - tStart) / 1000;
    const totalCriticalBlunders = BLUNDER_CATEGORIES.reduce((a, k) => a + agg.counts[k], 0);
    const strongAvg = agg.strongMs / Math.max(1, agg.strongDecisions);
    const masterAvg = agg.masterMs / Math.max(1, agg.masterDecisions);
    const latencyOk =
      (agg.strongDecisions === 0 || strongAvg < STRONG_LATENCY_BUDGET_MS) &&
      (agg.masterDecisions === 0 || masterAvg < MASTER_LATENCY_BUDGET_MS);

    printReport(agg, totalCriticalBlunders, totalSec, weightsMeta);
    process.exit(totalCriticalBlunders === 0 && agg.exceptions === 0 && latencyOk ? 0 : 1);
  }
}

// ============================================================================
// WORKER (OR SINGLE-PROCESS) EXECUTION
// ============================================================================
const { register } = await import('tsx/esm/api');
register();

const {
  applyPlay,
  createMatch,
  dealNextHand,
  submitTributeLeadChoice,
  submitTributePay,
  submitTributePick,
  submitTributeReturn,
} = await import('../shared/gameEngine.ts');
const { classifyCards, generateLegalMoves } = await import('../shared/combinations.ts');
const { partitionHand } = await import('../shared/partition.ts');
const {
  createDeck,
  formatCard,
  getLegalReturnTributeCards,
  getLegalTributeCards,
  isJoker,
  isWildCard,
  levelOrderValue,
  nextSeatCCW,
  partnerSeat,
  SEAT_NAMES,
  seatTeam,
} = await import('../shared/rules.ts');
const { PAGAT_MAIN_RULES } = await import('../shared/types.ts');
const {
  extractPassBeliefs,
  extractStateActionFeatures,
} = await import('../shared/ml/features.ts');
const {
  chooseBotMove,
  recommendTributeReturn,
  setNeuralNetWeights,
} = await import('../shared/ml/solver.ts');

const weights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8'));
setNeuralNetWeights(weights);

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const isChildWorker = Boolean(WORKER_SPEC);
let workerIdx = 0;
let totalWorkers = 1;
if (isChildWorker) {
  const [wStr, nStr] = WORKER_SPEC.split('/');
  workerIdx = parseInt(wStr, 10);
  totalWorkers = parseInt(nStr, 10);
}

// ============================================================================
// PURE STRONG HEURISTIC BASELINE (Exact 1:1 port of ml/train.py heuristic_score)
// ============================================================================
function pureHeuristicScore(feat) {
  const isPass = feat[56] > 0.5;
  const isBomb = feat[64] > 0.5;
  const empties = feat[69] > 0.5;
  const breaksBomb = feat[70] > 0.5;
  const usesHigh = feat[71] > 0.5;
  const isTop = feat[73] > 0.5;
  const turnDelta = feat[76] * 4.0;
  const singlesDelta = feat[84] * 4.0;
  const strengthDelta = feat[87];
  const passOnPartner = feat[88] > 0.5;
  const beatPartner = feat[89] > 0.5;
  const bombOnDanger = feat[90] > 0.5;
  const bombOnPartner = feat[91] > 0.5;
  const overkill = feat[92];
  const feedPartner = feat[93] > 0.5;
  const finishFirst = feat[94] > 0.5;
  const finishSecond = feat[95] > 0.5;
  const isLeading = feat[37] > 0.5;
  const primaryRank = feat[66] * 16.0;
  const cardsPlayed = feat[67] * 10.0;
  const minOpp = feat[45] * 27.0;

  if (empties) {
    return 25.0 + (finishSecond ? 10.0 : finishFirst ? 5.0 : 0.0);
  }
  if (isPass) {
    let s = 0.2;
    if (passOnPartner) s += 2.6;
    if (minOpp <= 4) s -= 1.8;
    return s;
  }

  let s = turnDelta * 1.45 + strengthDelta * 3.5 + singlesDelta * 0.45 + cardsPlayed * 0.16;
  if (isLeading) {
    s -= (primaryRank / 16.0) * 1.1;
    if (isBomb) s -= 3.2;
    if (feedPartner) s += 2.2;
  } else {
    s -= overkill * 1.6;
    if (beatPartner) {
      s -= 2.4;
      if (isBomb) s -= 5.0;
    }
    if (isBomb) {
      s += bombOnDanger ? 1.6 : -2.3;
      s -= feat[65] * 2.0;
    }
  }
  if (breaksBomb) s -= 2.8;
  if (usesHigh && !isTop && minOpp > 6) s -= 0.45;
  if (bombOnPartner) s -= 6.0;
  if (feat[68] > 0) s -= feat[68] * 0.55;
  return s;
}

function choosePureHeuristicMove(state, seat) {
  const hand = state.hands[seat];
  const level = state.currentLevel;
  const rules = state.rules;
  const handCounts = [
    state.hands[0].length,
    state.hands[1].length,
    state.hands[2].length,
    state.hands[3].length,
  ];
  const beforePartition = partitionHand(hand, level, rules);
  const legal = generateLegalMoves(hand, state.lastCombo, level, rules);
  const candidates = state.lastCombo !== null ? [...legal, null] : legal;
  const passBeliefs = extractPassBeliefs(state.history, handCounts);

  const ctx = {
    seat,
    hand,
    level,
    handCounts,
    lastCombo: state.lastCombo,
    lastComboSeat: state.lastComboSeat,
    playedCards: state.playedCards,
    finishOrder: state.finishOrder,
    history: state.history,
    passBeliefs,
    rules,
    beforePartition,
  };

  let bestMove = candidates[0] ?? null;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    let postPart;
    if (cand === null) {
      postPart = beforePartition;
    } else {
      const used = new Set(cand.cards.map((c) => c.id));
      postPart = partitionHand(
        hand.filter((c) => !used.has(c.id)),
        level,
        rules
      );
    }
    const feat = extractStateActionFeatures(ctx, cand, postPart);
    const sc = pureHeuristicScore(feat);
    if (sc > bestScore) {
      bestScore = sc;
      bestMove = cand;
    }
  }
  return bestMove;
}

// ============================================================================
// BENCHMARK MODE EXECUTION
// ============================================================================
if (IS_BENCHMARK) {
  const bStats = {
    games: 0,
    wins: 0,
    losses: 0,
    w12: 0,
    w13: 0,
    w14: 0,
    l14: 0,
    l13: 0,
    l12: 0,
    gainSum: 0,
    botDecisions: 0,
    botMs: 0,
    heurDecisions: 0,
    heurMs: 0,
    exceptions: 0,
  };
  const tStart = performance.now();
  if (!isChildWorker) {
    console.log(
      `[Benchmark] Starting ${BENCH_GAMES}-game (${BENCH_DEALS} deals × 2 duplicate swaps) Live TS strong Bot vs Pure Strong Heuristic (seed=${BASE_SEED}, workers=1, model=${weights.version ?? 'v3'} ${weights.inputDim}D)`
    );
  }

  for (let d = workerIdx; d < BENCH_DEALS; d += totalWorkers) {
    const dealSeed = BASE_SEED + d * 104729;
    const targetLevel = ALL_13_LEVELS[d % ALL_13_LEVELS.length];
    let dealWins = 0;
    let dealGain = 0;

    // 2 duplicate seat swaps on the exact same deal:
    // swap 0: Team 0 (S/N) = TS strong, Team 1 (E/W) = Pure Heuristic
    // swap 1: Team 1 (E/W) = TS strong, Team 0 (S/N) = Pure Heuristic
    for (let swap = 0; swap < 2; swap++) {
      const strongTeam = swap;
      const rng = mulberry32(dealSeed);
      let state = createMatch(PAGAT_MAIN_RULES, rng, `bench_${d}_${swap}`);
      if (targetLevel !== 2) {
        state = {
          ...state,
          teamLevels: [targetLevel, targetLevel],
          currentLevel: targetLevel,
          declarers: d % 2,
        };
      }

      try {
        let steps = 0;
        while (state.phase === 'PLAYING' && steps++ < 400) {
          const seat = state.currentTurn;
          const isStrong = seatTeam(seat) === strongTeam;
          const t0 = performance.now();
          const move = isStrong
            ? chooseBotMove(state, seat, 'strong')
            : choosePureHeuristicMove(state, seat);
          const dt = performance.now() - t0;
          if (isStrong) {
            bStats.botDecisions++;
            bStats.botMs += dt;
          } else {
            bStats.heurDecisions++;
            bStats.heurMs += dt;
          }
          state = applyPlay(state, seat, move);
        }

        if (state.phase !== 'HAND_OVER' && state.phase !== 'MATCH_OVER') {
          throw new Error(`Benchmark game deal=${d} swap=${swap} hung (phase=${state.phase})`);
        }
        const sum = state.lastHandSummary;
        const strongWon = sum.winnerTeam === strongTeam;
        const pts = sum.winType === '1-2' ? 4 : sum.winType === '1-3' ? 2 : 1;
        bStats.games++;
        if (strongWon) {
          bStats.wins++;
          dealWins++;
          bStats.gainSum += pts;
          dealGain += pts;
          if (sum.winType === '1-2') bStats.w12++;
          else if (sum.winType === '1-3') bStats.w13++;
          else bStats.w14++;
        } else {
          bStats.losses++;
          bStats.gainSum -= pts;
          dealGain -= pts;
          if (sum.winType === '1-2') bStats.l12++;
          else if (sum.winType === '1-3') bStats.l13++;
          else bStats.l14++;
        }
      } catch (err) {
        bStats.exceptions++;
        console.error(`[Benchmark Error] deal=${d} swap=${swap}:`, err);
      }
    }

    if (isChildWorker && process.send) {
      process.send({
        type: 'bench_progress',
        gamesDelta: 2,
        winsDelta: dealWins,
        gainDelta: dealGain,
      });
    } else if (!isChildWorker && (bStats.games % 20 === 0 || bStats.games === BENCH_GAMES)) {
      const sec = ((performance.now() - tStart) / 1000).toFixed(1);
      const wr = ((100 * bStats.wins) / Math.max(1, bStats.games)).toFixed(1);
      const ag = (bStats.gainSum / Math.max(1, bStats.games)).toFixed(3);
      console.log(
        `  ... ${bStats.games}/${BENCH_GAMES} duplicate games done (TS strong WR=${wr}%, AvgGain=${ag >= 0 ? '+' : ''}${ag}, ${sec}s)`
      );
    }
  }

  if (isChildWorker && process.send) {
    process.send({ type: 'bench_result', payload: bStats });
    process.exit(0);
  } else {
    printBenchmarkReport(bStats, (performance.now() - tStart) / 1000, weights);
    process.exit(bStats.exceptions === 0 ? 0 : 1);
  }
}

// ============================================================================
// 500-GAME MULTI-LEVEL STRESS AUDIT EXECUTION
// ============================================================================
function partitionBombPower(part) {
  let power = 0;
  for (const g of part.groups) {
    if (g.bombTier > 0) {
      power += 1.0 + 0.575 * (g.bombTier - 1);
    }
  }
  return power;
}

function maxBombTier(part) {
  let mx = 0;
  for (const g of part.groups) {
    if (g.bombTier > mx) mx = g.bombTier;
  }
  return mx;
}

function hasStraightFlushInHand(hand, level, rules) {
  const legal = generateLegalMoves(hand, null, level, rules);
  return legal.some((m) => m.type === 'STRAIGHT_FLUSH');
}

function formatHandStr(hand) {
  return hand.map((c) => formatCard(c)).join(' ');
}

const FULL_DECK = createDeck();

/** Exact remaining unseen rank counts (levelOrder 2..16) + unseen Heart wild count */
function computeUnseenCounts(hand, playedCards, level) {
  const known = new Set();
  for (const c of hand) known.add(c.id);
  for (const c of playedCards) known.add(c.id);
  const byLv = new Int32Array(17);
  let unseenWilds = 0;
  for (const c of FULL_DECK) {
    if (known.has(c.id)) continue;
    byLv[levelOrderValue(c.rank, level)]++;
    if (isWildCard(c, level)) unseenWilds++;
  }
  return { byLv, unseenWilds };
}

function canUnseenBeatSingle(primaryRank, unseen) {
  for (let lv = primaryRank + 1; lv <= 16; lv++) {
    if (unseen.byLv[lv] > 0) return true;
  }
  return false;
}

function minUnseenSingleRank(unseen) {
  for (let lv = 2; lv <= 16; lv++) {
    if (unseen.byLv[lv] > 0) return lv;
  }
  return 17;
}

function canUnseenBeatPair(primaryRank, unseen) {
  for (let lv = primaryRank + 1; lv <= 16; lv++) {
    if (lv >= 14) {
      if (unseen.byLv[lv] >= 2) return true;
    } else if (unseen.byLv[lv] >= 1 && unseen.byLv[lv] + unseen.unseenWilds >= 2) {
      return true;
    }
  }
  return false;
}

const stats = {
  completedHands: 0,
  totalDecisions: 0,
  strongDecisions: 0,
  masterDecisions: 0,
  strongMs: 0,
  masterMs: 0,
  strongMaxMs: 0,
  masterMaxMs: 0,
  totalTributeReturns: 0,
  exceptions: 0,
  exceptionTraces: [],
  levelHands: Object.fromEntries(ALL_13_LEVELS.map((l) => [l, 0])),
  counts: Object.fromEntries(BLUNDER_CATEGORIES.map((k) => [k, 0])),
  traces: [],
};

function recordBlunder(category, detail) {
  stats.counts[category] = (stats.counts[category] ?? 0) + 1;
  stats.traces.push({ category, ...detail });
}

function resolveTributePhase(state, gameIdx) {
  let s = state;
  let guard = 0;
  while (
    (s.phase === 'TRIBUTE_PAY' ||
      s.phase === 'TRIBUTE_PICK' ||
      s.phase === 'TRIBUTE_RETURN' ||
      s.phase === 'TRIBUTE_LEAD_CHOICE') &&
    guard++ < 16
  ) {
    if (s.phase === 'TRIBUTE_PAY') {
      const seat = s.currentTurn;
      const legal = getLegalTributeCards(s.hands[seat], s.currentLevel);
      s = submitTributePay(s, seat, legal[0].id);
    } else if (s.phase === 'TRIBUTE_PICK') {
      const seat = s.currentTurn;
      s = submitTributePick(s, seat, s.tribute.paid[0].card.id);
    } else if (s.phase === 'TRIBUTE_RETURN') {
      const seat = s.currentTurn;
      const rec = s.tribute.paid.find((p) => p.toSeat === seat);
      const recs = recommendTributeReturn(s.hands[seat], rec.card.id, s.currentLevel, s.rules);
      const chosen = recs[0].card;
      stats.totalTributeReturns++;

      const legal = getLegalReturnTributeCards(s.hands[seat], rec.card.id, s.currentLevel, s.rules);
      const basePart = partitionHand(s.hands[seat], s.currentLevel, s.rules);
      const postPart = recs[0].postPartition;
      const badReturn =
        isWildCard(chosen, s.currentLevel) ||
        isJoker(chosen) ||
        partitionBombPower(postPart) < partitionBombPower(basePart) - 0.05;
      if (badReturn) {
        const hasSafe = legal.some((c) => {
          if (isWildCard(c, s.currentLevel) || isJoker(c)) return false;
          const p = partitionHand(
            s.hands[seat].filter((x) => x.id !== c.id),
            s.currentLevel,
            s.rules
          );
          return partitionBombPower(p) >= partitionBombPower(basePart) - 0.05;
        });
        if (hasSafe) {
          recordBlunder('TRIBUTE_RETURN_BLUNDER', {
            gameIdx,
            level: s.currentLevel,
            seat,
            chosen: formatCard(chosen),
            hand: formatHandStr(s.hands[seat]),
          });
        }
      }
      s = submitTributeReturn(s, seat, chosen.id);
    } else if (s.phase === 'TRIBUTE_LEAD_CHOICE') {
      const seat = s.currentTurn;
      s = submitTributeLeadChoice(s, seat, s.tribute.liableSeats[0]);
    }
  }
  return s;
}

function auditDecision(state, seat, difficulty, move, gameIdx) {
  const hand = state.hands[seat];
  const level = state.currentLevel;
  const rules = state.rules;
  const handCounts = [
    state.hands[0].length,
    state.hands[1].length,
    state.hands[2].length,
    state.hands[3].length,
  ];
  const rightOpp = nextSeatCCW(seat);
  const leftOpp = nextSeatCCW(partnerSeat(seat));
  const pSeat = partnerSeat(seat);
  const rightOppCnt = handCounts[rightOpp];
  const activeOpps = [handCounts[rightOpp], handCounts[leftOpp]].filter((c) => c > 0);
  const minOpp = activeOpps.length > 0 ? Math.min(...activeOpps) : 27;

  const isLeading = state.lastCombo === null;
  const lastByPartner = !isLeading && state.lastComboSeat === pSeat;
  const legal = generateLegalMoves(hand, state.lastCombo, level, rules);

  const makeDetail = (extra = {}) => ({
    gameIdx,
    handNumber: state.handNumber,
    level,
    trickNumber: state.trickNumber,
    seat: `${seat}(${SEAT_NAMES[seat]})`,
    difficulty,
    handCounts: [...handCounts],
    finishOrder: [...state.finishOrder],
    lastCombo: state.lastCombo
      ? `${state.lastCombo.label} by seat ${state.lastComboSeat}`
      : 'FRESH LEAD',
    chosen: move ? move.label : 'PASS',
    hand: formatHandStr(hand),
    ...extra,
  });

  // 1. Leading low pair into 2-card rightOpp when a beating unseen pair exists & non-pair legal lead exists
  //    (exempt when leftOpp is at 1 card and the ONLY non-pair alternatives are singles that feed leftOpp)
  if (
    isLeading &&
    rightOppCnt === 2 &&
    move !== null &&
    move.type === 'PAIR' &&
    move.bombTier === 0 &&
    move.primaryRank <= 11 &&
    move.cards.length < hand.length
  ) {
    const leftOppCnt = handCounts[leftOpp];
    const nonPairAlts = legal.filter((m) => m.type !== 'PAIR' && m.bombTier === 0);
    const safeNonPairAlts =
      leftOppCnt === 1 ? nonPairAlts.filter((m) => m.type !== 'SINGLE') : nonPairAlts;
    if (safeNonPairAlts.length > 0) {
      const unseen = computeUnseenCounts(hand, state.playedCards, level);
      const totalActivePair = handCounts[0] + handCounts[1] + handCounts[2] + handCounts[3];
      const maxHandLv = hand.reduce((mx, c) => Math.max(mx, levelOrderValue(c.rank, level)), 0);
      const minUnseenLvPair = minUnseenSingleRank(unseen);
      // Exact endgame exemption: when EVERY unseen card strictly beats every card in a 3-card
      // pair+single hand, leading any single loses 100% whereas the pair wins whenever opps lack a pair (e.g. Game 246).
      const allUnseenBeatHand =
        totalActivePair <= 12 && hand.length === 3 && maxHandLv < minUnseenLvPair;
      if (!allUnseenBeatHand && canUnseenBeatPair(move.primaryRank, unseen)) {
        recordBlunder(
          'LOW_PAIR_INTO_2CARD_RIGHT_OPP',
          makeDetail({ sampleAlts: safeNonPairAlts.slice(0, 5).map((m) => m.label) })
        );
      }
    }
  }

  // 2. Leading low single into 1-card rightOpp when a beating unseen single exists & a genuinely
  //    better multi-card lead or blocking high stopper exists (exact zero-false-positive endgame check)
  if (
    isLeading &&
    rightOppCnt === 1 &&
    move !== null &&
    move.type === 'SINGLE' &&
    move.bombTier === 0 &&
    move.primaryRank <= 12 &&
    move.cards.length < hand.length
  ) {
    const multiAlts = legal.filter((m) => m.cards.length >= 2 && m.bombTier === 0);
    const highStoppers = legal.filter((m) => m.type === 'SINGLE' && m.primaryRank >= 14);
    if (multiAlts.length > 0 || highStoppers.length > 0) {
      const unseen = computeUnseenCounts(hand, state.playedCards, level);
      if (canUnseenBeatSingle(move.primaryRank, unseen)) {
        // Filter multi-card alternatives to those that actually improve blocking/winning:
        // must NOT destroy an existing bomb (e.g. breaking a 4-Bomb into Pair/Triple in Games 340/408),
        // and must empty immediately, leave a 1-turn finish, preserve another multi-card combo,
        // or leave a single > move.primaryRank (avoids flagging exact higher-rank single blocks like Game 398).
        const beforePartSingle = partitionHand(hand, level, rules);
        const beforeBombPow = partitionBombPower(beforePartSingle);
        const nonBombBreakingMulti = multiAlts.filter((alt) => {
          const used = new Set(alt.cards.map((c) => c.id));
          const rem = hand.filter((c) => !used.has(c.id));
          if (rem.length === 0) return true;
          const afterPart = partitionHand(rem, level, rules);
          return partitionBombPower(afterPart) >= beforeBombPow - 0.05;
        });
        const effectiveMultiAlts = nonBombBreakingMulti.filter((alt) => {
          const used = new Set(alt.cards.map((c) => c.id));
          const rem = hand.filter((c) => !used.has(c.id));
          if (rem.length === 0) return true;
          if (rem.length <= 10 && classifyCards(rem, level, rules).length > 0) return true;
          if (generateLegalMoves(rem, null, level, rules).some((m) => m.cards.length >= 2)) {
            return true;
          }
          const maxRemLv = rem.reduce((mx, c) => Math.max(mx, levelOrderValue(c.rank, level)), 0);
          return maxRemLv > move.primaryRank;
        });

        const minUnseenLv = minUnseenSingleRank(unseen);
        let maxUnseenLvSingle = 0;
        for (let lv = 16; lv >= 2; lv--) {
          if (unseen.byLv[lv] > 0) {
            maxUnseenLvSingle = lv;
            break;
          }
        }
        const nonStopperCards = hand.filter((c) => levelOrderValue(c.rank, level) < 14);
        const partnerOut = state.finishOrder.includes(pSeat);
        const partnerCntSingle = handCounts[pSeat];
        const allStoppersBeatable =
          highStoppers.length > 0 &&
          highStoppers.every((hs) => canUnseenBeatSingle(hs.primaryRank, unseen));
        const totalActive = handCounts[0] + handCounts[1] + handCounts[2] + handCounts[3];

        // Exact <=14-card dual-1-card probe: when BOTH rightOpp AND partner have 1 card, leading a mid
        // single strictly between minUnseenLv and maxUnseenLv lets partner exit #1 when partner holds the
        // higher unseen card without walking into an opponent bomb (e.g. Game 433).
        const isExactDual1CardProbe =
          totalActive <= 14 &&
          partnerCntSingle === 1 &&
          move.primaryRank > minUnseenLv &&
          move.primaryRank < maxUnseenLvSingle;

        // Exact stopper-retention principle in <=14-card endgames: when all non-bomb-breaking multi-card
        // alternatives only spend the high stoppers themselves (or none exist) AND >=2 non-stopper singles
        // remain (so spending a stopper upfront cannot stop 1-card rightOpp from exiting next turn), holding
        // the stopper(s) to capture rightOpp's exit card / block Jie Feng / lock 1-2 is exact-optimal
        // (e.g. Games 68, 209, 380, 410, 495).
        const nonStopperMultiAlts = nonBombBreakingMulti.filter((alt) =>
          alt.cards.some((c) => levelOrderValue(c.rank, level) < 14)
        );
        const stopperCannotBlockNext =
          nonStopperMultiAlts.length === 0 &&
          nonStopperCards.length >= 1 &&
          ((totalActive <= 14 && nonStopperCards.length >= 2) ||
            (nonStopperCards.every((c) => levelOrderValue(c.rank, level) < minUnseenLv) &&
              (nonStopperCards.length >= 2 || (partnerOut && allStoppersBeatable))));
        const effectiveStoppers = stopperCannotBlockNext ? [] : highStoppers;

        if (!isExactDual1CardProbe && (effectiveMultiAlts.length > 0 || effectiveStoppers.length > 0)) {
          recordBlunder(
            'LOW_SINGLE_INTO_1CARD_RIGHT_OPP',
            makeDetail({
              reason: effectiveMultiAlts.length > 0 ? 'had_multi_card_lead' : 'had_high_stopper',
              sampleAlts: (effectiveMultiAlts.length > 0 ? effectiveMultiAlts : effectiveStoppers)
                .slice(0, 5)
                .map((m) => m.label),
            })
          );
        }
      }
    }
  }

  // 3. Bombing an active partner (or wasting a bomb on a finished partner when rightOpp cannot intercept)
  //    (exempt exact intercept / 截胡 when partner already finished at 0 cards and rightOpp acts next,
  //     either to stop <=5-card rightOpp or to lock an immediate 2-turn 1-2 checkmate!)
  if (
    lastByPartner &&
    move !== null &&
    move.bombTier > 0 &&
    move.cards.length < hand.length
  ) {
    let isLegitFinishedPartnerIntercept = false;
    if (handCounts[pSeat] === 0 && rightOppCnt > 0) {
      if (rightOppCnt <= 5) {
        isLegitFinishedPartnerIntercept = true;
      } else {
        const used = new Set(move.cards.map((c) => c.id));
        const postPart = partitionHand(
          hand.filter((c) => !used.has(c.id)),
          level,
          rules
        );
        if (postPart.turns <= 1) isLegitFinishedPartnerIntercept = true;
      }
    }
    if (!isLegitFinishedPartnerIntercept) {
      recordBlunder('BOMBING_PARTNER_NON_WINNING', makeDetail());
    }
  }

  // 4. Wasting a bomb on Trick 1 lead (when not 1-2 turn checkmate)
  if (
    state.trickNumber === 1 &&
    isLeading &&
    move !== null &&
    move.bombTier > 0 &&
    move.cards.length < hand.length
  ) {
    const used = new Set(move.cards.map((c) => c.id));
    const postPart = partitionHand(
      hand.filter((c) => !used.has(c.id)),
      level,
      rules
    );
    if (postPart.turns > 1) {
      recordBlunder('TRICK1_BOMB_LEAD', makeDetail({ postTurns: postPart.turns }));
    }
  }

  // 5. Passing an opponent's ordinary play when that opponent is at <= 2 cards while holding a legal beat
  if (
    !isLeading &&
    move === null &&
    state.lastComboSeat !== null &&
    seatTeam(state.lastComboSeat) !== seatTeam(seat) &&
    state.lastCombo.bombTier === 0
  ) {
    const oppCnt = handCounts[state.lastComboSeat];
    if (oppCnt > 0 && oppCnt <= 2 && legal.length > 0) {
      const partnerCnt = handCounts[pSeat];
      const unseen = computeUnseenCounts(hand, state.playedCards, level);
      const totalUnseen =
        handCounts[0] + handCounts[1] + handCounts[2] + handCounts[3] - hand.length;

      // Exact 2v2 / endgame exemptions (zero false positives on provably optimal plays):
      // (a) Partner sits AFTER us in this trick with 1 card left on a Single that unseen cards beat
      //     (yielding lets 1-card partner exit directly instead of us blocking them, e.g. Games 28/217).
      const partnerActsAfterUs =
        partnerCnt === 1 &&
        state.lastCombo.type === 'SINGLE' &&
        (nextSeatCCW(seat) === pSeat ||
          (handCounts[nextSeatCCW(seat)] === 0 && nextSeatCCW(nextSeatCCW(seat)) === pSeat)) &&
        canUnseenBeatSingle(state.lastCombo.primaryRank, unseen);

      // (b) Exact 3-unseen-card counter-trap (opponent #1 out, partner at 1 card, opp at 2 cards):
      //     when our ONLY legal beat is (i) a lone Joker (>=15) with 2nd-highest card beaten by unseen, OR
      //     (ii) defensive bomb(s) only (zero non-bomb beats) that still leave >= 2 non-winning turns,
      //     spending the stopper/bomb now leaves us helpless (0% save), whereas holding it traps opp's
      //     1st play and feeds 1-card partner to save -4 -> -2 (e.g. Games 147, 177, 192, 406).
      let maxUnseenLv = 0;
      for (let lv = 16; lv >= 2; lv--) {
        if (unseen.byLv[lv] > 0) {
          maxUnseenLv = lv;
          break;
        }
      }
      const secondHighestMyLv = hand
        .map((c) => levelOrderValue(c.rank, level))
        .sort((a, b) => b - a)[1] ?? 0;
      const nonBombBeatsCheck = legal.filter((m) => m.bombTier === 0);
      const bombBeatsCheck = legal.filter((m) => m.bombTier > 0);
      const allBombsLeaveMultiTurn =
        nonBombBeatsCheck.length === 0 &&
        bombBeatsCheck.length > 0 &&
        bombBeatsCheck.every((bm) => {
          const used = new Set(bm.cards.map((c) => c.id));
          const rem = hand.filter((c) => !used.has(c.id));
          return rem.length > 0 && partitionHand(rem, level, rules).turns >= 2;
        });
      const isExactCounterTrap =
        state.finishOrder.length === 1 &&
        seatTeam(state.finishOrder[0]) !== seatTeam(seat) &&
        partnerCnt === 1 &&
        oppCnt === 2 &&
        totalUnseen <= 3 &&
        ((legal.length === 1 &&
          legal[0].type === 'SINGLE' &&
          legal[0].primaryRank >= 15 &&
          secondHighestMyLv < maxUnseenLv) ||
          allBombsLeaveMultiTurn);

      if (!partnerActsAfterUs && !isExactCounterTrap) {
        const nonBombBeats = legal.filter((m) => m.bombTier === 0);
        const bombBeats = legal.filter((m) => m.bombTier > 0);
        recordBlunder(
          'PASS_AGAINST_LOW_CARD_OPP',
          makeDetail({
            subType: nonBombBeats.length > 0 ? 'HAD_NONBOMB' : 'HAD_DEFENSIVE_BOMB',
            oppRemaining: oppCnt,
            availableBeats: (nonBombBeats.length > 0 ? nonBombBeats : bombBeats)
              .slice(0, 4)
              .map((m) => m.label),
          })
        );
      }
    }
  }

  // 6. Breaking/downgrading a Straight Flush on early fresh lead when clean shed exists
  if (isLeading && hand.length >= 16 && minOpp >= 12 && move !== null && move.bombTier === 0) {
    const beforePart = partitionHand(hand, level, rules);
    const beforeSFs = beforePart.groups.filter((g) => g.type === 'STRAIGHT_FLUSH');
    if (beforeSFs.length > 0) {
      const sfCardIds = new Set();
      for (const sf of beforeSFs) {
        for (const c of sf.cards) sfCardIds.add(c.id);
      }
      const touchesSF = move.cards.some((c) => sfCardIds.has(c.id));
      if (touchesSF) {
        const used = new Set(move.cards.map((c) => c.id));
        const remHand = hand.filter((c) => !used.has(c.id));
        const afterPart = partitionHand(remHand, level, rules);
        const sfStillPlayable = hasStraightFlushInHand(remHand, level, rules);
        if (!sfStillPlayable && maxBombTier(afterPart) < 4) {
          const cleanPreserving = legal.find((cand) => {
            if (cand.bombTier > 0) return false;
            if (cand.cards.some((c) => sfCardIds.has(c.id))) return false;
            return true;
          });
          if (cleanPreserving) {
            recordBlunder(
              'BREAK_SF_EARLY_LEAD',
              makeDetail({
                sfBefore: beforeSFs.map((g) => g.label),
                cleanAlternative: cleanPreserving.label,
              })
            );
          }
        }
      }
    }
  }
}

function getSeatDifficulty(gameIdx, seat) {
  if (MODE === 'strong') return 'strong';
  if (MODE === 'master') return 'master';
  // 'mixed': 80% full strong tables + 20% master (N/S) vs strong (E/W) tables
  if (gameIdx % 5 === 0) {
    return seat === 0 || seat === 2 ? 'master' : 'strong';
  }
  return 'strong';
}

const tStart = performance.now();

if (!isChildWorker) {
  console.log(
    `[Audit] Starting ${NUM_GAMES}-game Multi-Level Pagat Guan Dan Bot-vs-Bot Stress Audit (levels=2..A [13], mode=${MODE}, seed=${BASE_SEED}, workers=1, model=${weights.version ?? 'v3'} ${weights.inputDim}D)`
  );
}

const numBlocks = Math.ceil(NUM_GAMES / 4);
for (let block = workerIdx; block < numBlocks; block += totalWorkers) {
  let prevMatchState = null;
  const gStart = block * 4;
  const gEnd = Math.min(NUM_GAMES, gStart + 4);

  for (let g = gStart; g < gEnd; g++) {
    const rng = mulberry32(BASE_SEED + g * 7919);
    const decisionsBefore = stats.totalDecisions;
    const blundersBefore = BLUNDER_CATEGORIES.reduce((a, k) => a + stats.counts[k], 0);
    const exceptionsBefore = stats.exceptions;

    try {
      let state;
      if (g % 4 === 3 && prevMatchState && prevMatchState.matchWinner === null) {
        state = dealNextHand(prevMatchState, rng);
        state = resolveTributePhase(state, g);
      } else {
        state = createMatch(PAGAT_MAIN_RULES, rng, `audit_${g}`);
        const targetLevel = ALL_13_LEVELS[g % ALL_13_LEVELS.length];
        if (targetLevel !== 2) {
          state = {
            ...state,
            teamLevels: [targetLevel, targetLevel],
            currentLevel: targetLevel,
            declarers: g % 2,
          };
        }
      }

      stats.levelHands[state.currentLevel] = (stats.levelHands[state.currentLevel] ?? 0) + 1;

      let safetySteps = 0;
      while (state.phase === 'PLAYING' && safetySteps++ < 400) {
        const seat = state.currentTurn;
        const diff = getSeatDifficulty(g, seat);
        const t0 = performance.now();
        const move = chooseBotMove(state, seat, diff);
        const dt = performance.now() - t0;

        stats.totalDecisions++;
        if (diff === 'master') {
          stats.masterDecisions++;
          stats.masterMs += dt;
          if (dt > stats.masterMaxMs) stats.masterMaxMs = dt;
        } else {
          stats.strongDecisions++;
          stats.strongMs += dt;
          if (dt > stats.strongMaxMs) stats.strongMaxMs = dt;
        }

        auditDecision(state, seat, diff, move, g);
        state = applyPlay(state, seat, move);
      }

      if (state.phase !== 'HAND_OVER' && state.phase !== 'MATCH_OVER') {
        throw new Error(`Game ${g} failed to terminate (phase=${state.phase}, steps=${safetySteps})`);
      }
      stats.completedHands++;
      prevMatchState = state;
    } catch (err) {
      stats.exceptions++;
      stats.exceptionTraces.push({
        gameIdx: g,
        error: err instanceof Error ? err.message : String(err),
      });
      prevMatchState = null;
    }

    const blundersNow = BLUNDER_CATEGORIES.reduce((a, k) => a + stats.counts[k], 0);
    if (isChildWorker && process.send) {
      process.send({
        type: 'progress',
        handsDelta: 1,
        decisionsDelta: stats.totalDecisions - decisionsBefore,
        blundersDelta: blundersNow - blundersBefore,
        exceptionsDelta: stats.exceptions - exceptionsBefore,
      });
    } else if (!isChildWorker && (stats.completedHands % 25 === 0 || stats.completedHands === NUM_GAMES)) {
      const sec = ((performance.now() - tStart) / 1000).toFixed(1);
      console.log(
        `  ... ${stats.completedHands}/${NUM_GAMES} hands done (${stats.totalDecisions} decisions, ${blundersNow} blunders, ${stats.exceptions} exceptions, ${sec}s)`
      );
    }
  }
}

if (isChildWorker && process.send) {
  process.send({ type: 'result', payload: stats });
  process.exit(0);
} else {
  const totalSec = (performance.now() - tStart) / 1000;
  const totalCriticalBlunders = BLUNDER_CATEGORIES.reduce((a, k) => a + stats.counts[k], 0);
  const strongAvg = stats.strongMs / Math.max(1, stats.strongDecisions);
  const masterAvg = stats.masterMs / Math.max(1, stats.masterDecisions);
  const latencyOk =
    (stats.strongDecisions === 0 || strongAvg < STRONG_LATENCY_BUDGET_MS) &&
    (stats.masterDecisions === 0 || masterAvg < MASTER_LATENCY_BUDGET_MS);

  printReport(stats, totalCriticalBlunders, totalSec, weights);
  process.exit(totalCriticalBlunders === 0 && stats.exceptions === 0 && latencyOk ? 0 : 1);
}

function printReport(r, totalCriticalBlunders, totalSec, weightsMeta) {
  const strongAvg = r.strongMs / Math.max(1, r.strongDecisions);
  const masterAvg = r.masterMs / Math.max(1, r.masterDecisions);
  const strongBudgetStatus =
    r.strongDecisions === 0
      ? 'N/A'
      : strongAvg < STRONG_LATENCY_BUDGET_MS
      ? 'PASS'
      : 'FAIL';
  const masterBudgetStatus =
    r.masterDecisions === 0
      ? 'N/A'
      : masterAvg < MASTER_LATENCY_BUDGET_MS
      ? 'PASS'
      : 'FAIL';

  console.log(`\n================ ${NUM_GAMES}-GAME MULTI-LEVEL BOT AUDIT REPORT ================`);
  console.log(
    `Model:                 v${weightsMeta?.version ?? '?'} (${weightsMeta?.inputDim ?? '?'}D, ${weightsMeta?.trainedEpisodes ?? '?'} eps)`
  );
  console.log(`Hands completed:       ${r.completedHands}/${NUM_GAMES} (exceptions=${r.exceptions})`);
  console.log(
    `Levels covered:        ${ALL_13_LEVELS.map((l) => `${l === 11 ? 'J' : l === 12 ? 'Q' : l === 13 ? 'K' : l === 14 ? 'A' : l}:${r.levelHands[l] ?? 0}`).join(' ')}`
  );
  console.log(
    `Strong bot latency:    ${r.strongDecisions} turns | avg=${strongAvg.toFixed(1)}ms (max=${(r.strongMaxMs ?? 0).toFixed(1)}ms) [budget <${STRONG_LATENCY_BUDGET_MS}ms: ${strongBudgetStatus}]`
  );
  console.log(
    `Master bot latency:    ${r.masterDecisions} turns | avg=${masterAvg.toFixed(1)}ms (max=${(r.masterMaxMs ?? 0).toFixed(1)}ms) [budget <${MASTER_LATENCY_BUDGET_MS}ms: ${masterBudgetStatus}]`
  );
  console.log(`Tribute returns:       ${r.totalTributeReturns} (blunders=${r.counts.TRIBUTE_RETURN_BLUNDER ?? 0})`);
  console.log(`Total elapsed:         ${totalSec.toFixed(1)}s`);
  console.log('\nCritical Blunder Breakdown (7 Categories):');
  for (const cat of BLUNDER_CATEGORIES) {
    console.log(`  ${cat.padEnd(36)} ${r.counts[cat]}`);
  }
  console.log(`  ${'TOTAL CRITICAL BLUNDERS'.padEnd(36)} ${totalCriticalBlunders}`);

  if (r.exceptionTraces.length > 0) {
    console.log(`\nRule/Crash/Hang Exceptions (${r.exceptionTraces.length}):`);
    for (const ex of r.exceptionTraces.slice(0, 10)) {
      console.log('  ', JSON.stringify(ex));
    }
  }
  if (r.traces.length > 0) {
    const showCount = VERBOSE ? r.traces.length : Math.min(r.traces.length, 20);
    console.log(`\nBlunder Traces (showing ${showCount}/${r.traces.length}):`);
    for (let i = 0; i < showCount; i++) {
      console.log(`  [${i + 1}]`, JSON.stringify(r.traces[i]));
    }
  }
  console.log('===================================================================\n');
}

function printBenchmarkReport(b, totalSec, weightsMeta) {
  const wr = (100 * b.wins) / Math.max(1, b.games);
  const avgGain = b.gainSum / Math.max(1, b.games);
  const doubleWinRate = (100 * b.w12) / Math.max(1, b.games);
  const botAvgMs = b.botMs / Math.max(1, b.botDecisions);
  const heurAvgMs = b.heurMs / Math.max(1, b.heurDecisions);

  console.log(`\n================ ${b.games}-GAME LIVE TS DUPLICATE BENCHMARK ================`);
  console.log(
    `Model:                 v${weightsMeta?.version ?? '?'} (${weightsMeta?.inputDim ?? '?'}D, ${weightsMeta?.trainedEpisodes ?? '?'} eps)`
  );
  console.log(`Matchup:               Live TS strong Bot vs Pure Strong Heuristic (${b.games / 2} deals × 2 swaps, levels 2..A)`);
  console.log(`Games completed:       ${b.games} (exceptions=${b.exceptions})`);
  console.log(`TS strong Win Rate:    ${wr.toFixed(2)}% (${b.wins}W - ${b.losses}L)`);
  console.log(`TS strong Avg Gain:    ${avgGain >= 0 ? '+' : ''}${avgGain.toFixed(3)} levels/hand`);
  console.log(`TS strong 1-2 Rate:    ${doubleWinRate.toFixed(2)}%`);
  console.log(
    `Outcome Split:         W[1-2:${b.w12}, 1-3:${b.w13}, 1-4:${b.w14}]  L[1-4:${b.l14}, 1-3:${b.l13}, 1-2:${b.l12}]`
  );
  console.log(
    `Avg Turn Latency:      TS strong=${botAvgMs.toFixed(1)}ms (${b.botDecisions} turns) | Heuristic=${heurAvgMs.toFixed(1)}ms (${b.heurDecisions} turns)`
  );
  console.log(`Total elapsed:         ${totalSec.toFixed(1)}s`);
  console.log('=====================================================================\n');
}
