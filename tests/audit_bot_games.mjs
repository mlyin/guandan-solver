#!/usr/bin/env node
/**
 * Automated 100-Game Pagat Guan Dan Bot-vs-Bot Blunder Auditor (DanZero-v3 QA)
 *
 * Simulates full 4-player Pagat Guan Dan hands using `strong` and `master` bots
 * across multiple levels (Lv 2, Lv 5, Lv 8, Lv J, Lv A) and inspects EVERY SINGLE
 * bot decision against 6 critical tactical blunder detectors (+ tribute return checks).
 *
 * Runs deterministically across parallel worker processes (sharded in 4-game blocks)
 * so 100 full games complete quickly on multi-core CPUs with bit-identical seeds.
 *
 * Usage:
 *   node tests/audit_bot_games.mjs [--games=100] [--seed=2026] [--mode=mixed|strong|master] [--workers=8] [--verbose]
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

const NUM_GAMES = Math.max(1, parseInt(getArg('games', '100'), 10));
const BASE_SEED = parseInt(getArg('seed', '2026'), 10);
const MODE = getArg('mode', 'mixed'); // 'mixed' | 'strong' | 'master'
const VERBOSE = args.includes('--verbose');
const WORKER_SPEC = getArg('worker', ''); // internal: "<workerIdx>/<totalWorkers>"
const DEFAULT_WORKERS = Math.min(10, Math.max(1, os.cpus().length - 2));
const REQUESTED_WORKERS = Math.max(1, parseInt(getArg('workers', String(DEFAULT_WORKERS)), 10));

const BLUNDER_CATEGORIES = [
  'LOW_PAIR_INTO_2CARD_RIGHT_OPP',
  'LOW_SINGLE_INTO_1CARD_RIGHT_OPP',
  'BOMBING_PARTNER_NON_WINNING',
  'TRICK1_BOMB_LEAD',
  'PASS_AGAINST_LOW_CARD_OPP',
  'BREAK_SF_EARLY_LEAD',
];

const weightsPath = path.join(ROOT, 'shared/ml/weights.json');

// ============================================================================
// COORDINATOR PROCESS: fan out 4-game blocks across workers for fast 100-game audits
// ============================================================================
if (!WORKER_SPEC && REQUESTED_WORKERS > 1 && NUM_GAMES >= 12) {
  const weightsMeta = JSON.parse(fs.readFileSync(weightsPath, 'utf-8'));
  const numBlocks = Math.ceil(NUM_GAMES / 4);
  const actualWorkers = Math.min(REQUESTED_WORKERS, numBlocks);
  const tStart = performance.now();

  console.log(
    `[Audit] Starting ${NUM_GAMES}-game Pagat Guan Dan Bot-vs-Bot Audit (mode=${MODE}, seed=${BASE_SEED}, workers=${actualWorkers}, model=${weightsMeta.version ?? 'v2'} ${weightsMeta.inputDim}D)`
  );

  const workerPromises = [];
  let completedHands = 0;
  let runningDecisions = 0;
  let runningBlunders = 0;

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
            if (completedHands % 10 === 0 || completedHands === NUM_GAMES) {
              const sec = ((performance.now() - tStart) / 1000).toFixed(1);
              console.log(
                `  ... ${completedHands}/${NUM_GAMES} hands done (${runningDecisions} decisions, ${runningBlunders} critical blunders, ${sec}s)`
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
    totalTributeReturns: 0,
    tributeReturnBlunders: 0,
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
    agg.totalTributeReturns += r.totalTributeReturns;
    agg.tributeReturnBlunders += r.tributeReturnBlunders;
    for (const k of BLUNDER_CATEGORIES) agg.counts[k] += r.counts[k] ?? 0;
    agg.traces.push(...r.traces);
  }
  agg.traces.sort((a, b) => (a.gameIdx ?? 0) - (b.gameIdx ?? 0) || (a.trickNumber ?? 0) - (b.trickNumber ?? 0));

  const totalSec = (performance.now() - tStart) / 1000;
  const totalCriticalBlunders = BLUNDER_CATEGORIES.reduce((a, k) => a + agg.counts[k], 0);

  printReport(agg, totalCriticalBlunders, totalSec);
  process.exit(totalCriticalBlunders === 0 && agg.tributeReturnBlunders === 0 ? 0 : 1);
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
const { generateLegalMoves } = await import('../shared/combinations.ts');
const { partitionHand } = await import('../shared/partition.ts');
const {
  formatCard,
  getLegalReturnTributeCards,
  getLegalTributeCards,
  isJoker,
  isWildCard,
  nextSeatCCW,
  partnerSeat,
  SEAT_NAMES,
  seatTeam,
} = await import('../shared/rules.ts');
const { PAGAT_MAIN_RULES } = await import('../shared/types.ts');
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

const isChildWorker = Boolean(WORKER_SPEC);
let workerIdx = 0;
let totalWorkers = 1;
if (isChildWorker) {
  const [wStr, nStr] = WORKER_SPEC.split('/');
  workerIdx = parseInt(wStr, 10);
  totalWorkers = parseInt(nStr, 10);
}

const stats = {
  completedHands: 0,
  totalDecisions: 0,
  strongDecisions: 0,
  masterDecisions: 0,
  strongMs: 0,
  masterMs: 0,
  totalTributeReturns: 0,
  tributeReturnBlunders: 0,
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
          stats.tributeReturnBlunders++;
          stats.traces.push({
            category: 'TRIBUTE_RETURN_BLUNDER',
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

  // 1. Leading low pair into 2-card rightOpp when non-pair legal lead exists
  if (
    isLeading &&
    rightOppCnt === 2 &&
    move !== null &&
    move.type === 'PAIR' &&
    move.bombTier === 0 &&
    move.primaryRank <= 11 &&
    move.cards.length < hand.length
  ) {
    const nonPairAlts = legal.filter((m) => m.type !== 'PAIR' && m.bombTier === 0);
    if (nonPairAlts.length > 0) {
      recordBlunder(
        'LOW_PAIR_INTO_2CARD_RIGHT_OPP',
        makeDetail({ sampleAlts: nonPairAlts.slice(0, 5).map((m) => m.label) })
      );
    }
  }

  // 2. Leading low single into 1-card rightOpp when multi-card lead (or high stopper) exists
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
      recordBlunder(
        'LOW_SINGLE_INTO_1CARD_RIGHT_OPP',
        makeDetail({
          reason: multiAlts.length > 0 ? 'had_multi_card_lead' : 'had_high_stopper',
          sampleAlts: (multiAlts.length > 0 ? multiAlts : highStoppers)
            .slice(0, 5)
            .map((m) => m.label),
        })
      );
    }
  }

  // 3. Bombing partner when not winning immediately
  if (lastByPartner && move !== null && move.bombTier > 0 && move.cards.length < hand.length) {
    recordBlunder('BOMBING_PARTNER_NON_WINNING', makeDetail());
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

  // 6. Actually breaking/downgrading a Straight Flush on early fresh lead when clean shed exists
  //    Zero-false-positive check: `move` must consume a card from the SF AND eliminate SF playability
  //    from the remaining hand without upgrading to a higher bomb tier (>= 4).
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
          // Verify a clean non-bomb alternative exists that preserves the SF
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

const LEVELS = [2, 5, 8, 11, 14];
const tStart = performance.now();

if (!isChildWorker) {
  console.log(
    `[Audit] Starting ${NUM_GAMES}-game Pagat Guan Dan Bot-vs-Bot Audit (mode=${MODE}, seed=${BASE_SEED}, workers=1, model=${weights.version ?? 'v2'} ${weights.inputDim}D)`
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
    let state;

    if (g % 4 === 3 && prevMatchState && prevMatchState.matchWinner === null) {
      state = dealNextHand(prevMatchState, rng);
      state = resolveTributePhase(state, g);
    } else {
      state = createMatch(PAGAT_MAIN_RULES, rng, `audit_${g}`);
      const targetLevel = LEVELS[g % LEVELS.length];
      if (targetLevel !== 2) {
        state = {
          ...state,
          teamLevels: [targetLevel, targetLevel],
          currentLevel: targetLevel,
          declarers: g % 2,
        };
      }
    }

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
      } else {
        stats.strongDecisions++;
        stats.strongMs += dt;
      }

      auditDecision(state, seat, diff, move, g);
      state = applyPlay(state, seat, move);
    }

    if (state.phase !== 'HAND_OVER' && state.phase !== 'MATCH_OVER') {
      throw new Error(`Game ${g} failed to terminate (phase=${state.phase}, steps=${safetySteps})`);
    }
    stats.completedHands++;
    prevMatchState = state;

    const blundersNow = BLUNDER_CATEGORIES.reduce((a, k) => a + stats.counts[k], 0);
    if (isChildWorker && process.send) {
      process.send({
        type: 'progress',
        handsDelta: 1,
        decisionsDelta: stats.totalDecisions - decisionsBefore,
        blundersDelta: blundersNow - blundersBefore,
      });
    } else if (!isChildWorker && (stats.completedHands % 10 === 0 || stats.completedHands === NUM_GAMES)) {
      const sec = ((performance.now() - tStart) / 1000).toFixed(1);
      console.log(
        `  ... ${stats.completedHands}/${NUM_GAMES} hands done (${stats.totalDecisions} decisions, ${blundersNow} critical blunders, ${sec}s)`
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
  printReport(stats, totalCriticalBlunders, totalSec);
  process.exit(totalCriticalBlunders === 0 && stats.tributeReturnBlunders === 0 ? 0 : 1);
}

function printReport(r, totalCriticalBlunders, totalSec) {
  console.log('\n================ 100-GAME BOT AUDIT REPORT ================');
  console.log(`Hands completed:       ${r.completedHands}/${NUM_GAMES}`);
  console.log(
    `Total decisions:       ${r.totalDecisions} (strong=${r.strongDecisions} avg=${(
      r.strongMs / Math.max(1, r.strongDecisions)
    ).toFixed(1)}ms, master=${r.masterDecisions} avg=${(
      r.masterMs / Math.max(1, r.masterDecisions)
    ).toFixed(1)}ms)`
  );
  console.log(`Tribute returns:       ${r.totalTributeReturns} (blunders=${r.tributeReturnBlunders})`);
  console.log(`Total elapsed:         ${totalSec.toFixed(1)}s`);
  console.log('\nCritical Blunder Breakdown:');
  for (const cat of BLUNDER_CATEGORIES) {
    console.log(`  ${cat.padEnd(36)} ${r.counts[cat]}`);
  }
  console.log(`  ${'TOTAL CRITICAL BLUNDERS'.padEnd(36)} ${totalCriticalBlunders}`);

  if (r.traces.length > 0) {
    const showCount = VERBOSE ? r.traces.length : Math.min(r.traces.length, 20);
    console.log(`\nBlunder Traces (showing ${showCount}/${r.traces.length}):`);
    for (let i = 0; i < showCount; i++) {
      console.log(`  [${i + 1}]`, JSON.stringify(r.traces[i]));
    }
  }
  console.log('===========================================================\n');
}
