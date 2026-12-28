import React, { useEffect, useState } from 'react';
import { Award, BookOpen, Cpu, ExternalLink, PlayCircle, ShieldCheck, TrendingUp } from 'lucide-react';
import { LevelRank } from '@shared/types';
import { formatRank, rankFromLevelOrder } from '@shared/rules';
import {
  ClientModelInfo,
  EXPLAINER_VIDEO_URL,
  fetchClientModelInfo,
  getCachedModelInfo,
  getModelDisplayName,
  getModelMajorVersion,
  getShortArchTag,
} from '../lib/staticEngine';

const LEVELS: LevelRank[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

const BOMB_LADDER = [
  { tier: 9, name: 'Four-Joker Bomb', example: 'RJ RJ BJ BJ', note: 'Ultimate unbeatable bomb' },
  { tier: 8, name: 'Decuple (10-of-a-kind)', example: '8 copies + 2 Wild ♥', note: 'Requires both Heart wild cards' },
  { tier: 7, name: 'Nonuple (9-of-a-kind)', example: '7–8 copies + Wild(s)', note: 'Requires at least 1 wild card' },
  { tier: 6, name: 'Octuple (8-of-a-kind)', example: 'e.g. eight Aces', note: 'Ranked in level order' },
  { tier: 5, name: 'Septuple (7-of-a-kind)', example: 'e.g. seven Kings', note: 'Ranked in level order' },
  { tier: 4, name: 'Sextuple (6-of-a-kind)', example: 'e.g. six 2s', note: 'Beats ALL Straight Flushes!' },
  { tier: 3, name: 'Straight Flush (5 same suit)', example: 'A-2-3-4-5 to 10-J-Q-K-A', note: 'Beats ALL Quintuples; ranked by natural top card' },
  { tier: 2, name: 'Quintuple (5-of-a-kind)', example: 'e.g. five Queens', note: 'Ranked in level order' },
  { tier: 1, name: 'Quadruple (4-of-a-kind)', example: 'e.g. four 3s to four Levels', note: 'Lowest bomb; beats all ordinary plays' },
];

export const RulesAndModelLab: React.FC = () => {
  const [previewLevel, setPreviewLevel] = useState<LevelRank>(8);
  const [modelInfo, setModelInfo] = useState<ClientModelInfo | null>(() => getCachedModelInfo());

  useEffect(() => {
    let active = true;
    fetchClientModelInfo().then((data) => {
      if (active && data) setModelInfo(data);
    });
    return () => {
      active = false;
    };
  }, []);

  const orderedRanks = Array.from({ length: 15 }, (_, i) => rankFromLevelOrder(16 - i, previewLevel));
  const modelName = modelInfo ? getModelDisplayName(modelInfo) : 'DanZero';
  const modelMajor = getModelMajorVersion(modelInfo);
  const archTag = getShortArchTag(modelInfo);

  // Derive Master gate and Raw-Net vs prior-generation metrics dynamically for v4/v5/v6
  const bench = modelInfo?.benchmark;
  const masterGate = bench
    ? typeof bench.winRateVsV5Master === 'number'
      ? {
          opponent: 'Frozen v5 Master',
          wr: bench.winRateVsV5Master,
          games: bench.gamesVsV5Master ?? bench.gamesVsMaster ?? 100000,
          elo: bench.eloGainVsV5Master ?? bench.eloGainVsMaster,
          avgGain: bench.avgLevelGainVsV5Master ?? bench.avgLevelGainVsMaster,
        }
      : typeof bench.winRateVsMaster === 'number'
      ? {
          opponent: modelMajor >= 6 ? 'Frozen v5 Master' : 'Frozen v4 Master',
          wr: bench.winRateVsMaster,
          games: bench.gamesVsMaster ?? 100000,
          elo: bench.eloGainVsMaster,
          avgGain: bench.avgLevelGainVsMaster,
        }
      : null
    : null;

  const rawPriorGen = bench
    ? typeof bench.winRateVsV5 === 'number'
      ? {
          label: `Raw Net vs Frozen v5${bench.gamesVsV5 ? ` (${bench.gamesVsV5.toLocaleString()}g)` : ''}`,
          wr: bench.winRateVsV5,
          avgGain: bench.avgLevelGainVsV5,
        }
      : typeof bench.winRateVsV4 === 'number'
      ? {
          label: `Raw Net vs Frozen v4${bench.gamesVsV4 ? ` (${bench.gamesVsV4.toLocaleString()}g)` : ' (1,000g)'}`,
          wr: bench.winRateVsV4,
          avgGain: bench.avgLevelGainVsV4,
        }
      : typeof bench.winRateVsV3 === 'number'
      ? {
          label: 'Raw Net vs Frozen v3',
          wr: bench.winRateVsV3,
          avgGain: bench.avgLevelGainVsV3,
        }
      : null
    : null;

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Section 0: 3Blue1Brown-Style Visual Explainer Video */}
      <div className="rounded-2xl border border-amber-400/35 bg-jade-900/75 p-6 shadow-2xl space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-xs font-bold uppercase tracking-widest text-amber-300 flex items-center gap-1.5">
              <PlayCircle className="w-4 h-4" />
              3D Visual Explainer (Three.js · 1080p · 1:54 Narrated)
            </div>
            <h2 className="font-display text-2xl font-bold text-amber-100 mt-0.5">
              Inside a Guan Dan AI
            </h2>
            <p className="text-xs text-stone-300 mt-1">
              A 1:54 3Blue1Brown-style 3D Three.js explainer covering the 128D level-invariant state-action vector, the 166,407-parameter DanZero-v4 Residual MLP (128D → 256H), 4-way CRN counterfactual self-play across 105,500 hands, 2v2 duplicate benchmarks, and Bayesian belief CRN + exact PIMC &alpha;&ndash;&beta; endgame search.
            </p>
          </div>
          <a
            href={EXPLAINER_VIDEO_URL}
            download="GuanDan_AI_3Blue1Brown_Episode.mp4"
            className="px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-xs font-semibold text-amber-200 transition"
          >
            Download MP4
          </a>
        </div>
        <div className="rounded-xl overflow-hidden border border-white/15 bg-black shadow-2xl">
          <video
            controls
            preload="metadata"
            className="w-full aspect-video"
            src={EXPLAINER_VIDEO_URL}
          />
        </div>
      </div>

      {/* Section 1: PyTorch RL Model Telemetry */}
      <div className="rounded-2xl border border-cyan-400/35 bg-jade-900/75 p-6 shadow-2xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-xs font-bold uppercase tracking-widest text-cyan-300 flex items-center gap-1.5">
              <Cpu className="w-4 h-4" />
              Trained Machine Learning Engine
            </div>
            <h2 className="font-display text-2xl font-bold text-amber-100 mt-0.5">
              {modelName} PyTorch RL Model Lab
            </h2>
            <p className="text-xs text-stone-300 mt-1">
              {modelInfo ? (
                <>
                  Live weights: <strong className="text-cyan-200">{modelInfo.architecture}</strong>.
                  Trained via Large-Scale PyTorch CTDE Self-Play League Deep Reinforcement Learning (
                  {modelInfo.inputDim}D level-invariant state-action features, PerfectDou 4-hand
                  Oracle Critic, counterfactual action-contrast &amp; Win-First payoff shaping)
                  paired with Bayesian belief sampling, calibrated tactical invariants &amp; an
                  exact Win-First PIMC &alpha;&ndash;&beta; endgame solver.
                </>
              ) : (
                'Loading live PyTorch RL model metadata...'
              )}
            </p>
          </div>
          {modelInfo && (
            <span className="px-3 py-1 rounded-full bg-cyan-500/15 border border-cyan-400/35 font-mono text-xs text-cyan-200">
              v{modelInfo.version} · {modelInfo.inputDim}D → {modelInfo.hiddenDim}H {archTag}
            </span>
          )}
        </div>

        {modelInfo && bench ? (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="rounded-xl bg-jade-950/75 border border-white/10 p-4">
                <div className="text-2xl font-mono font-extrabold text-emerald-300">
                  {(bench.winRateVsGreedy * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-stone-300 mt-0.5">Win Rate vs Greedy AI</div>
                <div className="text-[10px] text-stone-400">
                  {(bench.gamesVsGreedy ?? 400).toLocaleString()} duplicate games
                  {typeof bench.avgLevelGainVsGreedy === 'number'
                    ? ` · ${bench.avgLevelGainVsGreedy >= 0 ? '+' : ''}${bench.avgLevelGainVsGreedy.toFixed(2)} lv`
                    : ''}
                </div>
              </div>
              <div className="rounded-xl bg-jade-950/75 border border-white/10 p-4">
                <div className="text-2xl font-mono font-extrabold text-amber-300">
                  {(bench.winRateVsHeuristic * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-stone-300 mt-0.5">Win Rate vs Heuristic AI</div>
                <div className="text-[10px] text-stone-400">
                  {bench.gamesPlayed.toLocaleString()} duplicate games · Avg Gain:{' '}
                  {bench.avgLevelGainVsHeuristic >= 0 ? '+' : ''}
                  {bench.avgLevelGainVsHeuristic.toFixed(2)} lv
                </div>
              </div>
              <div className="rounded-xl bg-jade-950/75 border border-white/10 p-4">
                <div className="text-2xl font-mono font-extrabold text-cyan-300">
                  {modelInfo.trainedEpisodes.toLocaleString()}
                </div>
                <div className="text-xs text-stone-300 mt-0.5">Self-Play Hands</div>
                <div className="text-[10px] text-stone-400">
                  {modelInfo.trainingSamples.toLocaleString()} action evaluations
                </div>
              </div>
              <div className="rounded-xl bg-jade-950/75 border border-white/10 p-4">
                <div className="text-2xl font-mono font-extrabold text-purple-300">
                  {(bench.doubleWinRateVsHeuristic * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-stone-300 mt-0.5">1-2 Double Win Rate</div>
                <div className="text-[10px] text-stone-400">
                  vs Strong Heuristic ({bench.gamesPlayed.toLocaleString()}g)
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
              {masterGate && (
                <div className="rounded-xl bg-jade-950/60 border border-emerald-400/30 px-3.5 py-2.5 flex items-center justify-between gap-2">
                  <span className="text-stone-300">
                    vs {masterGate.opponent} ({Math.round(masterGate.games / 1000)}k dup)
                  </span>
                  <span className="font-mono font-bold text-emerald-300">
                    {(masterGate.wr * 100).toFixed(2)}% WR
                    {typeof masterGate.elo === 'number'
                      ? ` (${masterGate.elo >= 0 ? '+' : ''}${masterGate.elo.toFixed(1)} Elo)`
                      : typeof masterGate.avgGain === 'number'
                      ? ` (${masterGate.avgGain >= 0 ? '+' : ''}${masterGate.avgGain.toFixed(2)} lv)`
                      : ''}
                  </span>
                </div>
              )}
              {rawPriorGen && (
                <div className="rounded-xl bg-jade-950/60 border border-white/10 px-3.5 py-2.5 flex items-center justify-between gap-2">
                  <span className="text-stone-300">{rawPriorGen.label}</span>
                  <span className="font-mono font-bold text-cyan-300">
                    {(rawPriorGen.wr * 100).toFixed(1)}% WR
                    {typeof rawPriorGen.avgGain === 'number'
                      ? ` (${rawPriorGen.avgGain >= 0 ? '+' : ''}${rawPriorGen.avgGain.toFixed(2)} lv)`
                      : ''}
                  </span>
                </div>
              )}
              <div className="rounded-xl bg-jade-950/60 border border-white/10 px-3.5 py-2.5 flex items-center justify-between gap-2">
                <span className="text-stone-300">
                  {(bench.auditGames ?? 500).toLocaleString()}-Game Blunder Audit
                </span>
                <span className="font-mono font-bold text-amber-300">
                  {bench.auditBlunders ?? 0} Blunders ·{' '}
                  {typeof bench.avgComputeMs === 'number'
                    ? `${bench.avgComputeMs.toFixed(1)}ms`
                    : `${modelInfo.inputDim}D→${modelInfo.hiddenDim}H`}
                </span>
              </div>
            </div>

            {/* Training Progression Table / Visual Bars */}
            {modelInfo.trainingHistory.length > 0 && (() => {
              const hist = modelInfo.trainingHistory;
              const displayHistory =
                hist.length <= 6
                  ? hist
                  : Array.from({ length: 6 }, (_, idx) =>
                      hist[Math.round((idx * (hist.length - 1)) / 5)]
                    );
              return (
                <div className="rounded-xl bg-jade-950/70 border border-white/10 p-4 space-y-3">
                  <div className="text-xs font-bold uppercase tracking-wider text-stone-300 flex items-center gap-1.5">
                    <TrendingUp className="w-4 h-4 text-emerald-400" />
                    Self-Play Training Progression
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-2.5">
                    {displayHistory.map((pt, i) => {
                      const stageLabel =
                        i === 0 && pt.episode <= 25000
                          ? 'WarmStart'
                          : i === displayHistory.length - 1
                          ? 'Final'
                          : `Stage ${i + 1}`;
                      return (
                        <div
                          key={`${pt.episode}-${i}`}
                          className="rounded-lg bg-white/5 border border-white/10 p-3 text-xs space-y-1"
                        >
                          <div className="flex justify-between font-mono text-[11px] text-stone-400">
                            <span>{stageLabel}</span>
                            <span>{pt.episode.toLocaleString()} ep</span>
                          </div>
                          <div className="font-mono text-base font-bold text-amber-300">
                            {(pt.winRateVsHeuristic * 100).toFixed(1)}% WR
                          </div>
                          <div className="w-full h-1.5 rounded-full bg-stone-800 overflow-hidden">
                            <div
                              style={{ width: `${Math.min(100, pt.winRateVsHeuristic * 100)}%` }}
                              className="h-full bg-gradient-to-r from-emerald-500 to-amber-400"
                            />
                          </div>
                          <div className="text-[10px] font-mono text-stone-400">
                            Gain: {pt.avgLevelGainVsHeuristic >= 0 ? '+' : ''}
                            {pt.avgLevelGainVsHeuristic.toFixed(2)} · Loss: {pt.valueLoss.toFixed(2)}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })()}
          </>
        ) : (
          <div className="text-xs text-stone-400">Loading trained model telemetry...</div>
        )}
      </div>

      {/* Section 2: Official Pagat.com Rules Reference */}
      <div className="rounded-2xl border gold-border bg-jade-900/70 p-6 shadow-xl space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-amber-300/15 pb-4">
          <div>
            <div className="text-xs font-bold uppercase tracking-widest text-amber-300 flex items-center gap-1.5">
              <BookOpen className="w-4 h-4" />
              Official Rules Reference
            </div>
            <h2 className="font-display text-2xl font-bold text-amber-100 mt-0.5">
              Pagat.com Guan Dan Ruleset
            </h2>
          </div>
          <a
            href="https://www.pagat.com/climbing/guan_dan.html"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-amber-400/15 hover:bg-amber-400/25 border border-amber-400/40 text-xs font-bold text-amber-200 transition"
          >
            Read Source on Pagat.com <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>

        {/* Interactive Level Order Explorer */}
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-white">
              Interactive Level Order &amp; Heart Wild Card (Feng Ren Pei)
            </h3>
            <div className="flex flex-wrap gap-1">
              {LEVELS.map((lv) => (
                <button
                  key={lv}
                  onClick={() => setPreviewLevel(lv)}
                  className={`px-2 py-1 rounded text-xs font-mono font-bold transition ${
                    previewLevel === lv
                      ? 'bg-amber-400 text-jade-950'
                      : 'bg-jade-950/70 text-stone-300 hover:bg-white/10'
                  }`}
                >
                  {formatRank(lv)}
                </button>
              ))}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 p-3 rounded-xl bg-jade-950/80 border border-white/10">
            <span className="text-[11px] text-stone-400 mr-1 font-semibold">High → Low:</span>
            {orderedRanks.map((r, i) => (
              <React.Fragment key={r}>
                <span
                  className={`px-2 py-1 rounded font-mono text-xs font-bold ${
                    r === 16
                      ? 'bg-rose-600/30 text-rose-200 border border-rose-400/40'
                      : r === 15
                      ? 'bg-slate-600/40 text-slate-200 border border-slate-400/40'
                      : r === previewLevel
                      ? 'bg-amber-400 text-jade-950 shadow'
                      : 'bg-white/10 text-stone-200'
                  }`}
                >
                  {formatRank(r)}
                  {r === previewLevel ? ' (Wild ♥)' : ''}
                </span>
                {i < orderedRanks.length - 1 && <span className="text-stone-600 text-xs">&gt;</span>}
              </React.Fragment>
            ))}
          </div>
        </div>

        {/* 7 Ordinary Combos + 9 Bomb Tiers */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-xl bg-jade-950/70 border border-white/10 p-4 space-y-2.5">
            <h3 className="text-sm font-bold text-amber-200 flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4" />
              7 Ordinary Combinations
            </h3>
            <ul className="space-y-2 text-xs text-stone-300">
              <li>
                <strong className="text-white">1. Single:</strong> Level order. Wild ♥ equals level card.
              </li>
              <li>
                <strong className="text-white">2. Pair:</strong> Level order. BJ+BJ and RJ+RJ valid; BJ+RJ invalid; wild cannot pair with a joker.
              </li>
              <li>
                <strong className="text-white">3. Triple:</strong> Level order. No joker triple; max is triple level cards.
              </li>
              <li>
                <strong className="text-white">4. Full House:</strong> Triple + Pair, ranked <em>strictly by the triple</em> in level order.
              </li>
              <li>
                <strong className="text-white">5. Straight (5 cards):</strong> Natural order, mixed suits. A-2-3-4-5 lowest (rank 5) to 10-J-Q-K-A highest (rank A). Level cards take natural position.
              </li>
              <li>
                <strong className="text-white">6. Tube (6 cards):</strong> 3 consecutive pairs in natural order (A-A-2-2-3-3 to Q-Q-K-K-A-A).
              </li>
              <li>
                <strong className="text-white">7. Plate (6 cards):</strong> 2 consecutive triples in natural order (A-A-A-2-2-2 to K-K-K-A-A-A).
              </li>
            </ul>
          </div>

          <div className="rounded-xl bg-jade-950/70 border border-white/10 p-4 space-y-2">
            <h3 className="text-sm font-bold text-amber-200">
              9 Bomb Tiers (Highest to Lowest)
            </h3>
            <div className="space-y-1.5">
              {BOMB_LADDER.map((b) => (
                <div
                  key={b.tier}
                  className="flex items-center justify-between gap-2 text-xs py-1 border-b border-white/5 last:border-0"
                >
                  <div>
                    <span className="font-mono text-amber-400 mr-1.5">T{b.tier}</span>
                    <strong className="text-stone-100">{b.name}</strong>
                    <span className="text-stone-400 ml-1.5 hidden sm:inline">· {b.example}</span>
                  </div>
                  <span className="text-[10px] text-stone-400 text-right">{b.note}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Scoring, Level A & Tribute Summary */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5 text-xs text-stone-300">
          <div className="rounded-xl bg-jade-950/70 border border-white/10 p-4 space-y-2">
            <h3 className="text-sm font-bold text-amber-200 flex items-center gap-1.5">
              <Award className="w-4 h-4" />
              Scoring &amp; Level A Special Rules
            </h3>
            <p>
              • <strong className="text-white">Promotions:</strong> 1-2 win = <strong>+4 levels</strong>, 1-3 win = <strong>+2 levels</strong>, 1-4 win = <strong>+1 level</strong>. Winners immediately promote and become declarers.
            </p>
            <p>
              • <strong className="text-white">Winning the Match:</strong> Only declarers on Level A scoring a <strong>1-2 or 1-3 win</strong> win the game. (1-4 stays on A; opponents winning on A become declarers on A).
            </p>
            <p>
              • <strong className="text-white">3-Attempt Demotion:</strong> Failing to win as declarers on Level A three times (not necessarily consecutive) demotes that team back to <strong>Level 2</strong>.
            </p>
            <p>
              • <strong className="text-white">All-Aces Finish Demotion:</strong> Losing as declarers on Level A when the 1st-place opponent&rsquo;s final play consists entirely of Aces demotes declarers back to <strong>Level 2</strong>.
            </p>
          </div>

          <div className="rounded-xl bg-jade-950/70 border border-white/10 p-4 space-y-2">
            <h3 className="text-sm font-bold text-amber-200">
              Tribute, Anti-Tribute &amp; Opening Lead
            </h3>
            <p>
              • <strong className="text-white">After 1-2 Win:</strong> Both losers pay their highest non-wild card face up. 1st place gets the higher card, 2nd gets the lower (equal ranks → winners choose). Each returns any different unwanted card face up. Payer of higher tribute leads.
            </p>
            <p>
              • <strong className="text-white">After 1-3 or 1-4 Win:</strong> 4th place pays their highest non-wild card to 1st place (even in 1-4 when 4th is partner!). 1st returns a different card, and 4th place leads trick 1.
            </p>
            <p>
              • <strong className="text-white">Anti-Tribute (Kang Gong):</strong> Cancelled if liable loser(s) hold both Red Jokers (1 each or 2 in one hand for 1-2; 2 in 4th place&rsquo;s hand for 1-3/1-4). 1st place finisher leads trick 1.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
