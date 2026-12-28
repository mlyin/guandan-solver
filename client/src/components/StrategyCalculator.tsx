import React, { useMemo, useState } from 'react';
import {
  Award,
  Brain,
  Calculator,
  CheckCircle2,
  Dices,
  Eye,
  Layers,
  Play,
  RotateCcw,
  Target,
  Trash2,
} from 'lucide-react';
import {
  Card,
  CardRank,
  Combo,
  ComboType,
  LevelRank,
  PAGAT_MAIN_RULES,
  PlayRecord,
  Seat,
  SolverResponse,
  Suit,
  TributeReturnRecommendation,
} from '@shared/types';
import {
  createDeck,
  formatCard,
  formatRank,
  isWildCard,
  levelOrderValue,
  parseCardTokens,
  RANK_NAMES,
  shuffleCards,
  sortHand,
  SUIT_SYMBOLS,
  SUITS,
} from '@shared/rules';
import { BOMB_TIER, canBeat, classifyCards } from '@shared/combinations';
import { computeUnseenSummary } from '@shared/ml/solver';
import { PlayingCard } from './PlayingCard';
import {
  ClientModelInfo,
  fetchClientModelInfo,
  getCachedModelInfo,
  getModelDisplayName,
  getModelVersionBadge,
  getShortArchTag,
  IS_STATIC_DEMO,
  solvePositionLocal,
  solveTributeLocal,
} from '../lib/staticEngine';
import {
  CoachMetricsTooltip,
  ModelVersionPill,
  PostMoveRestructurePreview,
} from './CoachUiParts';

interface StrategyCalculatorProps {
  importedContext?: {
    hand: Card[];
    level: LevelRank;
    seat: Seat;
    handCounts: [number, number, number, number];
    lastCombo: Combo | null;
    lastComboSeat: Seat | null;
    playedCards: Card[];
    finishOrder: Seat[];
    history?: PlayRecord[];
  } | null;
  onClearImport?: () => void;
}

const LEVELS: LevelRank[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
const RANKS_STD: CardRank[] = [14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2];

const TARGET_TYPES: { type: ComboType; label: string }[] = [
  { type: 'SINGLE', label: 'Single' },
  { type: 'PAIR', label: 'Pair' },
  { type: 'TRIPLE', label: 'Triple' },
  { type: 'FULL_HOUSE', label: 'Full House' },
  { type: 'STRAIGHT', label: 'Straight (5)' },
  { type: 'TUBE', label: 'Tube (3 Pairs)' },
  { type: 'PLATE', label: 'Plate (2 Triples)' },
  { type: 'BOMB_4', label: '4-Bomb' },
  { type: 'BOMB_5', label: '5-Bomb' },
  { type: 'STRAIGHT_FLUSH', label: 'Straight Flush' },
  { type: 'BOMB_6', label: '6-Bomb' },
  { type: 'BOMB_7', label: '7-Bomb' },
  { type: 'BOMB_8', label: '8-Bomb' },
];

interface PuzzlePreset {
  id: string;
  title: string;
  subtitle: string;
  level: LevelRank;
  cards: string;
  played?: string;
  isLeading: boolean;
  targetType?: ComboType;
  targetRank?: CardRank;
  targetBy?: 'left' | 'right' | 'partner';
  partnerCnt: number;
  rightOppCnt: number;
  leftOppCnt: number;
}

const PAGAT_PUZZLES: PuzzlePreset[] = [
  {
    id: 'wild_fork',
    title: 'Pagat Wildcard Fork',
    subtitle: '4♥ 4♥ 8-8-9-9: Tube vs Plate vs Bomb',
    level: 4,
    cards: 'RJ 4H 4H 8S 8C 9D 9S KS KC AD AS 5C 6D 7S',
    played: 'RJ BJ 4S 4C AH AC KH KD',
    isLeading: true,
    partnerCnt: 11,
    rightOppCnt: 10,
    leftOppCnt: 12,
  },
  {
    id: 'feed_partner',
    title: '1-2 Partner Feed',
    subtitle: 'Partner has 2 cards left — feed or race?',
    level: 7,
    cards: 'BJ 7S AS KD QH JS 10D 9C 6S 6C 3D 3H',
    played: 'RJ RJ BJ 7H 7C 7D AH AC AD',
    isLeading: true,
    partnerCnt: 2,
    rightOppCnt: 7,
    leftOppCnt: 8,
  },
  {
    id: 'bomb_defense',
    title: 'Endgame Bomb Defense',
    subtitle: 'Opp (3 cards) plays Pair AA — drop SF or 4-Bomb?',
    level: 10,
    cards: '10H 5S 6S 7S 8S 9S JD JC JH JS 4C 4D',
    played: 'RJ BJ 10S 10C AS AD KS KD QS QD',
    isLeading: false,
    targetType: 'PAIR',
    targetRank: 14,
    targetBy: 'right',
    partnerCnt: 9,
    rightOppCnt: 3,
    leftOppCnt: 8,
  },
  {
    id: 'level_a',
    title: 'Level A Championship',
    subtitle: 'High-stakes Ace level with 2 wild A♥',
    level: 14,
    cards: 'RJ BJ AH AH KS KC KD QS QC JS JC 9S 9D 8H 8C 5S 4D 3C',
    played: 'RJ BJ AS AC AD KH QD',
    isLeading: true,
    partnerCnt: 14,
    rightOppCnt: 12,
    leftOppCnt: 15,
  },
];

export const StrategyCalculator: React.FC<StrategyCalculatorProps> = ({
  importedContext,
  onClearImport,
}) => {
  const fullDeck = useMemo(() => createDeck(), []);

  const [mode, setMode] = useState<'play' | 'tribute'>('play');
  const [deckTarget, setDeckTarget] = useState<'hand' | 'played'>('hand');
  const [handClickMode, setHandClickMode] = useState<'compare' | 'remove'>('compare');
  const [level, setLevel] = useState<LevelRank>(importedContext?.level ?? 2);
  const [hand, setHand] = useState<Card[]>(() => {
    if (importedContext?.hand?.length) {
      return sortHand(importedContext.hand, importedContext.level);
    }
    return sortHand(shuffleCards(createDeck()).slice(0, 27), 2);
  });
  const [playedCards, setPlayedCards] = useState<Card[]>(importedContext?.playedCards ?? []);
  const [history, setHistory] = useState<PlayRecord[]>(importedContext?.history ?? []);
  const [testSelectedIds, setTestSelectedIds] = useState<Set<number>>(new Set());
  const [testPass, setTestPass] = useState<boolean>(false);
  const [quickInput, setQuickInput] = useState('');

  // Board / trick state
  const [isLeading, setIsLeading] = useState<boolean>(!importedContext?.lastCombo);
  const [targetType, setTargetType] = useState<ComboType>(
    importedContext?.lastCombo?.type ?? 'SINGLE'
  );
  const [targetRank, setTargetRank] = useState<CardRank>(
    (importedContext?.lastCombo?.declaredRank as CardRank) ?? 10
  );
  const [targetBy, setTargetBy] = useState<'right' | 'partner' | 'left'>('left');

  // Seat card counts
  const [partnerCnt, setPartnerCnt] = useState<number>(
    importedContext ? importedContext.handCounts[(importedContext.seat + 2) % 4] : 27
  );
  const [rightOppCnt, setRightOppCnt] = useState<number>(
    importedContext ? importedContext.handCounts[(importedContext.seat + 1) % 4] : 27
  );
  const [leftOppCnt, setLeftOppCnt] = useState<number>(
    importedContext ? importedContext.handCounts[(importedContext.seat + 3) % 4] : 27
  );

  // Solver controls
  const [rollouts, setRollouts] = useState<number>(14);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SolverResponse | null>(null);
  const [tributeResult, setTributeResult] = useState<TributeReturnRecommendation[] | null>(null);
  const [selectedMoveIdx, setSelectedMoveIdx] = useState<number>(0);
  const [modelInfo, setModelInfo] = useState<ClientModelInfo | null>(() => getCachedModelInfo());

  React.useEffect(() => {
    let active = true;
    fetchClientModelInfo().then((info) => {
      if (active && info) setModelInfo(info);
    });
    return () => {
      active = false;
    };
  }, []);

  // Sync if user clicked "Analyze" from an active table
  React.useEffect(() => {
    if (importedContext) {
      setLevel(importedContext.level);
      setHand(sortHand(importedContext.hand, importedContext.level));
      setPlayedCards(importedContext.playedCards ?? []);
      setHistory(importedContext.history ?? []);
      setTestSelectedIds(new Set());
      setTestPass(false);
      setIsLeading(!importedContext.lastCombo);
      if (importedContext.lastCombo) {
        setTargetType(importedContext.lastCombo.type);
        setTargetRank(importedContext.lastCombo.declaredRank as CardRank);
        const rel = (importedContext.lastComboSeat! - importedContext.seat + 4) % 4;
        setTargetBy(rel === 2 ? 'partner' : rel === 1 ? 'right' : 'left');
      }
      setPartnerCnt(importedContext.handCounts[(importedContext.seat + 2) % 4]);
      setRightOppCnt(importedContext.handCounts[(importedContext.seat + 1) % 4]);
      setLeftOppCnt(importedContext.handCounts[(importedContext.seat + 3) % 4]);
      setResult(null);
      onClearImport?.();
    }
  }, [importedContext, onClearImport]);

  const sortedHand = useMemo(() => sortHand(hand, level), [hand, level]);
  const handIdSet = useMemo(() => new Set(hand.map((c) => c.id)), [hand]);
  const playedIdSet = useMemo(() => new Set(playedCards.map((c) => c.id)), [playedCards]);
  const unseenSummary = useMemo(
    () => computeUnseenSummary(hand, playedCards, level),
    [hand, playedCards, level]
  );

  const countInTarget = (rank: CardRank, suit: Suit) => {
    const arr = deckTarget === 'hand' ? hand : playedCards;
    return arr.filter((c) => c.rank === rank && c.suit === suit).length;
  };
  const countUsedTotal = (rank: CardRank, suit: Suit) =>
    hand.filter((c) => c.rank === rank && c.suit === suit).length +
    playedCards.filter((c) => c.rank === rank && c.suit === suit).length;

  const addCopy = (rank: CardRank, suit: Suit) => {
    if (deckTarget === 'hand' && hand.length >= 27) return;
    const avail = fullDeck.find(
      (c) => c.rank === rank && c.suit === suit && !handIdSet.has(c.id) && !playedIdSet.has(c.id)
    );
    if (!avail) return;
    if (deckTarget === 'hand') {
      setHand((prev) => [...prev, avail]);
    } else {
      setPlayedCards((prev) => [...prev, avail]);
    }
    setResult(null);
    setTributeResult(null);
  };

  const handleCardInHandClick = (card: Card) => {
    if (handClickMode === 'remove') {
      setHand((prev) => prev.filter((c) => c.id !== card.id));
      setTestSelectedIds((prev) => {
        const next = new Set(prev);
        next.delete(card.id);
        return next;
      });
      setResult(null);
      setTributeResult(null);
    } else {
      setTestPass(false);
      setTestSelectedIds((prev) => {
        const next = new Set(prev);
        if (next.has(card.id)) next.delete(card.id);
        else next.add(card.id);
        return next;
      });
    }
  };

  const handleDealRandom = () => {
    const dealt = sortHand(shuffleCards(createDeck()).slice(0, 27), level);
    setHand(dealt);
    setPlayedCards([]);
    setHistory([]);
    setTestSelectedIds(new Set());
    setTestPass(false);
    setIsLeading(true);
    setPartnerCnt(27);
    setRightOppCnt(27);
    setLeftOppCnt(27);
    setResult(null);
    setTributeResult(null);
  };

  const loadPuzzle = (p: PuzzlePreset) => {
    const parsedHand = parseCardTokens(p.cards);
    const used = new Set(parsedHand.map((c) => c.id));
    // Parse played cards from remaining deck without ID collision
    const playedTokens = p.played ? parseCardTokens(p.played) : [];
    const uniquePlayed: Card[] = [];
    for (const pc of playedTokens) {
      const avail = fullDeck.find((c) => c.rank === pc.rank && c.suit === pc.suit && !used.has(c.id));
      if (avail) {
        used.add(avail.id);
        uniquePlayed.push(avail);
      }
    }
    setMode('play');
    setLevel(p.level);
    setHand(sortHand(parsedHand, p.level));
    setPlayedCards(uniquePlayed);
    setHistory([]);
    setIsLeading(p.isLeading);
    if (p.targetType) setTargetType(p.targetType);
    if (p.targetRank) setTargetRank(p.targetRank);
    if (p.targetBy) setTargetBy(p.targetBy);
    setPartnerCnt(p.partnerCnt);
    setRightOppCnt(p.rightOppCnt);
    setLeftOppCnt(p.leftOppCnt);
    setTestSelectedIds(new Set());
    setTestPass(false);
    setResult(null);
    setError(null);
  };

  const handleQuickParse = () => {
    const parsed = parseCardTokens(quickInput);
    if (parsed.length === 0) {
      setError('Could not parse cards. Example: "RJ BJ 7H 7S 7C AS AD KS QS JS 10S"');
      return;
    }
    setError(null);
    setHand(sortHand(parsed.slice(0, 27), level));
    setPlayedCards([]);
    setHistory([]);
    setTestSelectedIds(new Set());
    setResult(null);
    setTributeResult(null);
  };

  const buildSyntheticTargetCombo = (): Combo | null => {
    if (isLeading) return null;
    const isSeq =
      targetType === 'STRAIGHT' ||
      targetType === 'STRAIGHT_FLUSH' ||
      targetType === 'TUBE' ||
      targetType === 'PLATE';
    const primaryRank = isSeq
      ? Math.max(
          targetType === 'PLATE' ? 2 : targetType === 'TUBE' ? 3 : 5,
          Math.min(14, targetRank)
        )
      : levelOrderValue(targetRank, level);
    return {
      type: targetType,
      cards: [],
      primaryRank,
      declaredRank: isSeq ? primaryRank : targetRank,
      bombTier: BOMB_TIER[targetType],
      wildAssignments: [],
      label: `${targetType.replace('_', ' ')} ${formatRank(isSeq ? primaryRank : targetRank)}`,
    };
  };

  // Validate user's selected test move (for "Compare My Play vs ML Optimal")
  const syntheticTarget = useMemo(
    () => buildSyntheticTargetCombo(),
    [isLeading, targetType, targetRank, level]
  );

  const userCandidateCombo = useMemo<Combo | null | undefined>(() => {
    if (testPass && !isLeading) return null;
    if (testSelectedIds.size === 0) return undefined;
    const cards = hand.filter((c) => testSelectedIds.has(c.id));
    const interps = classifyCards(cards, level, PAGAT_MAIN_RULES).filter((c) =>
      canBeat(c, syntheticTarget)
    );
    return interps[0];
  }, [testPass, isLeading, testSelectedIds, hand, level, syntheticTarget]);

  const runSolver = async () => {
    if (hand.length === 0) {
      setError('Add at least 1 card to your hand.');
      return;
    }
    setLoading(true);
    setError(null);

    try {
      if (mode === 'play') {
        const lastCombo = syntheticTarget;
        const lastComboSeat: Seat | null = isLeading
          ? null
          : targetBy === 'right'
          ? 1
          : targetBy === 'partner'
          ? 2
          : 3;

        const payload: Record<string, unknown> = {
          seat: 0,
          hand,
          level,
          handCounts: [hand.length, rightOppCnt, partnerCnt, leftOppCnt],
          lastCombo,
          lastComboSeat,
          playedCards,
          finishOrder: [],
          history,
          rules: PAGAT_MAIN_RULES,
          rollouts,
        };
        if (userCandidateCombo !== undefined) {
          payload.userCandidate = userCandidateCombo;
        }

        if (IS_STATIC_DEMO) {
          const data = await solvePositionLocal({
            seat: 0,
            hand,
            level,
            handCounts: [hand.length, rightOppCnt, partnerCnt, leftOppCnt],
            lastCombo,
            lastComboSeat,
            playedCards,
            finishOrder: [],
            history,
            rules: PAGAT_MAIN_RULES,
            rollouts,
            userCandidate: userCandidateCombo,
          });
          setResult(data);
          setSelectedMoveIdx(0);
        } else {
          const res = await fetch('/api/solve', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Solver failed');
          setResult(data);
          setSelectedMoveIdx(0);
        }
      } else {
        if (IS_STATIC_DEMO) {
          const recommendations = await solveTributeLocal({
            hand,
            receivedCardId: -1,
            level,
            rules: PAGAT_MAIN_RULES,
          });
          setTributeResult(recommendations);
        } else {
          const res = await fetch('/api/solve-tribute', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              hand,
              receivedCardId: -1,
              level,
              rules: PAGAT_MAIN_RULES,
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Tribute solver failed');
          setTributeResult(data.recommendations);
        }
      }
    } catch (err: any) {
      setError(err?.message ?? 'Request failed');
    } finally {
      setLoading(false);
    }
  };

  const activeEval = result?.topMoves[selectedMoveIdx] ?? result?.recommended ?? null;
  const activeMoveCardIds = new Set(activeEval?.combo?.cards.map((c) => c.id) ?? []);
  const liveModelName = getModelDisplayName(modelInfo, result?.modelInfo.architecture);
  const liveVersionBadge = getModelVersionBadge(modelInfo, result?.modelInfo.architecture);
  const liveArchTag = getShortArchTag(modelInfo, result?.modelInfo.architecture);
  const liveInputDim =
    modelInfo?.inputDim ??
    (() => {
      const m = result?.modelInfo.architecture?.match(/\((\d+)\s*->/);
      return m ? Number(m[1]) : 192;
    })();

  const verdictBadge = (verdict: string) => {
    switch (verdict) {
      case 'Optimal':
        return 'bg-emerald-500/20 text-emerald-200 border-emerald-400/50';
      case 'Strong':
        return 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50';
      case 'Inaccuracy':
        return 'bg-amber-500/20 text-amber-200 border-amber-400/50';
      case 'Mistake':
        return 'bg-orange-500/20 text-orange-200 border-orange-400/50';
      default:
        return 'bg-rose-500/25 text-rose-200 border-rose-400/50';
    }
  };

  return (
    <div className="max-w-7xl mx-auto space-y-4">
      {/* Header Banner */}
      <div className="rounded-2xl border gold-border bg-jade-900/70 backdrop-blur-md p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2 text-xs font-bold uppercase tracking-widest text-cyan-300">
            <Brain className="w-4 h-4 shrink-0" />
            <span>
              {liveModelName} {liveInputDim}D {liveArchTag} + Bayesian Beliefs &amp; Exact PIMC
              &alpha;&ndash;&beta; Endgame Solver
            </span>
            <ModelVersionPill
              modelInfo={modelInfo}
              fallbackArchitecture={result?.modelInfo.architecture}
            />
          </div>
          <h1 className="font-display text-2xl font-bold text-amber-100 mt-0.5">
            Guan Dan ML Strategy Calculator
          </h1>
          <p className="text-xs sm:text-sm text-stone-300/85 mt-0.5">
            Analyze any Pagat Guan Dan position, track unseen bomb threats, grade your own candidate play against ML Optimal, or solve classic tactical puzzles.
          </p>
        </div>

        <div className="flex items-center gap-2 bg-jade-950/80 p-1 rounded-xl border border-white/10">
          <button
            onClick={() => setMode('play')}
            className={[
              'px-3.5 py-2 rounded-lg text-xs font-bold transition flex items-center gap-1.5',
              mode === 'play' ? 'bg-amber-400 text-jade-950' : 'text-stone-300 hover:text-white',
            ].join(' ')}
          >
            <Calculator className="w-3.5 h-3.5" />
            Play Solver
          </button>
          <button
            onClick={() => setMode('tribute')}
            className={[
              'px-3.5 py-2 rounded-lg text-xs font-bold transition',
              mode === 'tribute' ? 'bg-amber-400 text-jade-950' : 'text-stone-300 hover:text-white',
            ].join(' ')}
          >
            Tribute Return
          </button>
        </div>
      </div>

      {/* Classic Pagat Tactical Puzzle Presets Bar */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {PAGAT_PUZZLES.map((p) => (
          <button
            key={p.id}
            onClick={() => loadPuzzle(p)}
            className="text-left rounded-xl border border-white/10 hover:border-amber-400/50 bg-jade-950/75 hover:bg-jade-900/80 p-3 transition group"
          >
            <div className="flex items-center justify-between gap-1">
              <span className="text-xs font-bold text-amber-200 group-hover:text-amber-100">
                {p.title}
              </span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white/10 text-stone-300">
                Lv.{formatRank(p.level)}
              </span>
            </div>
            <div className="text-[11px] text-stone-400 mt-1 line-clamp-1">{p.subtitle}</div>
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* LEFT COLUMN: Hand Builder + Situation Config */}
        <div className="lg:col-span-7 space-y-4">
          <div className="rounded-2xl border gold-border bg-jade-900/65 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-bold uppercase tracking-wider text-amber-300">
                1. Level ({formatRank(level)}) &amp; Wild Card ({formatRank(level)}♥)
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={handleDealRandom}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 text-white text-xs font-semibold transition"
                >
                  <Dices className="w-3.5 h-3.5" /> Random 27
                </button>
                <button
                  onClick={() => {
                    setHand([]);
                    setPlayedCards([]);
                    setHistory([]);
                    setTestSelectedIds(new Set());
                    setResult(null);
                    setTributeResult(null);
                  }}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-stone-300 text-xs transition"
                >
                  <Trash2 className="w-3.5 h-3.5" /> Clear All
                </button>
              </div>
            </div>

            {/* Level Buttons */}
            <div className="flex flex-wrap gap-1.5">
              {LEVELS.map((lv) => (
                <button
                  key={lv}
                  onClick={() => {
                    setLevel(lv);
                    setResult(null);
                  }}
                  className={[
                    'w-9 h-8 rounded-lg font-mono text-xs font-bold border transition',
                    level === lv
                      ? 'bg-amber-400 text-jade-950 border-amber-300 shadow'
                      : 'bg-jade-950/70 text-stone-300 border-white/10 hover:border-amber-400/40',
                  ].join(' ')}
                >
                  {formatRank(lv)}
                </button>
              ))}
            </div>

            {/* Hand Tray with Toggle: Select Play to Grade vs Click to Remove */}
            <div className="rounded-xl bg-jade-950/75 border border-white/10 p-3 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-stone-200">
                  Your Hand ({hand.length}/27)
                </span>
                <div className="flex items-center gap-1.5">
                  <div className="flex bg-black/30 p-0.5 rounded-lg border border-white/10 text-[11px]">
                    <button
                      onClick={() => setHandClickMode('compare')}
                      className={`px-2 py-1 rounded-md font-semibold transition ${
                        handClickMode === 'compare'
                          ? 'bg-cyan-500/30 text-cyan-200'
                          : 'text-stone-400 hover:text-white'
                      }`}
                    >
                      Test My Play
                    </button>
                    <button
                      onClick={() => setHandClickMode('remove')}
                      className={`px-2 py-1 rounded-md font-semibold transition ${
                        handClickMode === 'remove'
                          ? 'bg-rose-500/30 text-rose-200'
                          : 'text-stone-400 hover:text-white'
                      }`}
                    >
                      Remove Cards
                    </button>
                  </div>
                  {!isLeading && handClickMode === 'compare' && (
                    <button
                      onClick={() => {
                        setTestSelectedIds(new Set());
                        setTestPass((v) => !v);
                      }}
                      className={`px-2 py-1 rounded-lg text-[11px] font-bold border transition ${
                        testPass
                          ? 'bg-amber-400/25 border-amber-400 text-amber-200'
                          : 'bg-white/5 border-white/10 text-stone-300'
                      }`}
                    >
                      Grade PASS
                    </button>
                  )}
                </div>
              </div>

              {sortedHand.length === 0 ? (
                <div className="py-5 text-center text-xs text-stone-400">
                  Pick cards below, load text, or click a Pagat puzzle preset above.
                </div>
              ) : (
                <div className="flex flex-wrap gap-1.5 pt-2">
                  {sortedHand.map((card) => (
                    <PlayingCard
                      key={card.id}
                      card={card}
                      level={level}
                      size="sm"
                      selected={testSelectedIds.has(card.id)}
                      highlighted={activeMoveCardIds.has(card.id)}
                      onClick={() => handleCardInHandClick(card)}
                    />
                  ))}
                </div>
              )}

              {/* Candidate test play status line */}
              {(testSelectedIds.size > 0 || testPass) && (
                <div className="flex items-center justify-between text-[11px] pt-1 border-t border-white/10">
                  <span className="flex items-center gap-1.5 text-cyan-200 font-semibold">
                    <Target className="w-3.5 h-3.5" />
                    Comparing your move:{' '}
                    {testPass
                      ? 'PASS'
                      : userCandidateCombo
                      ? userCandidateCombo.label
                      : 'Select a valid beating combination to grade'}
                  </span>
                  <button
                    onClick={() => {
                      setTestSelectedIds(new Set());
                      setTestPass(false);
                    }}
                    className="text-stone-400 hover:text-white underline"
                  >
                    Clear selection
                  </button>
                </div>
              )}
            </div>

            {/* Quick Shorthand Parser */}
            <div className="flex gap-2">
              <input
                type="text"
                value={quickInput}
                onChange={(e) => setQuickInput(e.target.value)}
                placeholder="Quick input e.g.: RJ BJ 4H 4H 8S 8C 9D 9S AS AD"
                className="flex-1 px-3 py-2 rounded-xl bg-jade-950/90 border border-white/15 text-xs font-mono text-stone-100 focus:outline-none focus:border-amber-400"
              />
              <button
                onClick={handleQuickParse}
                className="px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/15 text-xs font-semibold text-amber-200 transition"
              >
                Load Text
              </button>
            </div>

            {/* 108-Card Interactive Deck Picker (My Hand vs Already Played!) */}
            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px]">
                  <button
                    onClick={() => setDeckTarget('hand')}
                    className={`px-2.5 py-1 rounded-lg font-bold border transition ${
                      deckTarget === 'hand'
                        ? 'bg-emerald-500/25 border-emerald-400 text-emerald-200'
                        : 'bg-white/5 border-white/10 text-stone-400'
                    }`}
                  >
                    + Add to My Hand ({hand.length})
                  </button>
                  <button
                    onClick={() => setDeckTarget('played')}
                    className={`px-2.5 py-1 rounded-lg font-bold border transition ${
                      deckTarget === 'played'
                        ? 'bg-amber-400/20 border-amber-400 text-amber-200'
                        : 'bg-white/5 border-white/10 text-stone-400'
                    }`}
                  >
                    + Mark Already Played ({playedCards.length})
                  </button>
                </div>
                {playedCards.length > 0 && (
                  <button
                    onClick={() => {
                      setPlayedCards([]);
                      setResult(null);
                    }}
                    className="text-[11px] text-stone-400 hover:text-rose-300 underline"
                  >
                    Reset played ({playedCards.length})
                  </button>
                )}
              </div>

              <div className="space-y-1 overflow-x-auto pb-1">
                <div className="flex items-center gap-1.5">
                  <span className="w-6 text-xs font-bold text-amber-300">★</span>
                  {([16, 15] as CardRank[]).map((jr) => {
                    const usedTot = countUsedTotal(jr, 'J');
                    const inTarget = countInTarget(jr, 'J');
                    return (
                      <button
                        key={jr}
                        onClick={() => addCopy(jr, 'J')}
                        disabled={usedTot >= 2 || (deckTarget === 'hand' && hand.length >= 27)}
                        className={[
                          'px-2.5 py-1 rounded-md border text-[11px] font-mono font-bold transition',
                          jr === 16
                            ? 'bg-rose-950/70 border-rose-400/40 text-rose-200 hover:bg-rose-900/70'
                            : 'bg-slate-900/80 border-slate-400/40 text-slate-200 hover:bg-slate-800',
                          usedTot >= 2 ? 'opacity-30' : '',
                        ].join(' ')}
                      >
                        {jr === 16 ? 'Red Joker' : 'Black Joker'} ({2 - usedTot} left)
                        {inTarget > 0 ? ` · ${inTarget}` : ''}
                      </button>
                    );
                  })}
                </div>

                {SUITS.map((suit) => {
                  const isRed = suit === 'H' || suit === 'D';
                  return (
                    <div key={suit} className="flex items-center gap-1">
                      <span
                        className={`w-6 text-sm font-bold ${
                          isRed ? 'text-rose-400' : 'text-stone-200'
                        }`}
                      >
                        {SUIT_SYMBOLS[suit]}
                      </span>
                      {RANKS_STD.map((r) => {
                        const usedTot = countUsedTotal(r, suit);
                        const inTarget = countInTarget(r, suit);
                        const wild = suit === 'H' && r === level;
                        return (
                          <button
                            key={r}
                            onClick={() => addCopy(r, suit)}
                            disabled={usedTot >= 2 || (deckTarget === 'hand' && hand.length >= 27)}
                            className={[
                              'w-8 h-7 rounded text-[11px] font-mono font-bold border transition relative',
                              wild
                                ? 'bg-amber-400/25 border-amber-400 text-amber-200 hover:bg-amber-400/35'
                                : inTarget > 0
                                ? deckTarget === 'hand'
                                  ? 'bg-emerald-500/25 border-emerald-400/50 text-emerald-100'
                                  : 'bg-amber-500/25 border-amber-400/50 text-amber-100'
                                : 'bg-jade-950/80 border-white/10 text-stone-300 hover:border-white/30',
                              usedTot >= 2 ? 'opacity-30' : '',
                            ].join(' ')}
                            title={`${RANK_NAMES[r]}${SUIT_SYMBOLS[suit]} (${2 - usedTot} remaining in deck)`}
                          >
                            {RANK_NAMES[r]}
                            {inTarget > 0 && (
                              <span className="absolute -top-1 -right-1 w-3.5 h-3.5 rounded-full bg-amber-400 text-[9px] text-jade-950 font-black flex items-center justify-center">
                                {inTarget}
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Live Unseen High Cards & Bomb Threats Strip */}
            <div className="rounded-xl bg-jade-950/70 border border-white/10 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="flex items-center gap-1.5 text-amber-200 font-semibold">
                <Eye className="w-3.5 h-3.5" /> Unseen High Cards:
              </span>
              <div className="flex flex-wrap items-center gap-2 font-mono">
                {unseenSummary.slice(0, 4).map((u) => (
                  <span key={u.rank} className="px-2 py-0.5 rounded bg-white/5 text-stone-200">
                    {formatRank(u.rank)}: <strong className="text-amber-300">{u.unseenCount}</strong>
                  </span>
                ))}
                <span className="text-rose-300">
                  Bomb-threat ranks (≥4 unseen):{' '}
                  <strong>{unseenSummary.filter((u) => u.bombThreat).length}</strong>
                </span>
              </div>
            </div>
          </div>

          {/* Situation & Trick Config */}
          {mode === 'play' && (
            <div className="rounded-2xl border gold-border bg-jade-900/65 p-4 space-y-4">
              <div className="text-xs font-bold uppercase tracking-wider text-amber-300">
                2. Table Situation &amp; Trick to Beat
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="flex gap-2">
                  <button
                    onClick={() => {
                      setIsLeading(true);
                      setTestPass(false);
                    }}
                    className={[
                      'flex-1 py-2 rounded-xl border text-xs font-bold transition',
                      isLeading
                        ? 'border-amber-400 bg-amber-400/15 text-amber-100'
                        : 'border-white/10 bg-jade-950/60 text-stone-400',
                    ].join(' ')}
                  >
                    Fresh Lead
                  </button>
                  <button
                    onClick={() => setIsLeading(false)}
                    className={[
                      'flex-1 py-2 rounded-xl border text-xs font-bold transition',
                      !isLeading
                        ? 'border-amber-400 bg-amber-400/15 text-amber-100'
                        : 'border-white/10 bg-jade-950/60 text-stone-400',
                    ].join(' ')}
                  >
                    Following Trick
                  </button>
                </div>

                <div className="flex items-center gap-2 bg-jade-950/60 rounded-xl border border-white/10 px-3 py-1.5">
                  <span className="text-xs text-stone-400 shrink-0">IS-MCTS Depth:</span>
                  <select
                    value={rollouts}
                    onChange={(e) => setRollouts(Number(e.target.value))}
                    className="bg-transparent text-xs font-semibold text-amber-200 focus:outline-none w-full"
                  >
                    <option value={0} className="bg-jade-950">Instant (Neural Q-Net Only)</option>
                    <option value={14} className="bg-jade-950">Balanced (14 Rollouts / Move)</option>
                    <option value={28} className="bg-jade-950">Deep Solver (28 Rollouts / Move)</option>
                  </select>
                </div>
              </div>

              {!isLeading && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 p-3 rounded-xl bg-jade-950/70 border border-white/10">
                  <div>
                    <label className="text-[11px] text-stone-400 block mb-1">Combo to Beat</label>
                    <select
                      value={targetType}
                      onChange={(e) => setTargetType(e.target.value as ComboType)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-jade-900 border border-white/15 text-xs text-white"
                    >
                      {TARGET_TYPES.map((t) => (
                        <option key={t.type} value={t.type}>
                          {t.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[11px] text-stone-400 block mb-1">Top / Primary Rank</label>
                    <select
                      value={targetRank}
                      onChange={(e) => setTargetRank(Number(e.target.value) as CardRank)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-jade-900 border border-white/15 text-xs text-white font-mono"
                    >
                      {([16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2] as CardRank[]).map(
                        (r) => (
                          <option key={r} value={r}>
                            {formatRank(r)}
                            {r === level ? ' (Level)' : ''}
                          </option>
                        )
                      )}
                    </select>
                  </div>
                  <div>
                    <label className="text-[11px] text-stone-400 block mb-1">Played By</label>
                    <select
                      value={targetBy}
                      onChange={(e) => setTargetBy(e.target.value as any)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-jade-900 border border-white/15 text-xs text-white"
                    >
                      <option value="left">Left Opponent</option>
                      <option value="right">Right Opponent</option>
                      <option value="partner">My Partner (North)</option>
                    </select>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-3 gap-3 text-xs">
                {[
                  { label: 'Partner Cards', val: partnerCnt, set: setPartnerCnt },
                  { label: 'Right Opp Cards', val: rightOppCnt, set: setRightOppCnt },
                  { label: 'Left Opp Cards', val: leftOppCnt, set: setLeftOppCnt },
                ].map((item) => (
                  <div
                    key={item.label}
                    className="rounded-xl bg-jade-950/60 border border-white/10 p-2.5"
                  >
                    <div className="flex justify-between text-stone-300 mb-1">
                      <span>{item.label}</span>
                      <span className="font-mono font-bold text-amber-300">{item.val}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={27}
                      value={item.val}
                      onChange={(e) => item.set(Number(e.target.value))}
                      className="w-full accent-amber-400"
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Compute CTA */}
          <button
            onClick={runSolver}
            disabled={loading || hand.length === 0}
            className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-amber-500 via-amber-400 to-yellow-300 hover:from-amber-400 hover:to-yellow-200 disabled:opacity-40 text-jade-950 font-extrabold text-sm shadow-xl shadow-amber-500/20 flex items-center justify-center gap-2 transition"
          >
            {loading ? (
              <>
                <RotateCcw className="w-4 h-4 animate-spin" />
                Running {liveModelName} ({liveVersionBadge}) Network, Bayesian Beliefs &amp; Exact
                PIMC &alpha;&ndash;&beta; Endgame Solver...
              </>
            ) : (
              <>
                <Play className="w-4 h-4 fill-current" />
                {mode === 'play'
                  ? userCandidateCombo !== undefined
                    ? 'Calculate Best Strategy & Grade My Play'
                    : 'Calculate Best ML Strategy'
                  : 'Calculate Optimal Tribute Return'}
              </>
            )}
          </button>

          {error && (
            <div className="rounded-xl bg-rose-950/80 border border-rose-500/40 p-3 text-xs text-rose-200">
              {error}
            </div>
          )}
        </div>

        {/* RIGHT COLUMN: Solver Output, Move Comparison & Hand Partition */}
        <div className="lg:col-span-5 space-y-4">
          {mode === 'play' && result ? (
            <>
              {/* User Candidate Move Grade Card */}
              {result.userComparison && (
                <div
                  className={`rounded-2xl border p-4 space-y-2 shadow-xl ${verdictBadge(
                    result.userComparison.verdict
                  )}`}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider">
                      <Award className="w-4 h-4" />
                      Your Move Grade: {result.userComparison.verdict}
                    </div>
                    <span className="font-mono text-xs font-bold">
                      Rank #{result.userComparison.rank} / {result.userComparison.totalLegal}
                    </span>
                  </div>
                  <div className="text-sm font-bold text-white flex items-center justify-between">
                    <span>
                      {result.userComparison.evaluation.combo
                        ? result.userComparison.evaluation.combo.label
                        : 'PASS'}
                    </span>
                    <span className="font-mono text-xs">
                      {result.userComparison.evDelta >= -0.01
                        ? 'Matches ML Best!'
                        : `${result.userComparison.evDelta.toFixed(2)} lv vs Optimal`}
                    </span>
                  </div>
                  <p className="text-xs opacity-90">
                    {result.userComparison.evaluation.reasoning[0]}
                  </p>
                </div>
              )}

              {/* Top Recommendation Hero Card */}
              {activeEval && (
                <div className="rounded-2xl border border-amber-400/50 bg-gradient-to-br from-jade-900/95 to-jade-950/95 p-5 shadow-2xl space-y-4">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[11px] font-bold uppercase tracking-widest text-amber-300 flex flex-wrap items-center gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                        <span>
                          {selectedMoveIdx === 0
                            ? 'Optimal ML Strategy'
                            : `Candidate #${selectedMoveIdx + 1}`}
                        </span>
                        <ModelVersionPill
                          modelInfo={modelInfo}
                          fallbackArchitecture={result.modelInfo.architecture}
                        />
                      </div>
                      <h2 className="text-xl font-bold text-white mt-0.5">
                        {activeEval.combo ? activeEval.combo.label : 'PASS'}
                      </h2>
                    </div>

                    <div className="text-right shrink-0 flex flex-col items-end gap-1">
                      <div className="text-2xl font-mono font-extrabold text-emerald-300 leading-none">
                        {(activeEval.rolloutWinProb * 100).toFixed(1)}%
                      </div>
                      <div className="flex items-center gap-1.5">
                        <span className="text-[11px] text-stone-400">Team Win Prob</span>
                        <CoachMetricsTooltip teamLabel="N/S" align="right" compact />
                      </div>
                    </div>
                  </div>

                  {activeEval.combo && activeEval.combo.cards.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-1.5 flex-wrap py-1">
                        {activeEval.combo.cards.map((c) => (
                          <PlayingCard key={c.id} card={c} level={level} size="sm" />
                        ))}
                      </div>
                      {activeEval.combo.wildAssignments.length > 0 && (
                        <div className="text-[11px] font-mono text-amber-300">
                          Wildcard declaration:{' '}
                          {activeEval.combo.wildAssignments
                            .map(
                              (w) =>
                                `${formatRank(level)}♥ → ${formatRank(w.asRank)}${
                                  w.asSuit ? SUIT_SYMBOLS[w.asSuit] : ''
                                }`
                            )
                            .join(', ')}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="grid grid-cols-3 gap-2 text-center">
                    <div className="rounded-xl bg-white/5 border border-white/10 p-2.5">
                      <div
                        className={`font-mono font-bold text-base ${
                          activeEval.expectedLevelGain >= 0 ? 'text-amber-300' : 'text-rose-300'
                        }`}
                      >
                        {activeEval.expectedLevelGain >= 0 ? '+' : ''}
                        {activeEval.expectedLevelGain.toFixed(2)}
                      </div>
                      <div className="text-[10px] text-stone-400">Exp Level Gain</div>
                    </div>
                    <div className="rounded-xl bg-white/5 border border-white/10 p-2.5">
                      <div className="font-mono font-bold text-base text-cyan-300">
                        {activeEval.postMovePartition.turns}
                      </div>
                      <div className="text-[10px] text-stone-400">Turns Left</div>
                    </div>
                    <div className="rounded-xl bg-white/5 border border-white/10 p-2.5">
                      <div className="font-mono font-bold text-base text-emerald-300">
                        {(activeEval.prob12 * 100).toFixed(0)}%
                      </div>
                      <div className="text-[10px] text-stone-400">1-2 (+4) Prob</div>
                    </div>
                  </div>

                  {activeEval.combo !== null && (
                    <PostMoveRestructurePreview
                      before={result.handPartition}
                      after={activeEval.postMovePartition}
                      playedCombo={activeEval.combo}
                      variant="detailed"
                    />
                  )}

                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[11px] text-stone-300">
                      <span>Pagat Outcome Split</span>
                      <span className="font-mono">
                        1-2: {(activeEval.prob12 * 100).toFixed(0)}% · 1-3:{' '}
                        {(activeEval.prob13 * 100).toFixed(0)}% · 1-4:{' '}
                        {(activeEval.prob14 * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="h-2.5 rounded-full bg-rose-950/90 overflow-hidden flex border border-white/10">
                      <div style={{ width: `${activeEval.prob12 * 100}%` }} className="bg-amber-400" />
                      <div style={{ width: `${activeEval.prob13 * 100}%` }} className="bg-emerald-400" />
                      <div style={{ width: `${activeEval.prob14 * 100}%` }} className="bg-teal-600" />
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="flex flex-wrap gap-1.5">
                      {activeEval.tags.map((t, idx) => (
                        <span
                          key={idx}
                          className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-400/15 text-amber-200 border border-amber-400/30"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                    <ul className="space-y-1 text-xs text-stone-200">
                      {activeEval.reasoning.map((r, i) => (
                        <li key={i} className="flex items-start gap-1.5">
                          <span className="text-amber-400 mt-0.5">▸</span>
                          <span>{r}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="pt-2 border-t border-white/10 flex justify-between text-[10px] font-mono text-stone-400">
                    <span>{result.totalLegalMoves} legal moves evaluated</span>
                    <span>
                      {result.modelInfo.rolloutsRun > 0
                        ? `α–β (${result.modelInfo.rolloutsRun})`
                        : `${liveInputDim}D Net`}{' '}
                      · {result.modelInfo.computeMs}ms
                    </span>
                  </div>
                </div>
              )}

              {/* Ranked Candidate Moves */}
              <div className="rounded-2xl border gold-border bg-jade-900/65 p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="text-xs font-bold uppercase tracking-wider text-amber-200">
                    Top Ranked Moves (click to inspect)
                  </div>
                  <CoachMetricsTooltip teamLabel="N/S" align="right" compact />
                </div>
                <div className="space-y-1.5">
                  {result.topMoves.map((m, idx) => (
                    <button
                      key={idx}
                      onClick={() => setSelectedMoveIdx(idx)}
                      className={[
                        'w-full px-3 py-2 rounded-xl border text-left transition text-xs',
                        selectedMoveIdx === idx
                          ? 'border-amber-400 bg-amber-400/15 text-white'
                          : 'border-white/10 bg-jade-950/60 text-stone-300 hover:bg-white/5',
                      ].join(' ')}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="font-mono text-[11px] font-bold text-amber-300 w-5 shrink-0">
                            #{idx + 1}
                          </span>
                          <span className="font-semibold truncate">
                            {m.combo ? m.combo.label : 'PASS'}
                          </span>
                        </div>
                        <div className="flex items-center gap-2.5 font-mono shrink-0">
                          <span className="text-emerald-300">
                            {(m.rolloutWinProb * 100).toFixed(0)}% W
                          </span>
                          <span
                            className={
                              m.expectedLevelGain >= 0 ? 'text-amber-300 font-bold' : 'text-rose-300'
                            }
                          >
                            {m.expectedLevelGain >= 0 ? '+' : ''}
                            {m.expectedLevelGain.toFixed(2)} lv
                          </span>
                        </div>
                      </div>
                      {m.combo !== null && (
                        <PostMoveRestructurePreview
                          before={result.handPartition}
                          after={m.postMovePartition}
                          playedCombo={m.combo}
                          variant="compact"
                        />
                      )}
                    </button>
                  ))}
                </div>
              </div>

              {/* Optimal Hand Partition */}
              <div className="rounded-2xl border gold-border bg-jade-900/65 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="text-xs font-bold uppercase tracking-wider text-amber-200 flex items-center gap-1.5">
                    <Layers className="w-4 h-4" />
                    Optimal Hand Partition
                  </div>
                  <span className="text-xs font-mono text-stone-300">
                    {result.handPartition.turns} turns · {result.handPartition.bombs} bombs ·{' '}
                    {(result.handPartition.strength * 100).toFixed(0)} str
                  </span>
                </div>
                <div className="space-y-2">
                  {result.handPartition.groups.map((g, i) => (
                    <div
                      key={i}
                      className="flex items-center justify-between gap-2 rounded-xl bg-jade-950/75 border border-white/10 px-3 py-2"
                    >
                      <span
                        className={`text-xs font-semibold ${
                          g.bombTier > 0 ? 'text-amber-300' : 'text-stone-200'
                        }`}
                      >
                        {g.label}
                      </span>
                      <div className="flex items-center gap-1 font-mono text-xs flex-wrap justify-end">
                        {g.cards.map((c) => (
                          <span
                            key={c.id}
                            className={`px-1.5 py-0.5 rounded ${
                              isWildCard(c, level)
                                ? 'bg-amber-400/25 text-amber-200 font-bold'
                                : 'bg-white/10 text-stone-200'
                            }`}
                          >
                            {formatCard(c)}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : mode === 'tribute' && tributeResult ? (
            <div className="rounded-2xl border border-amber-400/50 bg-jade-900/80 p-5 space-y-3 shadow-2xl">
              <div className="text-xs font-bold uppercase tracking-widest text-amber-300">
                Recommended Return-Tribute Cards
              </div>
              <p className="text-xs text-stone-300">
                Ranked to minimize your hand turns while keeping bombs, wilds, and high control cards intact.
              </p>
              <div className="space-y-2.5">
                {tributeResult.map((rec, idx) => (
                  <div
                    key={rec.card.id}
                    className={[
                      'rounded-xl border p-3 flex items-center gap-3',
                      idx === 0
                        ? 'border-amber-400/60 bg-amber-400/10'
                        : 'border-white/10 bg-jade-950/70',
                    ].join(' ')}
                  >
                    <PlayingCard card={rec.card} level={level} size="sm" />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold text-white">
                          #{idx + 1} Return {formatCard(rec.card)}
                        </span>
                        <span className="font-mono text-xs text-emerald-300 font-bold">
                          {rec.postPartition.turns} turns · {rec.postPartition.bombs} bombs
                        </span>
                      </div>
                      <p className="text-xs text-stone-300 mt-1">{rec.reasoning}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="rounded-2xl border border-dashed border-amber-300/25 bg-jade-950/40 p-8 text-center space-y-3">
              <Brain className="w-10 h-10 text-amber-400/70 mx-auto" />
              <h3 className="text-base font-bold text-amber-100">Ready to Analyze Your Hand</h3>
              <p className="text-xs text-stone-300/80 max-w-sm mx-auto">
                Click a <strong className="text-amber-300">Pagat Puzzle</strong> above, build your own hand, or select cards in <strong className="text-cyan-300">Test My Play</strong> mode to grade your decision directly against our {liveModelName} PyTorch RL engine.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
