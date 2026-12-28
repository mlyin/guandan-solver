import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Brain,
  Check,
  Copy,
  Crown,
  Eye,
  Gauge,
  History,
  Keyboard,
  LogOut,
  MessageSquare,
  Send,
  Trophy,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import {
  BotSpeed,
  Card,
  Combo,
  RoomPublicState,
  SanitizedGameState,
  Seat,
  SolverResponse,
  TributeReturnRecommendation,
} from '@shared/types';
import {
  formatCard,
  formatRank,
  getLegalReturnTributeCards,
  getLegalTributeCards,
  nextSeatCCW,
  partnerSeat,
  prevSeatCCW,
  SEAT_NAMES,
  sortHand,
} from '@shared/rules';
import { canBeat, classifyCards, generateLegalMoves } from '@shared/combinations';
import { partitionHand } from '@shared/partition';
import { computeUnseenSummary } from '@shared/ml/solver';
import { CardBack, PlayingCard } from './PlayingCard';
import { ChatMsg } from '../hooks/useRoomSocket';
import { tableSound } from '../utils/sound';
import {
  ClientModelInfo,
  fetchClientModelInfo,
  getCachedModelInfo,
  getModelDisplayName,
  getModelVersionBadge,
} from '../lib/staticEngine';
import {
  CoachMetricsTooltip,
  ModelVersionPill,
  PostMoveRestructurePreview,
} from './CoachUiParts';

interface GameTableProps {
  room: RoomPublicState;
  game: SanitizedGameState;
  mySeat: Seat | null;
  myPlayerId: string;
  chat: ChatMsg[];
  coachAdvice: SolverResponse | null;
  coachTribute: TributeReturnRecommendation[] | null;
  coachLoading: boolean;
  error: string | null;
  onPlayCombo: (combo: Combo | null) => void;
  onTributePay: (cardId: number) => void;
  onTributePick: (cardId: number) => void;
  onTributeReturn: (cardId: number) => void;
  onTributeLead: (leaderSeat: Seat) => void;
  onNextHand: () => void;
  onRematch: () => void;
  onRequestCoach: () => void;
  onSendChat: (text: string) => void;
  onSetBotSpeed: (speed: BotSpeed) => void;
  onSetSeatBot: (seat: Seat, isBot: boolean) => void;
  onClaimSeat: (seat: Seat) => void;
  onSendToCalculator: (game: SanitizedGameState) => void;
  onLeaveRoom: () => void;
  onClearError: () => void;
}

export const GameTable: React.FC<GameTableProps> = ({
  room,
  game,
  mySeat,
  myPlayerId,
  chat,
  coachAdvice,
  coachTribute,
  coachLoading,
  error,
  onPlayCombo,
  onTributePay,
  onTributePick,
  onTributeReturn,
  onTributeLead,
  onNextHand,
  onRematch,
  onRequestCoach,
  onSendChat,
  onSetBotSpeed,
  onSetSeatBot,
  onClaimSeat,
  onSendToCalculator,
  onLeaveRoom,
  onClearError,
}) => {
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [handView, setHandView] = useState<'columns' | 'groups' | 'rows'>('columns');
  const [sidebarTab, setSidebarTab] = useState<'closed' | 'chat' | 'log' | 'score'>('closed');
  const [showCardCounter, setShowCardCounter] = useState<boolean>(true);
  const [autoCoach, setAutoCoach] = useState<boolean>(() => {
    try {
      return localStorage.getItem('guandan_auto_coach') === '1';
    } catch {
      return false;
    }
  });
  const [muted, setMuted] = useState<boolean>(false);
  const [chatText, setChatText] = useState('');
  const [copiedCode, setCopiedCode] = useState(false);
  const [cycleIdx, setCycleIdx] = useState(0);
  const [modelInfo, setModelInfo] = useState<ClientModelInfo | null>(() => getCachedModelInfo());

  useEffect(() => {
    let active = true;
    fetchClientModelInfo().then((info) => {
      if (active && info) setModelInfo(info);
    });
    return () => {
      active = false;
    };
  }, []);

  const prevHistoryLenRef = useRef<number>(game.history.length);
  const prevPhaseRef = useRef<string>(game.phase);
  const lastAutoCoachKeyRef = useRef<string | null>(null);

  const isHost = room.hostPlayerId === myPlayerId;
  const viewSeat: Seat = mySeat ?? 0;
  const rightSeat = nextSeatCCW(viewSeat);
  const topSeat = partnerSeat(viewSeat);
  const leftSeat = prevSeatCCW(viewSeat);

  // Trigger subtle tabletop audio SFX whenever a new play arrives
  useEffect(() => {
    tableSound.muted = muted;
  }, [muted]);

  useEffect(() => {
    if (game.history.length > prevHistoryLenRef.current) {
      const latest = game.history[game.history.length - 1];
      if (latest) {
        if (latest.combo === null) {
          tableSound.playPass();
        } else if (latest.combo.bombTier > 0) {
          tableSound.playBomb(latest.combo.bombTier);
        } else {
          tableSound.playCardSnap(latest.combo.cards.length);
        }
      }
    }
    prevHistoryLenRef.current = game.history.length;
  }, [game.history]);

  useEffect(() => {
    if (
      (game.phase === 'HAND_OVER' || game.phase === 'MATCH_OVER') &&
      prevPhaseRef.current !== game.phase
    ) {
      tableSound.playVictory();
    }
    prevPhaseRef.current = game.phase;
  }, [game.phase]);

  // Reset legal-beat cycler whenever the trick changes
  useEffect(() => {
    setCycleIdx(0);
  }, [game.lastCombo, game.trickNumber, game.currentTurn]);

  // Persist Auto Coach preference
  useEffect(() => {
    try {
      localStorage.setItem('guandan_auto_coach', autoCoach ? '1' : '0');
    } catch {
      // ignore storage errors
    }
    if (!autoCoach) {
      lastAutoCoachKeyRef.current = null;
    }
  }, [autoCoach]);

  // Automatically request ML Coach / Tribute Advisor once per turn when Auto Coach is enabled
  useEffect(() => {
    if (!autoCoach || !room.allowCoachHint || mySeat === null) return;
    const isMyActionTurn =
      game.currentTurn === mySeat &&
      (game.phase === 'PLAYING' || game.phase === 'TRIBUTE_RETURN');
    if (!isMyActionTurn || coachLoading) return;
    if (game.phase === 'PLAYING' && coachAdvice) return;
    if (game.phase === 'TRIBUTE_RETURN' && coachTribute) return;

    const turnKey = `${game.handNumber}:${game.phase}:${game.trickNumber}:${game.history.length}:${game.currentTurn}:${game.myHand.length}`;
    if (lastAutoCoachKeyRef.current === turnKey) return;
    lastAutoCoachKeyRef.current = turnKey;
    onRequestCoach();
  }, [
    autoCoach,
    room.allowCoachHint,
    mySeat,
    game.handNumber,
    game.phase,
    game.trickNumber,
    game.history.length,
    game.currentTurn,
    game.myHand.length,
    coachAdvice,
    coachTribute,
    coachLoading,
    onRequestCoach,
  ]);

  const myHandSorted = useMemo(
    () => sortHand(game.myHand, game.currentLevel),
    [game.myHand, game.currentLevel]
  );

  // Authentic Guan Dan vertical columns grouped by rank (high -> low in level order)
  const handColumns = useMemo(() => {
    const cols: { rank: Card['rank']; cards: Card[] }[] = [];
    for (const c of myHandSorted) {
      const last = cols[cols.length - 1];
      if (last && last.rank === c.rank) {
        last.cards.push(c);
      } else {
        cols.push({ rank: c.rank, cards: [c] });
      }
    }
    return cols;
  }, [myHandSorted]);

  // Optimal ML Partition groups for 1-click combo selection
  const handPartitionGroups = useMemo(
    () => partitionHand(game.myHand, game.currentLevel, game.rules).groups,
    [game.myHand, game.currentLevel, game.rules]
  );

  const toggleColumn = (cards: Card[]) => {
    if (isMyTurn && (game.phase === 'TRIBUTE_PAY' || game.phase === 'TRIBUTE_RETURN')) return;
    setSelectedIds((prev) => {
      const next = new Set(prev);
      const allSel = cards.every((c) => next.has(c.id));
      for (const c of cards) {
        if (allSel) next.delete(c.id);
        else next.add(c.id);
      }
      return next;
    });
  };

  const unseenSummary = useMemo(
    () => computeUnseenSummary(game.myHand, game.playedCards, game.currentLevel),
    [game.myHand, game.playedCards, game.currentLevel]
  );

  const selectedCards = useMemo(
    () => game.myHand.filter((c) => selectedIds.has(c.id)),
    [game.myHand, selectedIds]
  );

  const legalInterpretations = useMemo(() => {
    if (selectedCards.length === 0) return [];
    const all = classifyCards(selectedCards, game.currentLevel, game.rules);
    return all.filter((c) => canBeat(c, game.lastCombo));
  }, [selectedCards, game.currentLevel, game.rules, game.lastCombo]);

  const anyClassification = useMemo(() => {
    if (selectedCards.length === 0) return [];
    return classifyCards(selectedCards, game.currentLevel, game.rules);
  }, [selectedCards, game.currentLevel, game.rules]);

  const isMyTurn = mySeat !== null && game.currentTurn === mySeat;
  const canPass = isMyTurn && game.phase === 'PLAYING' && game.lastCombo !== null;

  // Precompute all legal beating plays for 1-click "Cycle Legal Play" ergonomics!
  const allLegalBeats = useMemo(() => {
    if (!isMyTurn || game.phase !== 'PLAYING' || game.myHand.length === 0) return [];
    const moves = generateLegalMoves(game.myHand, game.lastCombo, game.currentLevel, game.rules);
    // Order non-bombs first (lowest rank -> highest), then multi-card combos, then bombs
    return moves.sort(
      (a, b) =>
        a.bombTier - b.bombTier ||
        (game.lastCombo === null ? b.cards.length - a.cards.length : a.primaryRank - b.primaryRank) ||
        a.primaryRank - b.primaryRank
    );
  }, [isMyTurn, game.phase, game.myHand, game.lastCombo, game.currentLevel, game.rules]);

  // Tribute legal highlights
  const tributeLegalIds = useMemo(() => {
    if (mySeat === null || !isMyTurn || !game.tribute) return new Set<number>();
    if (game.phase === 'TRIBUTE_PAY') {
      return new Set(getLegalTributeCards(game.myHand, game.currentLevel).map((c) => c.id));
    }
    if (game.phase === 'TRIBUTE_RETURN') {
      const rec = game.tribute.paid.find((p) => p.toSeat === mySeat);
      if (!rec) return new Set<number>();
      return new Set(
        getLegalReturnTributeCards(game.myHand, rec.card.id, game.currentLevel, game.rules).map(
          (c) => c.id
        )
      );
    }
    return new Set<number>();
  }, [game.phase, game.tribute, game.myHand, game.currentLevel, game.rules, mySeat, isMyTurn]);

  const toggleCard = (card: Card) => {
    if (isMyTurn && game.phase === 'TRIBUTE_PAY') {
      if (tributeLegalIds.has(card.id)) onTributePay(card.id);
      return;
    }
    if (isMyTurn && game.phase === 'TRIBUTE_RETURN') {
      if (tributeLegalIds.has(card.id)) onTributeReturn(card.id);
      return;
    }
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(card.id)) next.delete(card.id);
      else next.add(card.id);
      return next;
    });
  };

  const handlePlay = (combo: Combo) => {
    onPlayCombo(combo);
    setSelectedIds(new Set());
  };

  const handlePass = () => {
    onPlayCombo(null);
    setSelectedIds(new Set());
  };

  const handleCycleBeat = () => {
    if (allLegalBeats.length === 0) return;
    const pick = allLegalBeats[cycleIdx % allLegalBeats.length];
    setSelectedIds(new Set(pick.cards.map((c) => c.id)));
    setCycleIdx((i) => (i + 1) % allLegalBeats.length);
  };

  // Keyboard shortcuts: Space/Enter = Play, P = Pass, H = Next Legal Beat, Esc = Clear
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'Escape') {
        setSelectedIds(new Set());
      } else if ((e.key === 'h' || e.key === 'H') && isMyTurn && game.phase === 'PLAYING') {
        e.preventDefault();
        handleCycleBeat();
      } else if ((e.key === 'p' || e.key === 'P') && canPass) {
        e.preventDefault();
        handlePass();
      } else if (
        (e.key === ' ' || e.key === 'Enter') &&
        isMyTurn &&
        game.phase === 'PLAYING' &&
        legalInterpretations.length === 1
      ) {
        e.preventDefault();
        handlePlay(legalInterpretations[0]);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const applyCoachSelection = (combo: Combo | null) => {
    if (combo === null) {
      handlePass();
      return;
    }
    setSelectedIds(new Set(combo.cards.map((c) => c.id)));
  };

  const lastActionInTrick = useMemo(() => {
    const map: Partial<Record<Seat, { combo: Combo | null }>> = {};
    for (const rec of game.history) {
      if (rec.trickNumber === game.trickNumber) {
        map[rec.seat] = { combo: rec.combo };
      }
    }
    return map;
  }, [game.history, game.trickNumber]);

  const copyInvite = () => {
    navigator.clipboard.writeText(`${window.location.origin}/?room=${room.roomCode}`);
    setCopiedCode(true);
    setTimeout(() => setCopiedCode(false), 1800);
  };

  const cycleBotSpeed = () => {
    const next: BotSpeed =
      room.botSpeed === 'normal' ? 'fast' : room.botSpeed === 'fast' ? 'slow' : 'normal';
    onSetBotSpeed(next);
  };

  const sidebarVisible =
    sidebarTab !== 'closed' ||
    (autoCoach && room.allowCoachHint) ||
    Boolean(coachAdvice) ||
    Boolean(coachTribute);
  const winProbPctNS = Math.round((game.liveWinProbNS ?? 0.5) * 100);
  const myTeamLabel: 'N/S' | 'E/W' = mySeat !== null && mySeat % 2 === 1 ? 'E/W' : 'N/S';
  const liveModelName = getModelDisplayName(modelInfo, coachAdvice?.modelInfo.architecture);
  const liveVersionBadge = getModelVersionBadge(modelInfo, coachAdvice?.modelInfo.architecture);
  const liveInputDim =
    modelInfo?.inputDim ??
    (() => {
      const m = coachAdvice?.modelInfo.architecture?.match(/\((\d+)\s*->/);
      return m ? Number(m[1]) : 192;
    })();

  const renderSeatBadge = (seat: Seat, position: 'top' | 'left' | 'right') => {
    const sc = room.seats[seat];
    const count = game.handCounts[seat];
    const isTurn =
      game.currentTurn === seat && game.phase !== 'HAND_OVER' && game.phase !== 'MATCH_OVER';
    const finishIdx = game.finishOrder.indexOf(seat);
    const isPartner = seat === topSeat;
    const lowCardAlert = count > 0 && count <= 10;
    const trickAct = lastActionInTrick[seat];
    const canHostSubBot = isHost && !sc.isBot && !sc.connected;

    return (
      <div
        className={[
          'flex flex-col gap-2',
          position === 'left' ? 'items-start' : position === 'right' ? 'items-end' : 'items-center',
        ].join(' ')}
      >
        <div
          className={[
            'rounded-xl border px-3.5 py-2.5 backdrop-blur-md transition-all min-w-[156px]',
            isTurn
              ? 'border-amber-400 bg-amber-400/15 shadow-lg shadow-amber-500/20'
              : 'border-white/10 bg-jade-950/75',
          ].join(' ')}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 min-w-0">
              {sc.isBot ? (
                <Bot className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
              ) : (
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    sc.connected ? 'bg-emerald-400' : 'bg-rose-400'
                  }`}
                />
              )}
              <span className="text-xs font-bold text-stone-100 truncate">{sc.name}</span>
            </div>
            <span
              className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                isPartner
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'bg-rose-500/20 text-rose-300'
              }`}
            >
              {isPartner ? 'Partner' : SEAT_NAMES[seat]}
            </span>
          </div>

          <div className="mt-2 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <CardBack count={count} small />
              <div className="text-xs">
                {finishIdx >= 0 ? (
                  <span className="font-bold text-amber-300 flex items-center gap-1">
                    <Trophy className="w-3.5 h-3.5" /> #{finishIdx + 1} OUT
                  </span>
                ) : (
                  <span className={lowCardAlert ? 'text-rose-300 font-bold' : 'text-stone-300'}>
                    {count} cards
                  </span>
                )}
                {lowCardAlert && (
                  <div className="text-[10px] text-rose-400 flex items-center gap-0.5">
                    <AlertTriangle className="w-2.5 h-2.5" /> ≤10 Alert
                  </div>
                )}
              </div>
            </div>
            {isTurn && (
              <span className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
                Turn
              </span>
            )}
          </div>

          {/* Mid-game host control: convert disconnected human to AI bot, or let spectator claim bot seat */}
          {canHostSubBot && (
            <button
              onClick={() => onSetSeatBot(seat, true)}
              className="mt-2 w-full py-1 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-[10px] font-semibold text-cyan-200 border border-cyan-400/30"
            >
              Replace Offline w/ Bot
            </button>
          )}
          {mySeat === null && sc.isBot && (
            <button
              onClick={() => onClaimSeat(seat)}
              className="mt-2 w-full py-1 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 text-[10px] font-semibold text-white"
            >
              Take Over Seat
            </button>
          )}
        </div>

        {/* Last play / PASS bubble for this seat in current trick */}
        {trickAct && (
          <div className="min-h-[34px]">
            {trickAct.combo === null ? (
              <span className="inline-block px-2.5 py-1 rounded-full bg-stone-900/80 border border-white/10 text-[11px] font-semibold text-stone-400">
                PASS
              </span>
            ) : (
              <div className="flex items-center">
                {trickAct.combo.cards.map((c, idx) => (
                  <PlayingCard
                    key={c.id}
                    card={c}
                    level={game.currentLevel}
                    size="xs"
                    overlap={idx > 0}
                  />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="max-w-7xl mx-auto space-y-3">
      {/* Top Status & Scoreboard Bar */}
      <div className="rounded-2xl border gold-border bg-jade-950/85 backdrop-blur-md px-4 py-3 space-y-2.5 shadow-xl">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Team Level Ladder */}
          <div className="flex items-center gap-2.5 flex-wrap">
            <div
              className={[
                'px-3 py-1.5 rounded-xl border flex items-center gap-2 text-xs',
                game.declarers === 0
                  ? 'border-amber-400/60 bg-amber-400/15 text-amber-100'
                  : 'border-emerald-400/25 bg-emerald-500/10 text-emerald-200',
              ].join(' ')}
            >
              <span className="font-bold">Team N/S</span>
              <span className="font-mono text-sm font-extrabold text-amber-300">
                Lv.{formatRank(game.teamLevels[0])}
              </span>
              {game.teamLevels[0] === 14 && (
                <span className="text-[10px] text-amber-300/80">
                  (A: {game.aceAttempts[0]}/3)
                </span>
              )}
              {game.declarers === 0 && <Crown className="w-3.5 h-3.5 text-amber-400" />}
            </div>

            <span className="text-stone-500 text-xs font-bold">VS</span>

            <div
              className={[
                'px-3 py-1.5 rounded-xl border flex items-center gap-2 text-xs',
                game.declarers === 1
                  ? 'border-amber-400/60 bg-amber-400/15 text-amber-100'
                  : 'border-rose-400/25 bg-rose-500/10 text-rose-200',
              ].join(' ')}
            >
              <span className="font-bold">Team E/W</span>
              <span className="font-mono text-sm font-extrabold text-amber-300">
                Lv.{formatRank(game.teamLevels[1])}
              </span>
              {game.teamLevels[1] === 14 && (
                <span className="text-[10px] text-amber-300/80">
                  (A: {game.aceAttempts[1]}/3)
                </span>
              )}
              {game.declarers === 1 && <Crown className="w-3.5 h-3.5 text-amber-400" />}
            </div>

            <div className="px-3 py-1.5 rounded-xl bg-amber-500/15 border border-amber-400/35 text-xs flex items-center gap-2">
              <span className="text-stone-300">Hand #{game.handNumber}</span>
              <span className="text-amber-300 font-bold">
                Level {formatRank(game.currentLevel)} · Wild: {formatRank(game.currentLevel)}♥
              </span>
            </div>
          </div>

          {/* Utility Buttons */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={copyInvite}
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs text-amber-200 font-mono transition"
              title="Copy multiplayer invite link"
            >
              {copiedCode ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {room.roomCode}
            </button>

            <button
              onClick={cycleBotSpeed}
              className="flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs text-stone-200 capitalize transition"
              title="Cycle AI bot play speed"
            >
              <Gauge className="w-3.5 h-3.5 text-cyan-300" />
              {room.botSpeed}
            </button>

            <button
              onClick={() => setShowCardCounter((v) => !v)}
              className={[
                'flex items-center gap-1 px-2.5 py-1.5 rounded-xl border text-xs transition',
                showCardCounter
                  ? 'bg-emerald-500/20 border-emerald-400/40 text-emerald-200'
                  : 'bg-white/5 border-white/10 text-stone-300 hover:bg-white/10',
              ].join(' ')}
              title="Toggle Remaining Card Counter (记牌器)"
            >
              <Eye className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Counter</span>
            </button>

            <button
              onClick={() => setMuted((m) => !m)}
              className="p-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-stone-200 transition"
              title={muted ? 'Unmute sound effects' : 'Mute sound effects'}
            >
              {muted ? <VolumeX className="w-3.5 h-3.5 text-rose-300" /> : <Volume2 className="w-3.5 h-3.5 text-amber-300" />}
            </button>

            {room.allowCoachHint && (
              <button
                onClick={() => setAutoCoach((v) => !v)}
                className={[
                  'flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border text-xs font-semibold transition',
                  autoCoach
                    ? 'bg-cyan-500/25 border-cyan-400/50 text-cyan-100'
                    : 'bg-white/5 border-white/10 text-stone-300 hover:bg-white/10',
                ].join(' ')}
                title="Keep ML Strategy Coach pinned open and run automatically every time it is your turn"
              >
                <Brain className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Auto Coach</span>
                <span className="text-[10px] font-mono opacity-80">{autoCoach ? 'ON' : 'OFF'}</span>
              </button>
            )}

            {mySeat !== null && game.myHand.length > 0 && (
              <button
                onClick={() => onSendToCalculator(game)}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/30 text-xs text-cyan-200 font-semibold transition"
                title="Open this exact hand & played cards in the ML Strategy Calculator"
              >
                <Brain className="w-3.5 h-3.5" />
                Analyze
              </button>
            )}

            <button
              onClick={() => setSidebarTab((t) => (t === 'closed' ? 'chat' : 'closed'))}
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs text-stone-200 transition"
            >
              <MessageSquare className="w-3.5 h-3.5" />
              Panel
            </button>

            <button
              onClick={onLeaveRoom}
              className="flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-rose-950/70 hover:bg-rose-900/70 border border-rose-500/30 text-xs text-rose-200 transition"
            >
              <LogOut className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Live Win Probability Bar (when ML Coach is enabled in room) */}
        {room.allowCoachHint && (
          <div className="flex items-center gap-3 text-[11px]">
            <span className="font-semibold text-emerald-300 whitespace-nowrap font-mono">
              N/S {winProbPctNS}%
            </span>
            <div className="flex-1 h-1.5 rounded-full bg-rose-900/70 overflow-hidden border border-white/10">
              <div
                style={{ width: `${winProbPctNS}%` }}
                className="h-full bg-gradient-to-r from-emerald-400 to-amber-300 transition-all duration-500"
              />
            </div>
            <span className="font-semibold text-rose-300 whitespace-nowrap font-mono">
              E/W {100 - winProbPctNS}%
            </span>
          </div>
        )}
      </div>

      {/* Live Unseen Card Counter Strip (记牌器) */}
      {showCardCounter && (
        <div className="rounded-2xl border border-white/10 bg-jade-950/80 px-3 py-2 flex items-center gap-2 overflow-x-auto">
          <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300/80 shrink-0 pr-1 border-r border-white/10">
            Unseen Cards
            <div className="text-[9px] text-stone-400 font-normal">Red dot = 4+ bomb threat</div>
          </div>
          <div className="flex items-center gap-1">
            {unseenSummary.map((u) => (
              <div
                key={u.rank}
                className={[
                  'relative flex flex-col items-center justify-center w-9 py-1 rounded-lg border text-center shrink-0',
                  u.unseenCount === 0
                    ? 'bg-black/25 border-white/5 opacity-35'
                    : u.rank === 16
                    ? 'bg-rose-950/70 border-rose-400/35'
                    : u.rank === game.currentLevel
                    ? 'bg-amber-400/15 border-amber-400/45'
                    : 'bg-white/5 border-white/10',
                ].join(' ')}
                title={`${formatRank(u.rank)}: ${u.unseenCount} unseen (${u.myCount} yours, ${u.playedCount} played)`}
              >
                <span className="text-[10px] font-bold text-stone-300 leading-none">
                  {formatRank(u.rank)}
                </span>
                <span
                  className={`font-mono text-xs font-extrabold leading-tight mt-0.5 ${
                    u.bombThreat
                      ? 'text-amber-300'
                      : u.unseenCount > 0
                      ? 'text-white'
                      : 'text-stone-500'
                  }`}
                >
                  {u.unseenCount}
                </span>
                {u.bombThreat && (
                  <span className="absolute -top-1 -right-1 w-2 h-2 rounded-full bg-rose-500 ring-1 ring-jade-950" />
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Error Toast */}
      {error && (
        <div className="rounded-xl bg-rose-950/90 border border-rose-500/50 px-4 py-2.5 flex items-center justify-between text-xs text-rose-200">
          <span>{error}</span>
          <button onClick={onClearError} className="text-rose-300 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Main Layout: Felt Table + Sidebar */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className={sidebarVisible ? 'lg:col-span-8' : 'lg:col-span-12'}>
          <div className="felt-surface rounded-3xl border gold-border p-4 sm:p-6 min-h-[545px] flex flex-col justify-between relative overflow-hidden">
            {/* Top Seat (Partner) */}
            <div className="flex justify-center">{renderSeatBadge(topSeat, 'top')}</div>

            {/* Middle Row */}
            <div className="grid grid-cols-12 items-center gap-2 my-3">
              <div className="col-span-3 flex justify-start">{renderSeatBadge(leftSeat, 'left')}</div>

              {/* Center Felt */}
              <div className="col-span-6 flex flex-col items-center justify-center text-center min-h-[165px]">
                {game.tribute?.antiTribute && game.trickNumber === 1 && game.history.length === 0 && (
                  <div className="mb-3 px-4 py-2 rounded-xl bg-amber-500/15 border border-amber-400/40 text-xs text-amber-200 font-semibold">
                    {game.tribute.antiTributeReason}
                  </div>
                )}

                {game.faceUpCard && game.trickNumber === 1 && game.history.length === 0 && (
                  <div className="mb-3 px-3.5 py-1.5 rounded-full bg-jade-950/80 border border-amber-400/30 text-xs text-amber-200">
                    Cut card {formatCard(game.faceUpCard)} drawn by{' '}
                    <strong>{room.seats[game.faceUpHolder!].name}</strong> (leads trick 1)
                  </div>
                )}

                {/* TRIBUTE PHASES */}
                {game.phase === 'TRIBUTE_PAY' && game.tribute && (
                  <div className="rounded-2xl bg-jade-950/90 border border-amber-400/40 p-4 max-w-md space-y-2">
                    <div className="text-xs font-bold uppercase tracking-widest text-amber-300">
                      Pagat Tribute Phase (Pay)
                    </div>
                    <p className="text-xs text-stone-200">
                      {isMyTurn
                        ? 'Click your highlighted highest non-wild card below to pay tribute face up.'
                        : `Waiting for ${room.seats[game.currentTurn].name} to pay their highest non-wild card...`}
                    </p>
                  </div>
                )}

                {game.phase === 'TRIBUTE_PICK' && game.tribute && (
                  <div className="rounded-2xl bg-jade-950/90 border border-amber-400/50 p-4 max-w-md space-y-3">
                    <div className="text-xs font-bold uppercase tracking-widest text-amber-300">
                      Tied Tribute Rank — Choose Your Card
                    </div>
                    <p className="text-xs text-stone-300">
                      {isMyTurn
                        ? 'Both losers paid equal-rank tribute. Pick which suit you prefer:'
                        : `${room.seats[game.currentTurn].name} is choosing between tied tribute cards...`}
                    </p>
                    <div className="flex justify-center gap-3">
                      {game.tribute.paid.map((p) => (
                        <PlayingCard
                          key={p.card.id}
                          card={p.card}
                          level={game.currentLevel}
                          size="md"
                          disabled={!isMyTurn}
                          onClick={isMyTurn ? () => onTributePick(p.card.id) : undefined}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {game.phase === 'TRIBUTE_RETURN' && game.tribute && (
                  <div className="rounded-2xl bg-jade-950/90 border border-amber-400/40 p-4 max-w-md space-y-2">
                    <div className="text-xs font-bold uppercase tracking-widest text-amber-300">
                      Pagat Tribute Phase (Return)
                    </div>
                    <p className="text-xs text-stone-200">
                      {isMyTurn
                        ? 'Click any highlighted card in your hand below to return face up (must differ from the tribute card received).'
                        : `Waiting for ${room.seats[game.currentTurn].name} to return a card...`}
                    </p>
                    {isMyTurn && room.allowCoachHint && (
                      <button
                        onClick={onRequestCoach}
                        className="mt-1 px-3 py-1.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-xs text-cyan-200 font-semibold"
                      >
                        Ask ML Tribute Advisor
                      </button>
                    )}
                  </div>
                )}

                {game.phase === 'TRIBUTE_LEAD_CHOICE' && game.tribute && (
                  <div className="rounded-2xl bg-jade-950/90 border border-amber-400/50 p-4 max-w-md space-y-3">
                    <div className="text-xs font-bold uppercase tracking-widest text-amber-300">
                      Tied Tribute — Choose Opening Leader
                    </div>
                    {isMyTurn ? (
                      <div className="flex justify-center gap-2">
                        {game.tribute.liableSeats.map((s) => (
                          <button
                            key={s}
                            onClick={() => onTributeLead(s)}
                            className="px-3.5 py-2 rounded-xl bg-amber-400 text-jade-950 text-xs font-bold"
                          >
                            {room.seats[s].name} Leads
                          </button>
                        ))}
                      </div>
                    ) : (
                      <p className="text-xs text-stone-300">
                        Waiting for losers to decide who leads trick 1...
                      </p>
                    )}
                  </div>
                )}

                {/* PLAYING PHASE — ACTIVE TRICK CENTER */}
                {game.phase === 'PLAYING' && (
                  <div className="space-y-2">
                    {game.lastCombo ? (
                      <>
                        <div className="flex items-center justify-center">
                          {game.lastCombo.cards.map((c, idx) => (
                            <PlayingCard
                              key={c.id}
                              card={c}
                              level={game.currentLevel}
                              size="md"
                              overlap={idx > 0}
                            />
                          ))}
                        </div>
                        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-jade-950/85 border border-amber-400/30 text-xs">
                          <span className="font-bold text-amber-200">{game.lastCombo.label}</span>
                          <span className="text-stone-400">
                            by {room.seats[game.lastComboSeat!].name}
                          </span>
                        </div>
                        {game.lastCombo.wildAssignments.length > 0 && (
                          <div className="text-[11px] text-amber-300/90 font-mono">
                            Wild declared as:{' '}
                            {game.lastCombo.wildAssignments
                              .map((w) => `${formatRank(w.asRank)}${w.asSuit ?? ''}`)
                              .join(', ')}
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="px-5 py-4 rounded-2xl border border-dashed border-amber-300/25 bg-jade-950/40">
                        <div className="text-xs uppercase tracking-widest text-amber-300/80 font-bold">
                          Trick #{game.trickNumber} · Fresh Lead
                        </div>
                        <div className="text-sm text-stone-200 mt-1">
                          {isMyTurn
                            ? 'Your lead! Select cards or press [H] to cycle combos.'
                            : `${room.seats[game.currentTurn].name} is leading...`}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* HAND OVER / MATCH OVER RECAP */}
                {(game.phase === 'HAND_OVER' || game.phase === 'MATCH_OVER') &&
                  game.lastHandSummary && (
                    <div className="rounded-2xl bg-jade-950/95 border border-amber-400/60 p-5 shadow-2xl max-w-lg w-full space-y-3">
                      <div className="flex items-center justify-center gap-2 text-amber-300 font-display text-lg font-bold">
                        <Trophy className="w-5 h-5" />
                        {game.phase === 'MATCH_OVER'
                          ? `Team ${game.matchWinner === 0 ? 'N/S' : 'E/W'} Wins the Match!`
                          : `Hand #${game.lastHandSummary.handNumber} Complete (${game.lastHandSummary.winType})`}
                      </div>
                      <div className="text-xs text-stone-200 space-y-1">
                        <div>
                          Winners:{' '}
                          <strong className="text-amber-300">
                            Team {game.lastHandSummary.winnerTeam === 0 ? 'N/S' : 'E/W'}
                          </strong>{' '}
                          ({game.lastHandSummary.winType} win · +{game.lastHandSummary.promotion}{' '}
                          level{game.lastHandSummary.promotion === 1 ? '' : 's'})
                        </div>
                        <div>
                          Finish Order:{' '}
                          {game.lastHandSummary.finishOrder
                            .map((s, i) => `#${i + 1} ${room.seats[s].name}`)
                            .join(' → ')}
                        </div>
                        {game.lastHandSummary.demotionReason && (
                          <div className="text-rose-300 font-semibold pt-1">
                            {game.lastHandSummary.demotionReason}
                          </div>
                        )}
                      </div>

                      {/* Revealed remaining cards of unfinished seats */}
                      {game.revealedHands.some((h) => h && h.length > 0) && (
                        <div className="rounded-xl bg-white/5 border border-white/10 p-2.5 text-left space-y-1.5">
                          <div className="text-[10px] uppercase tracking-wider text-stone-400 font-bold">
                            Remaining Cards Revealed
                          </div>
                          {([0, 1, 2, 3] as Seat[]).map((s) => {
                            const h = game.revealedHands[s];
                            if (!h || h.length === 0) return null;
                            return (
                              <div key={s} className="text-[11px] flex items-center gap-1.5 flex-wrap">
                                <span className="font-bold text-amber-200 shrink-0">
                                  {room.seats[s].name}:
                                </span>
                                {sortHand(h, game.currentLevel).map((c) => (
                                  <span
                                    key={c.id}
                                    className="px-1.5 py-0.5 rounded bg-jade-900 font-mono text-[10px] text-stone-200"
                                  >
                                    {formatCard(c)}
                                  </span>
                                ))}
                              </div>
                            );
                          })}
                        </div>
                      )}

                      <button
                        onClick={game.phase === 'MATCH_OVER' ? onRematch : onNextHand}
                        className="w-full py-2.5 rounded-xl bg-gradient-to-r from-amber-500 to-amber-400 hover:from-amber-400 hover:to-amber-300 text-jade-950 font-bold text-sm transition"
                      >
                        {game.phase === 'MATCH_OVER'
                          ? 'Play Rematch (Level 2)'
                          : 'Deal Next Hand (with Pagat Tribute)'}
                      </button>
                    </div>
                  )}
              </div>

              <div className="col-span-3 flex justify-end">{renderSeatBadge(rightSeat, 'right')}</div>
            </div>

            {/* Bottom Area: Wildcard Disambiguator + Action Controls + My Hand */}
            <div className="space-y-3 pt-2">
              {isMyTurn && game.phase === 'PLAYING' && legalInterpretations.length > 1 && (
                <div className="rounded-xl bg-amber-500/15 border border-amber-400/50 px-4 py-2.5 flex flex-wrap items-center justify-center gap-2">
                  <span className="text-xs font-bold text-amber-200">
                    Wildcard Declaration (choose combo):
                  </span>
                  {legalInterpretations.map((interp, idx) => (
                    <button
                      key={idx}
                      onClick={() => handlePlay(interp)}
                      className="px-3 py-1 rounded-lg bg-amber-400 hover:bg-amber-300 text-jade-950 font-bold text-xs transition"
                    >
                      Play as {interp.label}
                    </button>
                  ))}
                </div>
              )}

              {mySeat !== null && (
                <div className="flex flex-wrap items-center justify-between gap-2 px-2">
                  <div className="flex items-center gap-2 text-xs">
                    <span className="font-bold text-amber-200">
                      {room.seats[mySeat].name} ({SEAT_NAMES[mySeat]})
                    </span>
                    <span className="text-stone-400">· {game.myHand.length} cards</span>
                    {selectedCards.length > 0 && (
                      <span
                        className={`px-2 py-0.5 rounded-full font-semibold ${
                          legalInterpretations.length > 0
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : 'bg-rose-500/20 text-rose-300'
                        }`}
                      >
                        {legalInterpretations.length > 0
                          ? legalInterpretations[0].label
                          : anyClassification.length > 0
                          ? `${anyClassification[0].label} (cannot beat)`
                          : 'Invalid combination'}
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <div className="flex bg-jade-950/90 p-0.5 rounded-xl border border-white/15 text-[11px]">
                      {(
                        [
                          { id: 'columns', label: 'Stacked' },
                          { id: 'groups', label: 'ML Groups' },
                          { id: 'rows', label: '2-Row' },
                        ] as const
                      ).map((v) => (
                        <button
                          key={v.id}
                          onClick={() => setHandView(v.id)}
                          className={`px-2.5 py-1 rounded-lg font-semibold transition ${
                            handView === v.id
                              ? 'bg-amber-400 text-jade-950'
                              : 'text-stone-300 hover:text-white'
                          }`}
                        >
                          {v.label}
                        </button>
                      ))}
                    </div>

                    {isMyTurn && game.phase === 'PLAYING' && allLegalBeats.length > 0 && (
                      <button
                        onClick={handleCycleBeat}
                        className="px-3 py-1.5 rounded-xl bg-emerald-600/25 hover:bg-emerald-600/40 border border-emerald-400/40 text-xs text-emerald-200 font-semibold transition"
                        title="Auto-select next legal combination in your hand (Shortcut: H)"
                      >
                        Auto-Pick ({allLegalBeats.length})
                      </button>
                    )}

                    {room.allowCoachHint && isMyTurn && game.phase === 'PLAYING' && (
                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={onRequestCoach}
                          disabled={coachLoading}
                          className="px-3 py-1.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-xs text-cyan-200 font-semibold transition"
                        >
                          {coachLoading ? 'Thinking...' : 'ML Coach'}
                        </button>
                        <button
                          onClick={() => setAutoCoach((v) => !v)}
                          className={[
                            'px-2.5 py-1.5 rounded-xl border text-xs font-semibold transition',
                            autoCoach
                              ? 'bg-cyan-400 text-jade-950 border-cyan-300'
                              : 'bg-white/5 hover:bg-white/10 border-white/15 text-stone-300',
                          ].join(' ')}
                          title="Automatically run ML Coach every turn"
                        >
                          Auto {autoCoach ? 'ON' : 'OFF'}
                        </button>
                      </div>
                    )}

                    {selectedIds.size > 0 && (
                      <button
                        onClick={() => setSelectedIds(new Set())}
                        className="px-2.5 py-1.5 rounded-xl bg-stone-800/80 hover:bg-stone-700 text-xs text-stone-300 transition"
                      >
                        Clear
                      </button>
                    )}

                    {canPass && (
                      <button
                        onClick={handlePass}
                        className="px-4 py-2 rounded-xl bg-stone-800 hover:bg-stone-700 border border-white/15 text-xs font-bold text-stone-100 transition"
                      >
                        Pass (P)
                      </button>
                    )}

                    {isMyTurn && game.phase === 'PLAYING' && (
                      <button
                        onClick={() =>
                          legalInterpretations.length > 0 && handlePlay(legalInterpretations[0])
                        }
                        disabled={legalInterpretations.length === 0}
                        className="px-5 py-2 rounded-xl bg-gradient-to-r from-amber-500 to-amber-400 hover:from-amber-400 hover:to-amber-300 disabled:opacity-35 text-jade-950 font-bold text-xs shadow-lg transition"
                      >
                        Play {legalInterpretations.length === 1 ? legalInterpretations[0].label : 'Cards'}
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* My Hand Display — 3 spacious, 100%-readable views */}
              <div className="pt-3 pb-2 px-2 overflow-x-auto">
                {handView === 'columns' && (
                  <div className="flex items-end justify-center gap-1.5 sm:gap-2 min-w-max mx-auto px-1">
                    {handColumns.map((col) => {
                      const isBombCol = col.cards.length >= 4 && col.rank <= 14;
                      return (
                        <div key={col.rank} className="flex flex-col items-center">
                          <div className="flex flex-col items-center">
                            {col.cards.map((card, idx) => {
                              const isHighlighted =
                                tributeLegalIds.has(card.id) ||
                                (coachAdvice?.recommended.combo?.cards.some((c) => c.id === card.id) ??
                                  false);
                              return (
                                <PlayingCard
                                  key={card.id}
                                  card={card}
                                  level={game.currentLevel}
                                  layout="stack"
                                  stackIndex={idx}
                                  selected={selectedIds.has(card.id)}
                                  highlighted={isHighlighted}
                                  onClick={() => toggleCard(card)}
                                />
                              );
                            })}
                          </div>
                          {/* Column count pill: click to select/deselect entire rank group in 1 tap! */}
                          <button
                            type="button"
                            onClick={() => toggleColumn(col.cards)}
                            title={`Select all ${col.cards.length} ${formatRank(col.rank)}s`}
                            className={[
                              'mt-1.5 px-2 py-0.5 rounded-full font-mono text-[10px] font-bold border transition',
                              isBombCol
                                ? 'bg-amber-500/25 border-amber-400 text-amber-200 hover:bg-amber-400/40'
                                : 'bg-jade-950/80 border-white/15 text-stone-300 hover:border-amber-400/50 hover:text-white',
                            ].join(' ')}
                          >
                            {formatRank(col.rank)}
                            {col.cards.length > 1 ? ` ×${col.cards.length}` : ''}
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}

                {handView === 'groups' && (
                  <div className="flex flex-wrap items-end justify-center gap-3 px-1">
                    {handPartitionGroups.map((g, gi) => (
                      <div
                        key={gi}
                        className="rounded-xl bg-jade-950/65 border border-white/10 p-2 flex flex-col items-center gap-1.5"
                      >
                        <div className="flex items-end">
                          {g.cards.map((card, idx) => {
                            const isHighlighted =
                              tributeLegalIds.has(card.id) ||
                              (coachAdvice?.recommended.combo?.cards.some((c) => c.id === card.id) ??
                                false);
                            return (
                              <PlayingCard
                                key={card.id}
                                card={card}
                                level={game.currentLevel}
                                size="md"
                                overlap={idx > 0}
                                overlapPx={18}
                                selected={selectedIds.has(card.id)}
                                highlighted={isHighlighted}
                                onClick={() => toggleCard(card)}
                              />
                            );
                          })}
                        </div>
                        <button
                          type="button"
                          onClick={() => toggleColumn(g.cards)}
                          className={`text-[10px] font-bold px-2 py-0.5 rounded-full border transition ${
                            g.bombTier > 0
                              ? 'bg-amber-500/20 border-amber-400/60 text-amber-200 hover:bg-amber-400/35'
                              : 'bg-white/5 border-white/15 text-stone-300 hover:border-amber-400/40 hover:text-white'
                          }`}
                        >
                          {g.label}
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                {handView === 'rows' && (
                  <div className="flex flex-col items-center gap-3">
                    {(() => {
                      const mid = Math.ceil(myHandSorted.length / 2);
                      const rows =
                        myHandSorted.length > 14
                          ? [myHandSorted.slice(0, mid), myHandSorted.slice(mid)]
                          : [myHandSorted];
                      return rows.map((row, rIdx) => (
                        <div key={rIdx} className="flex items-end justify-center flex-wrap gap-1">
                          {row.map((card) => {
                            const isHighlighted =
                              tributeLegalIds.has(card.id) ||
                              (coachAdvice?.recommended.combo?.cards.some((c) => c.id === card.id) ??
                                false);
                            return (
                              <PlayingCard
                                key={card.id}
                                card={card}
                                level={game.currentLevel}
                                size="md"
                                selected={selectedIds.has(card.id)}
                                highlighted={isHighlighted}
                                onClick={() => toggleCard(card)}
                              />
                            );
                          })}
                        </div>
                      ));
                    })()}
                  </div>
                )}
              </div>

              {/* Subtle keyboard shortcut legend */}
              <div className="flex items-center justify-center gap-3 text-[10px] text-stone-400/75">
                <span className="flex items-center gap-1">
                  <Keyboard className="w-3 h-3" /> Shortcuts:
                </span>
                <span><kbd className="px-1 rounded bg-white/10">H</kbd> Auto-Pick Beat</span>
                <span><kbd className="px-1 rounded bg-white/10">Space</kbd> Play</span>
                <span><kbd className="px-1 rounded bg-white/10">P</kbd> Pass</span>
                <span><kbd className="px-1 rounded bg-white/10">Esc</kbd> Clear</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right Sidebar: ML Coach + Tabbed Chat / Play Log / Match Scoreboard */}
        {sidebarVisible && (
          <div className="lg:col-span-4 space-y-4">
            {coachAdvice ? (
              <div className="rounded-2xl border border-cyan-400/40 bg-jade-950/90 p-4 space-y-3 shadow-xl">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-cyan-300 text-xs font-bold uppercase tracking-wider min-w-0">
                      <Brain className="w-4 h-4 shrink-0" />
                      <span className="truncate">ML Strategy Coach</span>
                      <ModelVersionPill
                        modelInfo={modelInfo}
                        fallbackArchitecture={coachAdvice.modelInfo.architecture}
                      />
                    </div>
                    <button
                      onClick={() => setAutoCoach((v) => !v)}
                      className={[
                        'px-2 py-0.5 rounded-md text-[10px] font-mono font-semibold border transition shrink-0',
                        autoCoach
                          ? 'bg-cyan-500/25 border-cyan-400/50 text-cyan-200'
                          : 'bg-white/5 border-white/15 text-stone-400 hover:text-stone-200',
                      ].join(' ')}
                      title="Toggle automatic ML Coach on every turn"
                    >
                      Auto {autoCoach ? 'ON' : 'OFF'}
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-mono text-stone-400">
                      {coachAdvice.modelInfo.rolloutsRun > 0
                        ? `α–β (${coachAdvice.modelInfo.rolloutsRun})`
                        : `${liveInputDim}D Net`}{' '}
                      · {coachAdvice.modelInfo.computeMs}ms
                    </span>
                    <CoachMetricsTooltip teamLabel={myTeamLabel} align="right" compact />
                  </div>
                </div>

                <div className="space-y-2">
                  {coachAdvice.topMoves.slice(0, 4).map((m, idx) => (
                    <button
                      key={idx}
                      onClick={() => applyCoachSelection(m.combo)}
                      className={[
                        'w-full text-left rounded-xl border p-3 transition',
                        idx === 0
                          ? 'border-amber-400/60 bg-amber-400/10 hover:bg-amber-400/15'
                          : 'border-white/10 bg-white/5 hover:bg-white/10',
                      ].join(' ')}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-white">
                          #{idx + 1} {m.combo ? m.combo.label : 'PASS'}
                        </span>
                        <span className="font-mono text-xs text-emerald-300 font-bold shrink-0">
                          {(m.rolloutWinProb * 100).toFixed(0)}% W ·{' '}
                          <span
                            className={
                              m.expectedLevelGain >= 0 ? 'text-amber-300' : 'text-rose-300'
                            }
                          >
                            {m.expectedLevelGain >= 0 ? '+' : ''}
                            {m.expectedLevelGain.toFixed(2)} lv
                          </span>
                        </span>
                      </div>
                      <p className="text-[11px] text-stone-300 mt-1">{m.reasoning[0]}</p>
                      {m.combo !== null && (
                        <PostMoveRestructurePreview
                          before={coachAdvice.handPartition}
                          after={m.postMovePartition}
                          playedCombo={m.combo}
                          variant="compact"
                        />
                      )}
                    </button>
                  ))}
                </div>
              </div>
            ) : autoCoach && room.allowCoachHint && !coachTribute ? (
              <div className="rounded-2xl border border-cyan-400/30 bg-jade-950/85 p-4 space-y-2 shadow-xl">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-cyan-300 text-xs font-bold uppercase tracking-wider min-w-0">
                    <Brain className="w-4 h-4 shrink-0" />
                    <span className="truncate">ML Strategy Coach</span>
                    <ModelVersionPill modelInfo={modelInfo} />
                  </div>
                  <button
                    onClick={() => setAutoCoach(false)}
                    className="px-2 py-0.5 rounded-md text-[10px] font-mono font-semibold bg-cyan-500/25 border border-cyan-400/50 text-cyan-200 hover:bg-cyan-500/35 transition shrink-0"
                  >
                    Auto ON
                  </button>
                </div>
                <p className="text-xs text-stone-300">
                  {coachLoading
                    ? `Evaluating candidate plays with ${liveModelName} (${liveVersionBadge} · ${liveInputDim}D) & exact PIMC α–β endgame search...`
                    : game.phase === 'HAND_OVER' || game.phase === 'MATCH_OVER'
                    ? 'Hand complete — Auto Coach will resume on the next deal.'
                    : `Waiting for ${room.seats[game.currentTurn].name} — Auto Coach will run automatically on your turn.`}
                </p>
              </div>
            ) : null}

            {coachTribute && (
              <div className="rounded-2xl border border-cyan-400/40 bg-jade-950/90 p-4 space-y-2.5 shadow-xl">
                <div className="flex items-center gap-2 text-cyan-300 text-xs font-bold uppercase tracking-wider">
                  <Brain className="w-4 h-4" />
                  ML Tribute Return Advisor
                </div>
                {coachTribute.slice(0, 3).map((rec, i) => (
                  <button
                    key={rec.card.id}
                    onClick={() => onTributeReturn(rec.card.id)}
                    className="w-full text-left rounded-xl border border-white/10 bg-white/5 hover:bg-amber-400/15 p-2.5 transition"
                  >
                    <div className="flex justify-between text-xs font-bold text-amber-200">
                      <span>
                        #{i + 1} Return {formatCard(rec.card)}
                      </span>
                      <span className="font-mono text-emerald-300">
                        {rec.postPartition.turns} turns
                      </span>
                    </div>
                    <p className="text-[11px] text-stone-300 mt-0.5">{rec.reasoning}</p>
                  </button>
                ))}
              </div>
            )}

            {sidebarTab !== 'closed' && (
              <div className="rounded-2xl border gold-border bg-jade-950/85 p-4 flex flex-col h-[390px]">
                <div className="flex items-center gap-1 bg-black/30 p-1 rounded-xl mb-3">
                  {(
                    [
                      { id: 'chat', label: `Chat (${chat.length})`, icon: MessageSquare },
                      { id: 'log', label: 'Plays', icon: History },
                      { id: 'score', label: `Hands (${game.matchHistory.length})`, icon: Trophy },
                    ] as const
                  ).map((t) => (
                    <button
                      key={t.id}
                      onClick={() => setSidebarTab(t.id)}
                      className={[
                        'flex-1 py-1.5 rounded-lg text-[11px] font-bold flex items-center justify-center gap-1 transition',
                        sidebarTab === t.id
                          ? 'bg-amber-400 text-jade-950'
                          : 'text-stone-300 hover:text-white',
                      ].join(' ')}
                    >
                      <t.icon className="w-3 h-3" />
                      {t.label}
                    </button>
                  ))}
                </div>

                {sidebarTab === 'chat' && (
                  <>
                    <div className="flex-1 overflow-y-auto space-y-2 pr-1 text-xs">
                      {chat.map((m) => (
                        <div key={m.id} className="rounded-lg bg-white/5 px-2.5 py-1.5">
                          <span className="font-bold text-amber-300">{m.sender}: </span>
                          <span className="text-stone-200">{m.text}</span>
                        </div>
                      ))}
                    </div>
                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        if (!chatText.trim()) return;
                        onSendChat(chatText);
                        setChatText('');
                      }}
                      className="mt-2 flex gap-1.5"
                    >
                      <input
                        type="text"
                        value={chatText}
                        onChange={(e) => setChatText(e.target.value)}
                        placeholder="Message table..."
                        className="flex-1 px-3 py-1.5 rounded-lg bg-jade-900 border border-white/15 text-xs text-white focus:outline-none focus:border-amber-400"
                      />
                      <button
                        type="submit"
                        className="p-2 rounded-lg bg-amber-400 hover:bg-amber-300 text-jade-950"
                      >
                        <Send className="w-3.5 h-3.5" />
                      </button>
                    </form>
                  </>
                )}

                {sidebarTab === 'log' && (
                  <div className="flex-1 overflow-y-auto space-y-1.5 pr-1 text-xs">
                    {game.history.length === 0 ? (
                      <div className="text-stone-400 text-center py-8">No plays yet this hand.</div>
                    ) : (
                      game.history
                        .slice()
                        .reverse()
                        .map((rec, idx) => (
                          <div
                            key={idx}
                            className="flex items-center justify-between gap-2 rounded-lg bg-white/5 px-2.5 py-1.5"
                          >
                            <div className="min-w-0">
                              <span className="text-[10px] font-mono text-stone-400 mr-1.5">
                                T{rec.trickNumber}
                              </span>
                              <span className="font-bold text-amber-200">
                                {room.seats[rec.seat].name}
                              </span>
                            </div>
                            <span
                              className={`font-mono text-[11px] truncate ${
                                rec.combo === null
                                  ? 'text-stone-400'
                                  : rec.combo.bombTier > 0
                                  ? 'text-amber-300 font-bold'
                                  : 'text-emerald-200'
                              }`}
                            >
                              {rec.combo ? rec.combo.label : 'PASS'}
                            </span>
                          </div>
                        ))
                    )}
                  </div>
                )}

                {sidebarTab === 'score' && (
                  <div className="flex-1 overflow-y-auto space-y-2 pr-1 text-xs">
                    {game.matchHistory.length === 0 ? (
                      <div className="text-stone-400 text-center py-8">
                        Completed hands will appear here across the 2 → A ladder.
                      </div>
                    ) : (
                      game.matchHistory.map((h) => (
                        <div
                          key={h.handNumber}
                          className="rounded-xl bg-white/5 border border-white/10 p-2.5 space-y-1"
                        >
                          <div className="flex justify-between font-bold">
                            <span className="text-amber-200">
                              Hand #{h.handNumber} (Lv.{formatRank(h.level)})
                            </span>
                            <span className="text-emerald-300">
                              Team {h.winnerTeam === 0 ? 'N/S' : 'E/W'} {h.winType} (+{h.promotion})
                            </span>
                          </div>
                          <div className="text-[11px] text-stone-300 font-mono">
                            After: N/S Lv.{formatRank(h.teamLevelsAfter[0])} · E/W Lv.
                            {formatRank(h.teamLevelsAfter[1])}
                          </div>
                          {h.demotionReason && (
                            <div className="text-[10px] text-rose-300">{h.demotionReason}</div>
                          )}
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
