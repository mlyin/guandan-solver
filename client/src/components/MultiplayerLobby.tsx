import React, { useEffect, useState } from 'react';
import {
  Bot,
  Check,
  Copy,
  Crown,
  Play,
  RefreshCw,
  Settings2,
  Shield,
  UserPlus,
  Users,
} from 'lucide-react';
import {
  BotDifficulty,
  PAGAT_MAIN_RULES,
  RoomPublicState,
  RulesConfig,
  Seat,
} from '@shared/types';
import { SEAT_NAMES } from '@shared/rules';
import {
  ClientModelInfo,
  fetchClientModelInfo,
  getCachedModelInfo,
  getModelMajorVersion,
  IS_STATIC_DEMO,
} from '../lib/staticEngine';

interface OpenRoomSummary {
  roomCode: string;
  status: 'LOBBY' | 'IN_GAME';
  humanCount: number;
  openSeats: number;
  seats: { seat: Seat; name: string; isBot: boolean; connected: boolean }[];
}

interface MultiplayerLobbyProps {
  playerName: string;
  setPlayerName: (name: string) => void;
  activeRoom: RoomPublicState | null;
  mySeat: Seat | null;
  myPlayerId: string;
  onCreateSolo: (difficulty: BotDifficulty, rules: RulesConfig) => void;
  onCreateMultiplayer: (difficulty: BotDifficulty, rules: RulesConfig, allowCoach: boolean) => void;
  onJoinRoom: (code: string) => void;
  onLeaveRoom: () => void;
  onClaimSeat: (seat: Seat) => void;
  onSetSeatBot: (seat: Seat, isBot: boolean, difficulty?: BotDifficulty) => void;
  onUpdateRules: (rules: Partial<RulesConfig>, allowCoachHint?: boolean) => void;
  onStartGame: () => void;
}

export const MultiplayerLobby: React.FC<MultiplayerLobbyProps> = ({
  playerName,
  setPlayerName,
  activeRoom,
  mySeat,
  myPlayerId,
  onCreateSolo,
  onCreateMultiplayer,
  onJoinRoom,
  onLeaveRoom,
  onClaimSeat,
  onSetSeatBot,
  onUpdateRules,
  onStartGame,
}) => {
  const [joinCode, setJoinCode] = useState('');
  const [difficulty, setDifficulty] = useState<BotDifficulty>('strong');
  const [allowCoach, setAllowCoach] = useState(true);
  const [rules, setRules] = useState<RulesConfig>({ ...PAGAT_MAIN_RULES });
  const [showVariants, setShowVariants] = useState(false);
  const [openRooms, setOpenRooms] = useState<OpenRoomSummary[]>([]);
  const [copied, setCopied] = useState(false);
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

  const modelMajor = getModelMajorVersion(modelInfo);

  const fetchRooms = async () => {
    if (IS_STATIC_DEMO) return;
    try {
      const res = await fetch('/api/rooms');
      if (res.ok) {
        const data = await res.json();
        setOpenRooms(data.rooms ?? []);
      }
    } catch {
      // ignore offline
    }
  };

  useEffect(() => {
    if (!activeRoom) {
      fetchRooms();
      const iv = setInterval(fetchRooms, 6000);
      return () => clearInterval(iv);
    }
  }, [activeRoom]);

  const copyInvite = () => {
    if (!activeRoom) return;
    const url = `${window.location.origin}/?room=${activeRoom.roomCode}`;
    navigator.clipboard.writeText(url);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // --- WAITING ROOM / SEAT ASSIGNMENT VIEW ---
  if (activeRoom && activeRoom.status === 'LOBBY') {
    const isHost = activeRoom.hostPlayerId === myPlayerId;
    return (
      <div className="max-w-4xl mx-auto space-y-6">
        <div className="rounded-2xl border gold-border bg-jade-900/75 backdrop-blur-md p-6 shadow-2xl">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-amber-300/15 pb-5">
            <div>
              <div className="flex items-center gap-2 text-xs uppercase tracking-widest text-amber-300/80 font-semibold">
                <Users className="w-4 h-4" />
                Multiplayer Table Lobby
              </div>
              <h2 className="text-2xl font-display font-bold text-amber-100 mt-1 flex items-center gap-3">
                Room <span className="font-mono tracking-widest text-amber-400">{activeRoom.roomCode}</span>
              </h2>
              <p className="text-sm text-stone-300/80 mt-0.5">
                Partners sit opposite each other: <span className="text-emerald-300 font-medium">South & North</span> vs{' '}
                <span className="text-rose-300 font-medium">East & West</span>. Counterclockwise play.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={copyInvite}
                className="flex items-center gap-2 px-4 py-2 rounded-xl bg-amber-400/15 hover:bg-amber-400/25 border border-amber-400/40 text-amber-200 text-sm font-medium transition"
              >
                {copied ? <Check className="w-4 h-4 text-emerald-400" /> : <Copy className="w-4 h-4" />}
                {copied ? 'Invite Link Copied!' : 'Copy Invite Link'}
              </button>
              <button
                onClick={onLeaveRoom}
                className="px-3.5 py-2 rounded-xl bg-stone-800/70 hover:bg-stone-700/70 text-stone-300 text-sm transition"
              >
                Leave
              </button>
            </div>
          </div>

          {/* 4-seat visual grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-6">
            {activeRoom.seats.map((s) => {
              const isMe = mySeat === s.seat;
              const teamLabel = s.seat % 2 === 0 ? 'Team N/S' : 'Team E/W';
              const teamAccent = s.seat % 2 === 0 ? 'text-emerald-300 bg-emerald-500/15 border-emerald-400/30' : 'text-rose-300 bg-rose-500/15 border-rose-400/30';
              return (
                <div
                  key={s.seat}
                  className={[
                    'rounded-xl border p-4 flex flex-col justify-between gap-3 transition',
                    isMe
                      ? 'border-amber-400/60 bg-amber-400/10'
                      : 'border-white/10 bg-jade-950/60',
                  ].join(' ')}
                >
                  <div className="flex items-start justify-between">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-stone-100">{SEAT_NAMES[s.seat]}</span>
                        <span className={`text-[11px] px-2 py-0.5 rounded-full border ${teamAccent}`}>
                          {teamLabel}
                        </span>
                        {isMe && (
                          <span className="text-[11px] px-2 py-0.5 rounded-full bg-amber-400/20 text-amber-300 font-semibold">
                            You
                          </span>
                        )}
                      </div>
                      <div className="mt-1.5 flex items-center gap-2 text-sm text-stone-300">
                        {s.isBot ? (
                          <>
                            <Bot className="w-4 h-4 text-cyan-300" />
                            <span>{s.name}</span>
                            <span className="text-xs px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-200 uppercase font-mono">
                              {s.botDifficulty}
                            </span>
                          </>
                        ) : (
                          <>
                            <span
                              className={`w-2 h-2 rounded-full ${
                                s.connected ? 'bg-emerald-400' : 'bg-stone-500'
                              }`}
                            />
                            <span className="font-medium text-white">{s.name}</span>
                          </>
                        )}
                      </div>
                    </div>

                    {!isMe && (s.isBot || !s.connected) && (
                      <button
                        onClick={() => onClaimSeat(s.seat)}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 text-white text-xs font-semibold transition"
                      >
                        Sit Here
                      </button>
                    )}
                  </div>

                  {isHost && s.isBot && (
                    <div className="flex items-center gap-1.5 pt-2 border-t border-white/5">
                      <span className="text-[11px] text-stone-400 mr-1">AI Strength:</span>
                      {(['casual', 'strong', 'master'] as BotDifficulty[]).map((d) => (
                        <button
                          key={d}
                          onClick={() => onSetSeatBot(s.seat, true, d)}
                          className={[
                            'px-2 py-0.5 rounded text-[11px] capitalize transition',
                            s.botDifficulty === d
                              ? 'bg-amber-400 text-jade-950 font-bold'
                              : 'bg-white/5 text-stone-300 hover:bg-white/10',
                          ].join(' ')}
                        >
                          {d}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Room Rules & Coach Bar */}
          <div className="mt-6 rounded-xl bg-jade-950/70 border border-white/10 p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-4 text-xs text-stone-300">
              <span className="flex items-center gap-1.5 text-amber-200 font-semibold">
                <Shield className="w-4 h-4" />
                Pagat Rules: 1-2 (+{activeRoom.rules.promotion12}), 1-3 (+2), 1-4 (+1)
              </span>
              <span>
                Ace Demotion: <strong>{activeRoom.rules.aceFinishDemotes ? 'On' : 'Off'}</strong>
              </span>
              <span>
                ML Coach Hints:{' '}
                <strong className={activeRoom.allowCoachHint ? 'text-emerald-300' : 'text-stone-400'}>
                  {activeRoom.allowCoachHint ? 'Allowed' : 'Disabled'}
                </strong>
              </span>
            </div>

            <div className="flex items-center gap-3">
              {isHost && (
                <label className="flex items-center gap-2 text-xs text-stone-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={activeRoom.allowCoachHint}
                    onChange={(e) => onUpdateRules({}, e.target.checked)}
                    className="rounded accent-amber-400"
                  />
                  Allow Live ML Coach
                </label>
              )}
              {isHost ? (
                <button
                  onClick={onStartGame}
                  className="flex items-center gap-2 px-6 py-2.5 rounded-xl bg-gradient-to-r from-amber-500 to-amber-400 hover:from-amber-400 hover:to-amber-300 text-jade-950 font-bold text-sm shadow-lg shadow-amber-500/20 transition"
                >
                  <Play className="w-4 h-4 fill-current" />
                  Deal & Start Match
                </button>
              ) : (
                <span className="text-xs text-amber-200/80 italic">
                  Waiting for table host to deal...
                </span>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  // --- HOME LAUNCHER: PLAY VS COMPUTER OR MULTIPLAYER ---
  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Player Name Banner */}
      <div className="rounded-2xl border gold-border bg-jade-900/65 backdrop-blur-md p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-amber-100 tracking-wide">
            Guan Dan <span className="text-amber-400/90 font-normal text-xl ml-1">掼蛋</span>
          </h1>
          <p className="text-sm text-stone-300/85 mt-1">
            Official{' '}
            <a
              href="https://www.pagat.com/climbing/guan_dan.html"
              target="_blank"
              rel="noreferrer"
              className="text-amber-300 underline decoration-amber-400/50 hover:text-amber-200"
            >
              Pagat.com
            </a>{' '}
            rules · PyTorch Deep RL AI &amp; Strategy Calculator · Real-time Multiplayer
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs uppercase tracking-wider text-stone-400 font-semibold">
            Your Name
          </label>
          <input
            type="text"
            value={playerName}
            onChange={(e) => setPlayerName(e.target.value)}
            maxLength={20}
            placeholder="Enter nickname"
            className="px-3.5 py-2 rounded-xl bg-jade-950/90 border border-amber-400/30 text-sm text-white focus:outline-none focus:border-amber-400 w-44"
          />
        </div>
      </div>

      {/* Two primary cards: Solo vs Computer & Multiplayer Table */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Card 1: Play vs Computer */}
        <div className="rounded-2xl border gold-border bg-jade-900/70 backdrop-blur-md p-6 flex flex-col justify-between shadow-xl">
          <div>
            <div className="text-amber-300 text-xs font-bold uppercase tracking-widest">
              Instant Match vs ML Computer
            </div>
            <h2 className="text-xl font-bold text-white mt-1.5">Play Against Computer</h2>
            <p className="text-sm text-stone-300/85 mt-1">
              Sit at South with an AI partner across from two ML opponents. Includes optional Live ML Coach hints during play!
            </p>

            <div className="mt-5">
              <label className="text-xs uppercase tracking-wider text-stone-400 font-semibold block mb-2">
                Computer AI Difficulty
              </label>
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    { id: 'casual', label: 'Casual', sub: 'Soft Neural' },
                    { id: 'strong', label: 'Strong', sub: `DanZero-v${modelMajor} + α–β` },
                    { id: 'master', label: 'Master', sub: `v${modelMajor} + Deep α–β` },
                  ] as const
                ).map((d) => (
                  <button
                    key={d.id}
                    onClick={() => setDifficulty(d.id)}
                    className={[
                      'p-2.5 rounded-xl border text-left transition',
                      difficulty === d.id
                        ? 'border-amber-400 bg-amber-400/15 text-amber-100'
                        : 'border-white/10 bg-jade-950/50 text-stone-300 hover:border-white/25',
                    ].join(' ')}
                  >
                    <div className="text-sm font-bold">{d.label}</div>
                    <div className="text-[11px] opacity-75">{d.sub}</div>
                  </button>
                ))}
              </div>
            </div>
          </div>

          <button
            onClick={() => onCreateSolo(difficulty, rules)}
            className="mt-6 w-full py-3 rounded-xl bg-gradient-to-r from-amber-500 to-amber-400 hover:from-amber-400 hover:to-amber-300 text-jade-950 font-bold text-sm flex items-center justify-center gap-2 shadow-lg shadow-amber-500/20 transition"
          >
            <Play className="w-4 h-4 fill-current" />
            Deal Now vs Computer
          </button>
        </div>

        {/* Card 2: Multiplayer Room */}
        <div className="rounded-2xl border gold-border bg-jade-900/70 backdrop-blur-md p-6 flex flex-col justify-between shadow-xl">
          <div>
            <div className="flex items-center gap-2 text-emerald-300 text-xs font-bold uppercase tracking-widest">
              <Users className="w-4 h-4" />
              Play With Friends (2–4 Humans + Bots)
            </div>
            <h2 className="text-xl font-bold text-white mt-1.5">Multiplayer Table</h2>
            <p className="text-sm text-stone-300/85 mt-1">
              Open a private room and share the 6-letter code or invite link. Any unfilled seats are smoothly played by ML bots.
            </p>

            {/* Join existing code */}
            <div className="mt-5">
              <label className="text-xs uppercase tracking-wider text-stone-400 font-semibold block mb-2">
                Join by Room Code
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={joinCode}
                  onChange={(e) => setJoinCode(e.target.value.toUpperCase())}
                  placeholder="e.g. GD4K9X"
                  maxLength={8}
                  className="flex-1 px-3.5 py-2.5 rounded-xl bg-jade-950/90 border border-white/15 font-mono uppercase tracking-widest text-sm text-white focus:outline-none focus:border-emerald-400"
                />
                <button
                  onClick={() => joinCode.trim() && onJoinRoom(joinCode.trim())}
                  disabled={!joinCode.trim()}
                  className="px-4 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white font-semibold text-sm flex items-center gap-1.5 transition"
                >
                  <UserPlus className="w-4 h-4" />
                  Join
                </button>
              </div>
            </div>

            <div className="mt-4 flex items-center justify-between text-xs text-stone-300">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={allowCoach}
                  onChange={(e) => setAllowCoach(e.target.checked)}
                  className="rounded accent-amber-400"
                />
                Enable Live ML Coach in table
              </label>
              <button
                onClick={() => setShowVariants((v) => !v)}
                className="flex items-center gap-1 text-amber-300 hover:text-amber-200 font-medium"
              >
                <Settings2 className="w-3.5 h-3.5" />
                {showVariants ? 'Hide Pagat Variants' : 'Pagat Rule Variants'}
              </button>
            </div>
          </div>

          <button
            onClick={() => onCreateMultiplayer(difficulty, rules, allowCoach)}
            className="mt-6 w-full py-3 rounded-xl bg-emerald-600/90 hover:bg-emerald-500 border border-emerald-400/40 text-white font-bold text-sm flex items-center justify-center gap-2 shadow-lg transition"
          >
            <Crown className="w-4 h-4" />
            Host New Multiplayer Table
          </button>
        </div>
      </div>

      {/* Collapsible Pagat Rules & Variants Panel */}
      {showVariants && (
        <div className="rounded-2xl border gold-border bg-jade-900/75 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-amber-200 uppercase tracking-wider">
              Pagat.com Rules &amp; Optional Variants (Defaults = Official Pagat Main Rules)
            </h3>
            <button
              onClick={() => setRules({ ...PAGAT_MAIN_RULES })}
              className="text-xs text-stone-400 hover:text-amber-300 underline"
            >
              Reset to Official Pagat Main Rules
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
            <label className="flex items-center gap-2 p-2.5 rounded-xl bg-jade-950/60 border border-white/10 cursor-pointer">
              <input
                type="checkbox"
                checked={rules.promotion12 === 3}
                onChange={(e) =>
                  setRules((r) => ({ ...r, promotion12: e.target.checked ? 3 : 4 }))
                }
                className="accent-amber-400"
              />
              <span>1-2 Win promotes +3 levels (Main: +4)</span>
            </label>
            <label className="flex items-center gap-2 p-2.5 rounded-xl bg-jade-950/60 border border-white/10 cursor-pointer">
              <input
                type="checkbox"
                checked={rules.only12WinsLevelA}
                onChange={(e) =>
                  setRules((r) => ({ ...r, only12WinsLevelA: e.target.checked }))
                }
                className="accent-amber-400"
              />
              <span>Only 1-2 wins at Level A (Main: 1-2 or 1-3)</span>
            </label>
            <label className="flex items-center gap-2 p-2.5 rounded-xl bg-jade-950/60 border border-white/10 cursor-pointer">
              <input
                type="checkbox"
                checked={rules.aceFinishDemotes}
                onChange={(e) =>
                  setRules((r) => ({ ...r, aceFinishDemotes: e.target.checked }))
                }
                className="accent-amber-400"
              />
              <span>All-Aces finish demotes Level A declarer to 2</span>
            </label>
            <label className="flex items-center gap-2 p-2.5 rounded-xl bg-jade-950/60 border border-white/10 cursor-pointer">
              <input
                type="checkbox"
                checked={rules.returnTributeMaxTen}
                onChange={(e) =>
                  setRules((r) => ({ ...r, returnTributeMaxTen: e.target.checked }))
                }
                className="accent-amber-400"
              />
              <span>Return tribute must be 10 or lower</span>
            </label>
            <label className="flex items-center gap-2 p-2.5 rounded-xl bg-jade-950/60 border border-white/10 cursor-pointer">
              <input
                type="checkbox"
                checked={rules.acesHighOnly}
                onChange={(e) =>
                  setRules((r) => ({ ...r, acesHighOnly: e.target.checked }))
                }
                className="accent-amber-400"
              />
              <span>Aces high only (disallow A-2-3-4-5)</span>
            </label>
            <label className="flex items-center gap-2 p-2.5 rounded-xl bg-jade-950/60 border border-white/10 cursor-pointer">
              <input
                type="checkbox"
                checked={rules.strictWildAsSelf}
                onChange={(e) =>
                  setRules((r) => ({ ...r, strictWildAsSelf: e.target.checked }))
                }
                className="accent-amber-400"
              />
              <span>Strict wild: must stand for self if valid</span>
            </label>
          </div>
        </div>
      )}

      {/* Active Rooms Browser */}
      <div className="rounded-2xl border gold-border bg-jade-900/55 p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-bold text-stone-200 flex items-center gap-2">
            Active Tables on This Server
            <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-white/10 text-amber-300">
              {openRooms.length}
            </span>
          </h3>
          <button
            onClick={fetchRooms}
            className="text-xs text-stone-400 hover:text-amber-300 flex items-center gap-1"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>
        {openRooms.length === 0 ? (
          <p className="text-xs text-stone-400">
            No active tables yet. Host a table above or start a solo match against computer!
          </p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {openRooms.map((r) => (
              <div
                key={r.roomCode}
                className="rounded-xl border border-white/10 bg-jade-950/70 p-3.5 flex items-center justify-between"
              >
                <div>
                  <div className="font-mono font-bold text-amber-300 tracking-wider">
                    {r.roomCode}
                  </div>
                  <div className="text-xs text-stone-400 mt-0.5">
                    {r.humanCount} human · {r.openSeats} bot/open ·{' '}
                    <span className={r.status === 'LOBBY' ? 'text-emerald-300' : 'text-amber-300'}>
                      {r.status === 'LOBBY' ? 'In Lobby' : 'Playing'}
                    </span>
                  </div>
                </div>
                <button
                  onClick={() => onJoinRoom(r.roomCode)}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 text-white text-xs font-semibold transition"
                >
                  Join
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
