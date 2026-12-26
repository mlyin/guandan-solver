import React, { useEffect, useState } from 'react';
import { BookOpen, Calculator, Spade } from 'lucide-react';
import { BotDifficulty, RulesConfig, SanitizedGameState, Seat } from '@shared/types';
import { getOrCreatePlayerId, useRoomSocket } from './hooks/useRoomSocket';
import { createLocalRoom, IS_STATIC_DEMO } from './lib/staticEngine';
import { MultiplayerLobby } from './components/MultiplayerLobby';
import { GameTable } from './components/GameTable';
import { StrategyCalculator } from './components/StrategyCalculator';
import { RulesAndModelLab } from './components/RulesAndModelLab';

type ActiveTab = 'play' | 'calculator' | 'lab';

export default function App() {
  const [tab, setTab] = useState<ActiveTab>('play');
  const [playerName, setPlayerName] = useState<string>(() => {
    return localStorage.getItem('guandan_player_name') || 'Player';
  });
  const [roomCode, setRoomCode] = useState<string | null>(() => {
    const params = new URLSearchParams(window.location.search);
    const code = params.get('room');
    return code ? code.toUpperCase() : null;
  });

  const [importedCalcState, setImportedCalcState] = useState<{
    hand: SanitizedGameState['myHand'];
    level: SanitizedGameState['currentLevel'];
    seat: Seat;
    handCounts: [number, number, number, number];
    lastCombo: SanitizedGameState['lastCombo'];
    lastComboSeat: SanitizedGameState['lastComboSeat'];
    playedCards: SanitizedGameState['playedCards'];
    finishOrder: SanitizedGameState['finishOrder'];
  } | null>(null);

  useEffect(() => {
    localStorage.setItem('guandan_player_name', playerName);
  }, [playerName]);

  const socket = useRoomSocket(roomCode, playerName);

  const handleCreateSolo = async (difficulty: BotDifficulty, rules: RulesConfig) => {
    if (IS_STATIC_DEMO) {
      const room = createLocalRoom({
        playerId: getOrCreatePlayerId(),
        playerName: playerName || 'Player',
        difficulty,
        rules,
        allowCoachHint: true,
        soloQuickStart: true,
      });
      setRoomCode(room.roomCode);
      return;
    }
    const res = await fetch('/api/rooms', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        hostPlayerId: getOrCreatePlayerId(),
        hostName: playerName || 'Player',
        botDifficulty: difficulty,
        rules,
        allowCoachHint: true,
        soloQuickStart: true,
      }),
    });
    const data = await res.json();
    if (res.ok && data.room?.roomCode) {
      setRoomCode(data.room.roomCode);
      window.history.replaceState({}, '', `/?room=${data.room.roomCode}`);
    }
  };

  const handleCreateMultiplayer = async (
    difficulty: BotDifficulty,
    rules: RulesConfig,
    allowCoachHint: boolean
  ) => {
    if (IS_STATIC_DEMO) {
      const room = createLocalRoom({
        playerId: getOrCreatePlayerId(),
        playerName: playerName || 'Player',
        difficulty,
        rules,
        allowCoachHint,
        soloQuickStart: false,
      });
      setRoomCode(room.roomCode);
      return;
    }
    const res = await fetch('/api/rooms', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        hostPlayerId: getOrCreatePlayerId(),
        hostName: playerName || 'Player',
        botDifficulty: difficulty,
        rules,
        allowCoachHint,
        soloQuickStart: false,
      }),
    });
    const data = await res.json();
    if (res.ok && data.room?.roomCode) {
      setRoomCode(data.room.roomCode);
      window.history.replaceState({}, '', `/?room=${data.room.roomCode}`);
    }
  };

  const handleJoinRoom = (code: string) => {
    const clean = code.toUpperCase();
    setRoomCode(clean);
    if (!IS_STATIC_DEMO) {
      window.history.replaceState({}, '', `/?room=${clean}`);
    }
  };

  const handleLeaveRoom = () => {
    setRoomCode(null);
    if (!IS_STATIC_DEMO) {
      window.history.replaceState({}, '', '/');
    }
  };

  const handleSendToCalculator = (game: SanitizedGameState) => {
    if (game.mySeat === null) return;
    setImportedCalcState({
      hand: game.myHand,
      level: game.currentLevel,
      seat: game.mySeat,
      handCounts: game.handCounts,
      lastCombo: game.lastCombo,
      lastComboSeat: game.lastComboSeat,
      playedCards: game.playedCards,
      finishOrder: game.finishOrder,
    });
    setTab('calculator');
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-amber-400/20 bg-[#031610]/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-amber-400 to-rose-700 flex items-center justify-center text-jade-950 font-display font-bold shadow">
              掼
            </div>
            <div className="leading-tight">
              <div className="font-display font-bold text-amber-100 text-sm sm:text-base tracking-wide">
                Guan Dan Solver
              </div>
              <div className="text-[10px] text-amber-300/70 hidden sm:block">
                Pagat Rules · PyTorch RL · Multiplayer
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 bg-jade-950/90 p-1 rounded-xl border border-white/10">
            <button
              onClick={() => setTab('play')}
              className={[
                'flex items-center gap-1.5 px-3 sm:px-4 py-1.5 rounded-lg text-xs font-bold transition',
                tab === 'play'
                  ? 'bg-amber-400 text-jade-950 shadow'
                  : 'text-stone-300 hover:text-white',
              ].join(' ')}
            >
              <Spade className="w-3.5 h-3.5" />
              <span>Play Table</span>
              {socket.room && (
                <span className="ml-1 w-1.5 h-1.5 rounded-full bg-emerald-500" />
              )}
            </button>

            <button
              onClick={() => setTab('calculator')}
              className={[
                'flex items-center gap-1.5 px-3 sm:px-4 py-1.5 rounded-lg text-xs font-bold transition',
                tab === 'calculator'
                  ? 'bg-amber-400 text-jade-950 shadow'
                  : 'text-stone-300 hover:text-white',
              ].join(' ')}
            >
              <Calculator className="w-3.5 h-3.5" />
              <span>ML Calculator</span>
            </button>

            <button
              onClick={() => setTab('lab')}
              className={[
                'flex items-center gap-1.5 px-3 sm:px-4 py-1.5 rounded-lg text-xs font-bold transition',
                tab === 'lab'
                  ? 'bg-amber-400 text-jade-950 shadow'
                  : 'text-stone-300 hover:text-white',
              ].join(' ')}
            >
              <BookOpen className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Rules &amp; ML Lab</span>
              <span className="sm:hidden">Rules</span>
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 px-3 sm:px-6 py-5">
        {tab === 'play' && (
          <>
            {socket.room && socket.room.status === 'IN_GAME' && socket.game ? (
              <GameTable
                room={socket.room}
                game={socket.game}
                mySeat={socket.mySeat}
                myPlayerId={socket.myPlayerId}
                chat={socket.chat}
                coachAdvice={socket.coachAdvice}
                coachTribute={socket.coachTribute}
                coachLoading={socket.coachLoading}
                error={socket.error}
                onPlayCombo={socket.actions.playCombo}
                onTributePay={socket.actions.tributePay}
                onTributePick={socket.actions.tributePick}
                onTributeReturn={socket.actions.tributeReturn}
                onTributeLead={socket.actions.tributeLead}
                onNextHand={socket.actions.nextHand}
                onRematch={socket.actions.rematch}
                onRequestCoach={socket.actions.requestCoach}
                onSendChat={socket.actions.sendChat}
                onSetBotSpeed={socket.actions.setBotSpeed}
                onSetSeatBot={socket.actions.setSeatBot}
                onClaimSeat={socket.actions.claimSeat}
                onSendToCalculator={handleSendToCalculator}
                onLeaveRoom={handleLeaveRoom}
                onClearError={socket.actions.clearError}
              />
            ) : (
              <MultiplayerLobby
                playerName={playerName}
                setPlayerName={setPlayerName}
                activeRoom={socket.room}
                mySeat={socket.mySeat}
                myPlayerId={socket.myPlayerId}
                onCreateSolo={handleCreateSolo}
                onCreateMultiplayer={handleCreateMultiplayer}
                onJoinRoom={handleJoinRoom}
                onLeaveRoom={handleLeaveRoom}
                onClaimSeat={socket.actions.claimSeat}
                onSetSeatBot={socket.actions.setSeatBot}
                onUpdateRules={socket.actions.updateRules}
                onStartGame={socket.actions.startGame}
              />
            )}
          </>
        )}

        {tab === 'calculator' && (
          <StrategyCalculator
            importedContext={importedCalcState}
            onClearImport={() => setImportedCalcState(null)}
          />
        )}

        {tab === 'lab' && <RulesAndModelLab />}
      </main>
    </div>
  );
}
