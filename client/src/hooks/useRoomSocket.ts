import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BotDifficulty,
  BotSpeed,
  Combo,
  RoomPublicState,
  RulesConfig,
  SanitizedGameState,
  Seat,
  SolverResponse,
  TributeReturnRecommendation,
} from '@shared/types';
import { getLocalRoom, IS_STATIC_DEMO, LocalBrowserRoom } from '../lib/staticEngine';

export interface ChatMsg {
  id: string;
  sender: string;
  seat: Seat | null;
  text: string;
  timestamp: number;
}

export interface UseRoomSocketState {
  connected: boolean;
  room: RoomPublicState | null;
  game: SanitizedGameState | null;
  mySeat: Seat | null;
  myPlayerId: string;
  chat: ChatMsg[];
  error: string | null;
  coachAdvice: SolverResponse | null;
  coachTribute: TributeReturnRecommendation[] | null;
  coachLoading: boolean;
}

export function getOrCreatePlayerId(): string {
  const key = 'guandan_player_id';
  let id = sessionStorage.getItem(key);
  if (!id) {
    id = `p_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
    sessionStorage.setItem(key, id);
  }
  return id;
}

export function useRoomSocket(roomCode: string | null, playerName: string) {
  const playerIdRef = useRef<string>(getOrCreatePlayerId());
  const wsRef = useRef<WebSocket | null>(null);
  const localRoomRef = useRef<LocalBrowserRoom | null>(null);

  const [state, setState] = useState<UseRoomSocketState>({
    connected: false,
    room: null,
    game: null,
    mySeat: null,
    myPlayerId: playerIdRef.current,
    chat: [],
    error: null,
    coachAdvice: null,
    coachTribute: null,
    coachLoading: false,
  });

  useEffect(() => {
    if (!roomCode) {
      wsRef.current?.close();
      wsRef.current = null;
      localRoomRef.current?.dispose();
      localRoomRef.current = null;
      setState((prev) => ({
        ...prev,
        connected: false,
        room: null,
        game: null,
        mySeat: null,
        chat: [],
        coachAdvice: null,
        coachTribute: null,
      }));
      return;
    }

    if (IS_STATIC_DEMO) {
      const local = getLocalRoom(roomCode);
      if (!local) {
        setState((prev) => ({
          ...prev,
          connected: false,
          error: 'Live multi-device rooms require the self-hosted Node/WebSocket server. Click Play vs Computer to play in-browser!',
        }));
        return;
      }
      localRoomRef.current = local;
      setState((prev) => ({ ...prev, connected: true, error: null }));
      local.subscribe((data) => {
        if (data.type === 'ROOM_STATE') {
          setState((prev) => ({
            ...prev,
            room: data.room ?? null,
            game: data.game ?? null,
            mySeat: data.mySeat ?? null,
            chat: data.chat ?? [],
            error: null,
            coachAdvice:
              prev.game?.currentTurn !== data.game?.currentTurn ||
              prev.game?.history.length !== data.game?.history.length
                ? null
                : prev.coachAdvice,
            coachTribute:
              prev.game?.phase !== data.game?.phase ? null : prev.coachTribute,
          }));
        } else if (data.type === 'COACH_ADVICE') {
          setState((prev) => ({ ...prev, coachAdvice: data.advice ?? null, coachLoading: false }));
        } else if (data.type === 'COACH_TRIBUTE') {
          setState((prev) => ({ ...prev, coachTribute: data.recommendations ?? null, coachLoading: false }));
        } else if (data.type === 'ERROR') {
          setState((prev) => ({ ...prev, error: data.message ?? 'Error', coachLoading: false }));
        }
      });
      return () => {
        local.dispose();
        localRoomRef.current = null;
      };
    }

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws?room=${encodeURIComponent(
      roomCode.toUpperCase()
    )}&playerId=${encodeURIComponent(playerIdRef.current)}&name=${encodeURIComponent(
      playerName || 'Player'
    )}`;

    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      setState((prev) => ({ ...prev, connected: true, error: null }));
    };

    ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        if (data.type === 'ROOM_STATE') {
          setState((prev) => ({
            ...prev,
            room: data.room,
            game: data.game,
            mySeat: data.mySeat,
            chat: data.chat ?? [],
            error: null,
            // Clear stale coach advice when turn changes
            coachAdvice:
              prev.game?.currentTurn !== data.game?.currentTurn ||
              prev.game?.history.length !== data.game?.history.length
                ? null
                : prev.coachAdvice,
            coachTribute:
              prev.game?.phase !== data.game?.phase ? null : prev.coachTribute,
          }));
        } else if (data.type === 'COACH_ADVICE') {
          setState((prev) => ({
            ...prev,
            coachAdvice: data.advice,
            coachLoading: false,
          }));
        } else if (data.type === 'COACH_TRIBUTE') {
          setState((prev) => ({
            ...prev,
            coachTribute: data.recommendations,
            coachLoading: false,
          }));
        } else if (data.type === 'ERROR') {
          setState((prev) => ({
            ...prev,
            error: data.message,
            coachLoading: false,
          }));
        }
      } catch {
        // ignore malformed frames
      }
    };

    ws.onclose = () => {
      setState((prev) => ({ ...prev, connected: false }));
    };

    return () => {
      ws.close();
    };
  }, [roomCode, playerName]);

  const send = useCallback((payload: Record<string, unknown>) => {
    if (IS_STATIC_DEMO && localRoomRef.current) {
      localRoomRef.current.handleAction(payload);
      return;
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
    }
  }, []);

  const clearError = useCallback(() => {
    setState((prev) => ({ ...prev, error: null }));
  }, []);

  const clearCoach = useCallback(() => {
    setState((prev) => ({ ...prev, coachAdvice: null, coachTribute: null }));
  }, []);

  const actions = {
    claimSeat: (seat: Seat) => send({ type: 'CLAIM_SEAT', seat }),
    setSeatBot: (seat: Seat, isBot: boolean, difficulty?: BotDifficulty) =>
      send({ type: 'SET_SEAT_BOT', seat, isBot, difficulty }),
    setBotSpeed: (speed: BotSpeed) => send({ type: 'SET_BOT_SPEED', speed }),
    updateRules: (rules: Partial<RulesConfig>, allowCoachHint?: boolean) =>
      send({ type: 'UPDATE_RULES', rules, allowCoachHint }),
    startGame: () => send({ type: 'START_GAME' }),
    nextHand: () => send({ type: 'NEXT_HAND' }),
    rematch: () => send({ type: 'REMATCH' }),
    playCombo: (combo: Combo | null) => send({ type: 'PLAY_COMBO', combo }),
    tributePay: (cardId: number) => send({ type: 'TRIBUTE_PAY', cardId }),
    tributePick: (cardId: number) => send({ type: 'TRIBUTE_PICK', cardId }),
    tributeReturn: (cardId: number) => send({ type: 'TRIBUTE_RETURN', cardId }),
    tributeLead: (leaderSeat: Seat) => send({ type: 'TRIBUTE_LEAD', leaderSeat }),
    requestCoach: () => {
      setState((prev) => ({ ...prev, coachLoading: true, error: null }));
      send({ type: 'REQUEST_COACH' });
    },
    sendChat: (text: string) => send({ type: 'CHAT', text }),
    clearError,
    clearCoach,
  };

  return { ...state, actions };
}
