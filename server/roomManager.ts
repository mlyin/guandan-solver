import WebSocket from 'ws';
import {
  BotDifficulty,
  BotSpeed,
  Combo,
  GameState,
  PAGAT_MAIN_RULES,
  RoomPublicState,
  RulesConfig,
  SanitizedGameState,
  Seat,
  SeatConfig,
} from '../shared/types.js';
import {
  getLegalTributeCards,
  SEAT_NAMES,
} from '../shared/rules.js';
import {
  applyPlay,
  createMatch,
  dealNextHand,
  submitTributeLeadChoice,
  submitTributePay,
  submitTributePick,
  submitTributeReturn,
} from '../shared/gameEngine.js';
import {
  chooseBotMove,
  estimateLiveWinProbNS,
  recommendTributeReturn,
  solvePosition,
} from '../shared/ml/solver.js';

export interface ChatMessage {
  id: string;
  sender: string;
  seat: Seat | null;
  text: string;
  timestamp: number;
}

interface ConnectedClient {
  ws: WebSocket;
  playerId: string;
  name: string;
  seat: Seat | null;
}

interface RoomInstance {
  publicState: RoomPublicState;
  game: GameState | null;
  clients: Map<string, ConnectedClient>;
  chat: ChatMessage[];
  botTimer: NodeJS.Timeout | null;
}

function generateRoomCode(): string {
  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  let out = '';
  for (let i = 0; i < 6; i++) {
    out += chars[Math.floor(Math.random() * chars.length)];
  }
  return out;
}

function defaultSeats(hostId: string, hostName: string, difficulty: BotDifficulty): [SeatConfig, SeatConfig, SeatConfig, SeatConfig] {
  return [
    {
      seat: 0,
      name: hostName || 'Player (South)',
      isBot: false,
      botDifficulty: difficulty,
      connected: false,
      playerId: hostId,
    },
    {
      seat: 1,
      name: 'East Bot',
      isBot: true,
      botDifficulty: difficulty,
      connected: true,
      playerId: null,
    },
    {
      seat: 2,
      name: 'North Partner Bot',
      isBot: true,
      botDifficulty: difficulty,
      connected: true,
      playerId: null,
    },
    {
      seat: 3,
      name: 'West Bot',
      isBot: true,
      botDifficulty: difficulty,
      connected: true,
      playerId: null,
    },
  ];
}

export class RoomManager {
  private rooms = new Map<string, RoomInstance>();

  public listPublicRooms() {
    const out = [];
    for (const r of this.rooms.values()) {
      const humanCount = r.publicState.seats.filter((s) => !s.isBot && s.playerId !== null).length;
      const openSeats = r.publicState.seats.filter((s) => s.isBot || s.playerId === null).length;
      out.push({
        roomCode: r.publicState.roomCode,
        status: r.publicState.status,
        humanCount,
        openSeats,
        createdAt: r.publicState.createdAt,
        seats: r.publicState.seats.map((s) => ({
          seat: s.seat,
          name: s.name,
          isBot: s.isBot,
          connected: s.connected,
        })),
      });
    }
    return out.sort((a, b) => b.createdAt - a.createdAt);
  }

  public createRoom(opts: {
    hostPlayerId: string;
    hostName: string;
    botDifficulty?: BotDifficulty;
    rules?: Partial<RulesConfig>;
    allowCoachHint?: boolean;
    soloQuickStart?: boolean;
  }): RoomPublicState {
    let code = generateRoomCode();
    while (this.rooms.has(code)) code = generateRoomCode();

    const difficulty = opts.botDifficulty ?? 'strong';
    const rules: RulesConfig = { ...PAGAT_MAIN_RULES, ...(opts.rules ?? {}) };
    const publicState: RoomPublicState = {
      roomCode: code,
      hostPlayerId: opts.hostPlayerId,
      status: 'LOBBY',
      seats: defaultSeats(opts.hostPlayerId, opts.hostName, difficulty),
      rules,
      allowCoachHint: opts.allowCoachHint ?? true,
      botSpeed: 'normal',
      createdAt: Date.now(),
    };

    const instance: RoomInstance = {
      publicState,
      game: null,
      clients: new Map(),
      chat: [
        {
          id: `sys_${Date.now()}`,
          sender: 'Table Host',
          seat: null,
          text: `Table ${code} opened under official Pagat.com Guan Dan rules. Share code ${code} to invite friends!`,
          timestamp: Date.now(),
        },
      ],
      botTimer: null,
    };

    if (opts.soloQuickStart) {
      publicState.status = 'IN_GAME';
      instance.game = createMatch(rules, Math.random, code);
    }

    this.rooms.set(code, instance);
    return publicState;
  }

  public getRoom(code: string): RoomInstance | undefined {
    return this.rooms.get(code.toUpperCase());
  }

  public handleConnect(
    ws: WebSocket,
    roomCode: string,
    playerId: string,
    playerName: string
  ) {
    const room = this.rooms.get(roomCode.toUpperCase());
    if (!room) {
      this.send(ws, { type: 'ERROR', message: `Room ${roomCode} not found.` });
      return;
    }

    // Reconnect to existing seat if playerId matches
    let assignedSeat: Seat | null = null;
    for (const sc of room.publicState.seats) {
      if (sc.playerId === playerId) {
        sc.connected = true;
        if (playerName) sc.name = playerName;
        assignedSeat = sc.seat;
        break;
      }
    }

    // Otherwise claim an open seat or replace a bot if in LOBBY (or replace bot if seat empty)
    if (assignedSeat === null) {
      const openSeat = room.publicState.seats.find((s) => !s.isBot && s.playerId === null);
      const botSeat =
        room.publicState.status === 'LOBBY'
          ? room.publicState.seats.find((s) => s.isBot)
          : undefined;
      const target = openSeat ?? botSeat;
      if (target) {
        target.isBot = false;
        target.playerId = playerId;
        target.name = playerName || `Player (${SEAT_NAMES[target.seat]})`;
        target.connected = true;
        assignedSeat = target.seat;
      }
    }

    room.clients.set(playerId, {
      ws,
      playerId,
      name: playerName || 'Guest',
      seat: assignedSeat,
    });

    this.broadcastRoomState(room);

    // Kick off bot turns if game is already running
    if (room.game) {
      this.scheduleBotIfNeeded(room);
    }
  }

  public handleDisconnect(roomCode: string, playerId: string) {
    const room = this.rooms.get(roomCode.toUpperCase());
    if (!room) return;
    room.clients.delete(playerId);
    for (const sc of room.publicState.seats) {
      if (sc.playerId === playerId) {
        sc.connected = false;
      }
    }
    this.broadcastRoomState(room);
  }

  public handleMessage(roomCode: string, playerId: string, msg: any) {
    const room = this.rooms.get(roomCode.toUpperCase());
    if (!room) return;
    const client = room.clients.get(playerId);
    if (!client) return;

    try {
      switch (msg.type) {
        case 'CLAIM_SEAT': {
          const targetSeat = msg.seat as Seat;
          if (targetSeat < 0 || targetSeat > 3) return;
          const seatCfg = room.publicState.seats[targetSeat];
          if (room.publicState.status === 'IN_GAME' && !seatCfg.isBot && seatCfg.connected && seatCfg.playerId !== playerId) {
            throw new Error('Seat is occupied by another connected player.');
          }
          // Vacate previous seat back to bot
          if (client.seat !== null && client.seat !== targetSeat) {
            const old = room.publicState.seats[client.seat];
            if (old.playerId === playerId) {
              old.isBot = true;
              old.playerId = null;
              old.name = `${SEAT_NAMES[old.seat]} Bot`;
              old.connected = true;
            }
          }
          seatCfg.isBot = false;
          seatCfg.playerId = playerId;
          seatCfg.name = client.name || `Player (${SEAT_NAMES[targetSeat]})`;
          seatCfg.connected = true;
          client.seat = targetSeat;
          this.broadcastRoomState(room);
          if (room.game) this.scheduleBotIfNeeded(room);
          break;
        }

        case 'SET_SEAT_BOT': {
          if (room.publicState.hostPlayerId !== playerId) {
            throw new Error('Only room host can configure bot seats.');
          }
          const seat = msg.seat as Seat;
          const sc = room.publicState.seats[seat];
          if (msg.isBot) {
            if (sc.playerId && room.clients.has(sc.playerId)) {
              room.clients.get(sc.playerId)!.seat = null;
            }
            sc.isBot = true;
            sc.playerId = null;
            sc.connected = true;
            sc.botDifficulty = (msg.difficulty as BotDifficulty) ?? sc.botDifficulty;
            sc.name = `${SEAT_NAMES[seat]} Bot`;
          } else {
            sc.botDifficulty = (msg.difficulty as BotDifficulty) ?? sc.botDifficulty;
          }
          this.broadcastRoomState(room);
          if (room.game) this.scheduleBotIfNeeded(room);
          break;
        }

        case 'SET_BOT_SPEED': {
          const speed = msg.speed as BotSpeed;
          if (speed === 'slow' || speed === 'normal' || speed === 'fast') {
            room.publicState.botSpeed = speed;
            this.broadcastRoomState(room);
          }
          break;
        }

        case 'UPDATE_RULES': {
          if (room.publicState.hostPlayerId !== playerId) {
            throw new Error('Only room host can update rules.');
          }
          if (room.publicState.status !== 'LOBBY') {
            throw new Error('Cannot change rules mid-match.');
          }
          room.publicState.rules = { ...room.publicState.rules, ...(msg.rules ?? {}) };
          if (typeof msg.allowCoachHint === 'boolean') {
            room.publicState.allowCoachHint = msg.allowCoachHint;
          }
          this.broadcastRoomState(room);
          break;
        }

        case 'START_GAME': {
          if (room.publicState.hostPlayerId !== playerId) {
            throw new Error('Only room host can start the match.');
          }
          room.publicState.status = 'IN_GAME';
          room.game = createMatch(room.publicState.rules, Math.random, room.publicState.roomCode);
          this.pushChat(room, 'Table Host', null, 'New Guan Dan match started at Level 2!');
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'NEXT_HAND': {
          if (!room.game || room.game.phase !== 'HAND_OVER') return;
          room.game = dealNextHand(room.game);
          this.pushChat(
            room,
            'Table Host',
            null,
            `Hand #${room.game.handNumber} dealt at Level ${room.game.currentLevel === 14 ? 'A' : room.game.currentLevel}.`
          );
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'REMATCH': {
          room.game = createMatch(room.publicState.rules, Math.random, room.publicState.roomCode);
          this.pushChat(room, 'Table Host', null, 'Rematch started from Level 2!');
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'PLAY_COMBO': {
          if (!room.game || client.seat === null) return;
          const combo = (msg.combo as Combo | null) ?? null;
          room.game = applyPlay(room.game, client.seat, combo);
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'TRIBUTE_PAY': {
          if (!room.game || client.seat === null) return;
          room.game = submitTributePay(room.game, client.seat, Number(msg.cardId));
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'TRIBUTE_PICK': {
          if (!room.game || client.seat === null) return;
          room.game = submitTributePick(room.game, client.seat, Number(msg.cardId));
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'TRIBUTE_RETURN': {
          if (!room.game || client.seat === null) return;
          room.game = submitTributeReturn(room.game, client.seat, Number(msg.cardId));
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'TRIBUTE_LEAD': {
          if (!room.game || client.seat === null) return;
          room.game = submitTributeLeadChoice(room.game, client.seat, Number(msg.leaderSeat) as Seat);
          this.broadcastRoomState(room);
          this.scheduleBotIfNeeded(room);
          break;
        }

        case 'REQUEST_COACH': {
          if (!room.game || client.seat === null) return;
          if (!room.publicState.allowCoachHint) {
            throw new Error('ML Coach hints are disabled in this room.');
          }
          const seat = client.seat;
          if (room.game.phase === 'PLAYING' && room.game.currentTurn === seat) {
            const solved = solvePosition({
              seat,
              hand: room.game.hands[seat],
              level: room.game.currentLevel,
              handCounts: [
                room.game.hands[0].length,
                room.game.hands[1].length,
                room.game.hands[2].length,
                room.game.hands[3].length,
              ],
              lastCombo: room.game.lastCombo,
              lastComboSeat: room.game.lastComboSeat,
              playedCards: room.game.playedCards,
              finishOrder: room.game.finishOrder,
              history: room.game.history,
              rules: room.game.rules,
              rollouts: 14,
            });
            this.send(client.ws, { type: 'COACH_ADVICE', advice: solved });
          } else if (room.game.phase === 'TRIBUTE_RETURN' && room.game.tribute) {
            const rec = room.game.tribute.paid.find((p) => p.toSeat === seat);
            if (rec) {
              const recs = recommendTributeReturn(
                room.game.hands[seat],
                rec.card.id,
                room.game.currentLevel,
                room.game.rules
              );
              this.send(client.ws, { type: 'COACH_TRIBUTE', recommendations: recs });
            }
          }
          break;
        }

        case 'CHAT': {
          const text = String(msg.text ?? '').trim().slice(0, 240);
          if (!text) return;
          this.pushChat(room, client.name, client.seat, text);
          this.broadcastRoomState(room);
          break;
        }
      }
    } catch (err: any) {
      this.send(client.ws, {
        type: 'ERROR',
        message: err?.message ?? 'Action failed.',
      });
    }
  }

  private scheduleBotIfNeeded(room: RoomInstance) {
    if (room.botTimer) {
      clearTimeout(room.botTimer);
      room.botTimer = null;
    }
    const g = room.game;
    if (!g) return;
    if (g.phase === 'HAND_OVER' || g.phase === 'MATCH_OVER') return;

    const activeSeat = g.currentTurn;
    const seatCfg = room.publicState.seats[activeSeat];
    if (!seatCfg.isBot) return;

    const speedMap: Record<BotSpeed, number> = {
      slow: 1250,
      normal: 720,
      fast: 260,
    };
    const delayMs = speedMap[room.publicState.botSpeed] ?? 720;
    room.botTimer = setTimeout(() => {
      room.botTimer = null;
      this.executeBotStep(room, activeSeat, seatCfg.botDifficulty);
    }, delayMs);
  }

  private executeBotStep(room: RoomInstance, seat: Seat, difficulty: BotDifficulty) {
    const g = room.game;
    if (!g || g.currentTurn !== seat) return;

    try {
      if (g.phase === 'TRIBUTE_PAY') {
        const legal = getLegalTributeCards(g.hands[seat], g.currentLevel);
        room.game = submitTributePay(g, seat, legal[0].id);
      } else if (g.phase === 'TRIBUTE_PICK' && g.tribute) {
        room.game = submitTributePick(g, seat, g.tribute.paid[0].card.id);
      } else if (g.phase === 'TRIBUTE_RETURN' && g.tribute) {
        const received = g.tribute.paid.find((p) => p.toSeat === seat)!;
        const recs = recommendTributeReturn(g.hands[seat], received.card.id, g.currentLevel, g.rules);
        room.game = submitTributeReturn(g, seat, recs[0].card.id);
      } else if (g.phase === 'TRIBUTE_LEAD_CHOICE' && g.tribute) {
        room.game = submitTributeLeadChoice(g, seat, g.tribute.liableSeats[0]);
      } else if (g.phase === 'PLAYING') {
        const move = chooseBotMove(g, seat, difficulty);
        room.game = applyPlay(g, seat, move);
      }
      this.broadcastRoomState(room);
      this.scheduleBotIfNeeded(room);
    } catch (err) {
      console.error('[BotError]', err);
    }
  }

  private pushChat(room: RoomInstance, sender: string, seat: Seat | null, text: string) {
    room.chat.push({
      id: `m_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      sender,
      seat,
      text,
      timestamp: Date.now(),
    });
    if (room.chat.length > 60) {
      room.chat = room.chat.slice(-60);
    }
  }

  private sanitizeGame(game: GameState, viewerSeat: Seat | null): SanitizedGameState {
    const { hands, ...rest } = game;
    const revealAll = game.phase === 'HAND_OVER' || game.phase === 'MATCH_OVER';
    return {
      ...rest,
      mySeat: viewerSeat,
      myHand: viewerSeat !== null ? hands[viewerSeat] : [],
      handCounts: [hands[0].length, hands[1].length, hands[2].length, hands[3].length],
      liveWinProbNS: estimateLiveWinProbNS(game),
      revealedHands: revealAll
        ? [hands[0], hands[1], hands[2], hands[3]]
        : [null, null, null, null],
    };
  }

  private broadcastRoomState(room: RoomInstance) {
    for (const client of room.clients.values()) {
      this.send(client.ws, {
        type: 'ROOM_STATE',
        room: room.publicState,
        mySeat: client.seat,
        myPlayerId: client.playerId,
        game: room.game ? this.sanitizeGame(room.game, client.seat) : null,
        chat: room.chat,
      });
    }
  }

  private send(ws: WebSocket, payload: unknown) {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }
}
