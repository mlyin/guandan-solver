import {
  BotDifficulty,
  BotSpeed,
  Card,
  Combo,
  GameState,
  LevelRank,
  PAGAT_MAIN_RULES,
  PlayRecord,
  RoomPublicState,
  RulesConfig,
  SanitizedGameState,
  Seat,
  SeatConfig,
  SolverResponse,
  TributeReturnRecommendation,
} from '@shared/types';
import { getLegalTributeCards, SEAT_NAMES } from '@shared/rules';
import {
  applyPlay,
  createMatch,
  dealNextHand,
  submitTributeLeadChoice,
  submitTributePay,
  submitTributePick,
  submitTributeReturn,
} from '@shared/gameEngine';
import { ModelWeightsFile } from '@shared/ml/neuralNet';
import {
  chooseBotMove,
  estimateLiveWinProbNS,
  getNeuralNet,
  recommendTributeReturn,
  setNeuralNetWeights,
  solvePosition,
} from '@shared/ml/solver';

export const IS_STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === 'true';

export const EXPLAINER_VIDEO_URL = IS_STATIC_DEMO
  ? '../../media/guandan-solver/GuanDan_AI_3Blue1Brown_Episode.mp4'
  : '/api/explainer-video';

export interface ClientModelBenchmark {
  gamesPlayed: number;
  winRateVsGreedy: number;
  gamesVsGreedy?: number;
  avgLevelGainVsGreedy?: number;
  winRateVsHeuristic: number;
  avgLevelGainVsHeuristic: number;
  doubleWinRateVsHeuristic: number;
  winRateVsV3?: number;
  avgLevelGainVsV3?: number;
  winRateVsV4?: number;
  avgLevelGainVsV4?: number;
  gamesVsV4?: number;
  winRateVsV5?: number;
  avgLevelGainVsV5?: number;
  gamesVsV5?: number;
  winRateVsV5Master?: number;
  avgLevelGainVsV5Master?: number;
  gamesVsV5Master?: number;
  eloGainVsV5Master?: number;
  winRateVsMaster?: number;
  avgLevelGainVsMaster?: number;
  gamesVsMaster?: number;
  eloGainVsMaster?: number;
  auditGames?: number;
  auditBlunders?: number;
  avgComputeMs?: number;
}

export interface ClientModelInfo {
  version: string;
  architecture: string;
  inputDim: number;
  hiddenDim: number;
  trainedEpisodes: number;
  trainingSamples: number;
  trainedAt: string;
  benchmark: ClientModelBenchmark;
  trainingHistory: {
    episode: number;
    valueLoss: number;
    outcomeLoss: number;
    winRateVsHeuristic: number;
    avgLevelGainVsHeuristic: number;
  }[];
}

const BUILD_ID = typeof __BUILD_ID__ !== 'undefined' ? __BUILD_ID__ : Date.now().toString(36);

let weightsPromise: Promise<void> | null = null;
let weightsLoaded = false;
let cachedModelInfo: ClientModelInfo | null = null;
let modelInfoPromise: Promise<ClientModelInfo | null> | null = null;

export function ensureLocalModelReady(): Promise<void> {
  if (weightsLoaded) return Promise.resolve();
  if (!weightsPromise) {
    weightsPromise = fetch(`./weights.json?v=${encodeURIComponent(BUILD_ID)}`, {
      cache: 'no-cache',
    })
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load DanZero model weights (${res.status})`);
        return res.json();
      })
      .then((data: ModelWeightsFile) => {
        setNeuralNetWeights(data);
        weightsLoaded = true;
      });
  }
  return weightsPromise;
}

export async function getLocalModelInfo(): Promise<ClientModelInfo> {
  await ensureLocalModelReady();
  const m = getNeuralNet().meta;
  const info: ClientModelInfo = {
    version: m.version,
    architecture: m.architecture,
    inputDim: m.inputDim,
    hiddenDim: m.hiddenDim,
    trainedEpisodes: m.trainedEpisodes,
    trainingSamples: m.trainingSamples,
    trainedAt: m.trainedAt,
    benchmark: m.benchmark as ClientModelBenchmark,
    trainingHistory: m.trainingHistory,
  };
  cachedModelInfo = info;
  return info;
}

export function getCachedModelInfo(): ClientModelInfo | null {
  return cachedModelInfo;
}

export function fetchClientModelInfo(): Promise<ClientModelInfo | null> {
  if (cachedModelInfo) return Promise.resolve(cachedModelInfo);
  if (!modelInfoPromise) {
    modelInfoPromise = (
      IS_STATIC_DEMO
        ? getLocalModelInfo()
        : fetch('/api/model-info', { cache: 'no-cache' }).then((r) =>
            r.ok ? (r.json() as Promise<ClientModelInfo>) : null
          )
    )
      .then((data) => {
        if (data) cachedModelInfo = data;
        return data;
      })
      .catch(() => {
        modelInfoPromise = null;
        return null;
      });
  }
  return modelInfoPromise;
}

export function getModelMajorVersion(
  info: Pick<ClientModelInfo, 'version' | 'architecture'> | null,
  fallbackArchitecture?: string
): number {
  if (info?.version) {
    const major = Number.parseInt(info.version.split('.')[0], 10);
    if (Number.isFinite(major) && major > 0) return major;
  }
  const arch = info?.architecture || fallbackArchitecture || '';
  const match = arch.match(/DanZero-v(\d+)/i);
  if (match) return Number.parseInt(match[1], 10);
  return 6;
}

export function getModelDisplayName(
  info: Pick<ClientModelInfo, 'version' | 'architecture'> | null,
  fallbackArchitecture?: string
): string {
  return `DanZero-v${getModelMajorVersion(info, fallbackArchitecture)}`;
}

export function getModelVersionBadge(
  info: Pick<ClientModelInfo, 'version' | 'architecture'> | null,
  fallbackArchitecture?: string
): string {
  if (info?.version) {
    return info.version.startsWith('v') ? info.version : `v${info.version}`;
  }
  return `v${getModelMajorVersion(info, fallbackArchitecture)}`;
}

export function getShortArchTag(
  info: Pick<ClientModelInfo, 'architecture'> | null,
  fallbackArchitecture?: string
): string {
  const arch = (info?.architecture || fallbackArchitecture || '').toLowerCase();
  if (arch.includes('attn') || arch.includes('attention')) return 'AttnResNet';
  if (arch.includes('context') || arch.includes('ctx')) return 'CtxResNet';
  return 'ResNet';
}

export async function solvePositionLocal(input: {
  seat?: Seat;
  hand: Card[];
  level: LevelRank;
  handCounts?: [number, number, number, number];
  lastCombo?: Combo | null;
  lastComboSeat?: Seat | null;
  playedCards?: Card[];
  finishOrder?: Seat[];
  history?: PlayRecord[];
  rules?: Partial<RulesConfig>;
  rollouts?: number;
  userCandidate?: Combo | null;
}): Promise<SolverResponse> {
  await ensureLocalModelReady();
  const seat = (input.seat ?? 0) as Seat;
  const level = (input.level ?? 2) as LevelRank;
  const handCounts: [number, number, number, number] = input.handCounts ?? [
    input.hand.length,
    27,
    27,
    27,
  ];
  handCounts[seat] = input.hand.length;
  const rollouts = Math.max(0, Math.min(40, Number(input.rollouts ?? 16)));
  return solvePosition({
    seat,
    hand: input.hand,
    level,
    handCounts,
    lastCombo: input.lastCombo ?? null,
    lastComboSeat: input.lastComboSeat ?? null,
    playedCards: input.playedCards ?? [],
    finishOrder: input.finishOrder ?? [],
    history: input.history,
    rules: { ...PAGAT_MAIN_RULES, ...(input.rules ?? {}) },
    rollouts,
    topKForRollouts: 6,
    userCandidate: input.userCandidate,
  });
}

export async function solveTributeLocal(input: {
  hand: Card[];
  receivedCardId?: number;
  level: LevelRank;
  rules?: Partial<RulesConfig>;
}): Promise<TributeReturnRecommendation[]> {
  await ensureLocalModelReady();
  return recommendTributeReturn(
    input.hand,
    input.receivedCardId ?? -1,
    input.level ?? 2,
    { ...PAGAT_MAIN_RULES, ...(input.rules ?? {}) }
  );
}

export interface LocalChatMsg {
  id: string;
  sender: string;
  seat: Seat | null;
  text: string;
  timestamp: number;
}

export interface LocalSessionEvent {
  type: 'ROOM_STATE' | 'COACH_ADVICE' | 'COACH_TRIBUTE' | 'ERROR';
  room?: RoomPublicState;
  game?: SanitizedGameState | null;
  mySeat?: Seat | null;
  chat?: LocalChatMsg[];
  advice?: SolverResponse;
  recommendations?: TributeReturnRecommendation[];
  message?: string;
}

function makeDefaultSeats(
  hostId: string,
  hostName: string,
  difficulty: BotDifficulty
): [SeatConfig, SeatConfig, SeatConfig, SeatConfig] {
  return [
    {
      seat: 0,
      name: hostName || 'Player (South)',
      isBot: false,
      botDifficulty: difficulty,
      connected: true,
      playerId: hostId,
    },
    { seat: 1, name: 'East Bot', isBot: true, botDifficulty: difficulty, connected: true, playerId: null },
    { seat: 2, name: 'North Partner Bot', isBot: true, botDifficulty: difficulty, connected: true, playerId: null },
    { seat: 3, name: 'West Bot', isBot: true, botDifficulty: difficulty, connected: true, playerId: null },
  ];
}

export class LocalBrowserRoom {
  public publicState: RoomPublicState;
  public game: GameState | null = null;
  public mySeat: Seat = 0;
  public readonly playerId: string;
  public chat: LocalChatMsg[] = [];
  private listener: ((evt: LocalSessionEvent) => void) | null = null;
  private botTimer: number | null = null;

  constructor(opts: {
    roomCode: string;
    playerId: string;
    playerName: string;
    difficulty: BotDifficulty;
    rules: RulesConfig;
    allowCoachHint: boolean;
    soloQuickStart: boolean;
  }) {
    this.playerId = opts.playerId;
    this.publicState = {
      roomCode: opts.roomCode,
      hostPlayerId: opts.playerId,
      status: opts.soloQuickStart ? 'IN_GAME' : 'LOBBY',
      seats: makeDefaultSeats(opts.playerId, opts.playerName, opts.difficulty),
      rules: { ...PAGAT_MAIN_RULES, ...opts.rules },
      allowCoachHint: opts.allowCoachHint,
      botSpeed: 'normal',
      createdAt: Date.now(),
    };
    this.chat = [
      {
        id: `sys_${Date.now()}`,
        sender: 'Browser Engine',
        seat: null,
        text: 'Running 100% client-side with PyTorch-trained DanZero Deep RL + Bayesian Beliefs & Exact PIMC Alpha-Beta Endgame Solver.',
        timestamp: Date.now(),
      },
    ];
    if (opts.soloQuickStart) {
      this.game = createMatch(this.publicState.rules, Math.random, opts.roomCode);
    }
  }

  public subscribe(fn: (evt: LocalSessionEvent) => void) {
    this.listener = fn;
    ensureLocalModelReady()
      .then(() => {
        const m = getNeuralNet().meta;
        const name = getModelDisplayName(m);
        const ver = getModelVersionBadge(m);
        const archTag = getShortArchTag(m);
        if (this.chat.length > 0 && this.chat[0].sender === 'Browser Engine') {
          this.chat[0] = {
            ...this.chat[0],
            text: `Running 100% client-side with PyTorch-trained ${name} ${ver} (${m.inputDim}D ${archTag}) + Bayesian Beliefs & Exact PIMC Alpha-Beta Endgame Solver.`,
          };
        }
        this.emitState();
        this.scheduleBotIfNeeded();
      })
      .catch((err) => {
        this.listener?.({ type: 'ERROR', message: err?.message ?? 'Failed to load model weights.' });
      });
  }

  public dispose() {
    if (this.botTimer !== null) {
      window.clearTimeout(this.botTimer);
      this.botTimer = null;
    }
    this.listener = null;
  }

  public handleAction(msg: Record<string, any>) {
    try {
      switch (msg.type) {
        case 'CLAIM_SEAT': {
          const targetSeat = msg.seat as Seat;
          if (targetSeat < 0 || targetSeat > 3) return;
          const old = this.publicState.seats[this.mySeat];
          old.isBot = true;
          old.playerId = null;
          old.name = `${SEAT_NAMES[old.seat]} Bot`;
          const next = this.publicState.seats[targetSeat];
          next.isBot = false;
          next.playerId = this.playerId;
          next.name = `Player (${SEAT_NAMES[targetSeat]})`;
          this.mySeat = targetSeat;
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'SET_SEAT_BOT': {
          const seat = msg.seat as Seat;
          const sc = this.publicState.seats[seat];
          sc.botDifficulty = (msg.difficulty as BotDifficulty) ?? sc.botDifficulty;
          if (msg.isBot && seat !== this.mySeat) {
            sc.isBot = true;
            sc.name = `${SEAT_NAMES[seat]} Bot`;
          }
          this.emitState();
          break;
        }
        case 'SET_BOT_SPEED': {
          const speed = msg.speed as BotSpeed;
          if (speed === 'slow' || speed === 'normal' || speed === 'fast') {
            this.publicState.botSpeed = speed;
            this.emitState();
          }
          break;
        }
        case 'UPDATE_RULES': {
          this.publicState.rules = { ...this.publicState.rules, ...(msg.rules ?? {}) };
          if (typeof msg.allowCoachHint === 'boolean') {
            this.publicState.allowCoachHint = msg.allowCoachHint;
          }
          this.emitState();
          break;
        }
        case 'START_GAME': {
          this.publicState.status = 'IN_GAME';
          this.game = createMatch(this.publicState.rules, Math.random, this.publicState.roomCode);
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'NEXT_HAND': {
          if (!this.game || this.game.phase !== 'HAND_OVER') return;
          this.game = dealNextHand(this.game);
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'REMATCH': {
          this.game = createMatch(this.publicState.rules, Math.random, this.publicState.roomCode);
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'PLAY_COMBO': {
          if (!this.game) return;
          this.game = applyPlay(this.game, this.mySeat, (msg.combo as Combo | null) ?? null);
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'TRIBUTE_PAY': {
          if (!this.game) return;
          this.game = submitTributePay(this.game, this.mySeat, Number(msg.cardId));
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'TRIBUTE_PICK': {
          if (!this.game) return;
          this.game = submitTributePick(this.game, this.mySeat, Number(msg.cardId));
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'TRIBUTE_RETURN': {
          if (!this.game) return;
          this.game = submitTributeReturn(this.game, this.mySeat, Number(msg.cardId));
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'TRIBUTE_LEAD': {
          if (!this.game) return;
          this.game = submitTributeLeadChoice(this.game, this.mySeat, Number(msg.leaderSeat) as Seat);
          this.emitState();
          this.scheduleBotIfNeeded();
          break;
        }
        case 'REQUEST_COACH': {
          if (!this.game) return;
          const g = this.game;
          const seat = this.mySeat;
          window.setTimeout(() => {
            try {
              if (g.phase === 'PLAYING' && g.currentTurn === seat) {
                const advice = solvePosition({
                  seat,
                  hand: g.hands[seat],
                  level: g.currentLevel,
                  handCounts: [g.hands[0].length, g.hands[1].length, g.hands[2].length, g.hands[3].length],
                  lastCombo: g.lastCombo,
                  lastComboSeat: g.lastComboSeat,
                  playedCards: g.playedCards,
                  finishOrder: g.finishOrder,
                  history: g.history,
                  rules: g.rules,
                  rollouts: 14,
                });
                this.listener?.({ type: 'COACH_ADVICE', advice });
              } else if (g.phase === 'TRIBUTE_RETURN' && g.tribute) {
                const rec = g.tribute.paid.find((p) => p.toSeat === seat);
                if (rec) {
                  const recommendations = recommendTributeReturn(
                    g.hands[seat],
                    rec.card.id,
                    g.currentLevel,
                    g.rules
                  );
                  this.listener?.({ type: 'COACH_TRIBUTE', recommendations });
                }
              }
            } catch (err: any) {
              this.listener?.({ type: 'ERROR', message: err?.message ?? 'Coach failed.' });
            }
          }, 20);
          break;
        }
        case 'CHAT': {
          const text = String(msg.text ?? '').trim().slice(0, 240);
          if (!text) return;
          this.chat.push({
            id: `m_${Date.now()}`,
            sender: this.publicState.seats[this.mySeat].name,
            seat: this.mySeat,
            text,
            timestamp: Date.now(),
          });
          this.emitState();
          break;
        }
      }
    } catch (err: any) {
      this.listener?.({ type: 'ERROR', message: err?.message ?? 'Action failed.' });
    }
  }

  private scheduleBotIfNeeded() {
    if (this.botTimer !== null) {
      window.clearTimeout(this.botTimer);
      this.botTimer = null;
    }
    const g = this.game;
    if (!g || g.phase === 'HAND_OVER' || g.phase === 'MATCH_OVER') return;
    const seatCfg = this.publicState.seats[g.currentTurn];
    if (!seatCfg.isBot) return;

    const speedMap: Record<BotSpeed, number> = { slow: 1100, normal: 620, fast: 220 };
    const delayMs = speedMap[this.publicState.botSpeed] ?? 620;
    this.botTimer = window.setTimeout(() => {
      this.botTimer = null;
      this.executeBotStep(g.currentTurn, seatCfg.botDifficulty);
    }, delayMs);
  }

  private executeBotStep(seat: Seat, difficulty: BotDifficulty) {
    const g = this.game;
    if (!g || g.currentTurn !== seat) return;
    try {
      if (g.phase === 'TRIBUTE_PAY') {
        const legal = getLegalTributeCards(g.hands[seat], g.currentLevel);
        this.game = submitTributePay(g, seat, legal[0].id);
      } else if (g.phase === 'TRIBUTE_PICK' && g.tribute) {
        this.game = submitTributePick(g, seat, g.tribute.paid[0].card.id);
      } else if (g.phase === 'TRIBUTE_RETURN' && g.tribute) {
        const received = g.tribute.paid.find((p) => p.toSeat === seat)!;
        const recs = recommendTributeReturn(g.hands[seat], received.card.id, g.currentLevel, g.rules);
        this.game = submitTributeReturn(g, seat, recs[0].card.id);
      } else if (g.phase === 'TRIBUTE_LEAD_CHOICE' && g.tribute) {
        this.game = submitTributeLeadChoice(g, seat, g.tribute.liableSeats[0]);
      } else if (g.phase === 'PLAYING') {
        const move = chooseBotMove(g, seat, difficulty);
        this.game = applyPlay(g, seat, move);
      }
      this.emitState();
      this.scheduleBotIfNeeded();
    } catch (err: any) {
      this.listener?.({ type: 'ERROR', message: err?.message ?? 'Bot move error.' });
    }
  }

  private sanitizeGame(game: GameState): SanitizedGameState {
    const { hands, ...rest } = game;
    const revealAll = game.phase === 'HAND_OVER' || game.phase === 'MATCH_OVER';
    return {
      ...rest,
      mySeat: this.mySeat,
      myHand: hands[this.mySeat],
      handCounts: [hands[0].length, hands[1].length, hands[2].length, hands[3].length],
      liveWinProbNS: estimateLiveWinProbNS(game),
      revealedHands: revealAll ? [hands[0], hands[1], hands[2], hands[3]] : [null, null, null, null],
    };
  }

  private emitState() {
    this.listener?.({
      type: 'ROOM_STATE',
      room: { ...this.publicState, seats: [...this.publicState.seats] as any },
      mySeat: this.mySeat,
      game: this.game ? this.sanitizeGame(this.game) : null,
      chat: [...this.chat],
    });
  }
}

const localRooms = new Map<string, LocalBrowserRoom>();

export function createLocalRoom(opts: {
  playerId: string;
  playerName: string;
  difficulty: BotDifficulty;
  rules: RulesConfig;
  allowCoachHint: boolean;
  soloQuickStart: boolean;
}): RoomPublicState {
  const code = `LOCAL${Math.random().toString(36).slice(2, 5).toUpperCase()}`;
  const room = new LocalBrowserRoom({ roomCode: code, ...opts });
  localRooms.set(code, room);
  return room.publicState;
}

export function getLocalRoom(code: string): LocalBrowserRoom | undefined {
  return localRooms.get(code.toUpperCase());
}
