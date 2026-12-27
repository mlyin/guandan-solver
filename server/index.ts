import express from 'express';
import cors from 'cors';
import http from 'http';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocketServer } from 'ws';
import {
  Card,
  Combo,
  LevelRank,
  PAGAT_MAIN_RULES,
  PlayRecord,
  RulesConfig,
  Seat,
} from '../shared/types.js';
import { createDeck, shuffleCards, sortHand } from '../shared/rules.js';
import { classifyCards } from '../shared/combinations.js';
import { ModelWeightsFile } from '../shared/ml/neuralNet.js';
import {
  getNeuralNet,
  recommendTributeReturn,
  setNeuralNetWeights,
  solvePosition,
} from '../shared/ml/solver.js';
import { RoomManager } from './roomManager.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load PyTorch-trained DanZero weights
const candidateWeightsPaths = [
  path.resolve(__dirname, '../shared/ml/weights.json'),
  path.resolve(__dirname, '../../shared/ml/weights.json'),
  path.resolve(process.cwd(), 'shared/ml/weights.json'),
];
const weightsPath = candidateWeightsPaths.find((p) => fs.existsSync(p));
if (!weightsPath) {
  throw new Error(
    `Could not find trained weights.json. Checked: ${candidateWeightsPaths.join(', ')}. Run "npm run train" first.`
  );
}
const weightsData = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as ModelWeightsFile;
setNeuralNetWeights(weightsData);
console.log(
  `[ML] Loaded ${weightsData.architecture} (${weightsData.trainedEpisodes} self-play episodes, ` +
    `WR vs Heuristic: ${(weightsData.benchmark.winRateVsHeuristic * 100).toFixed(1)}%, ` +
    `WR vs Greedy: ${(weightsData.benchmark.winRateVsGreedy * 100).toFixed(1)}%)`
);

const app = express();
app.use(cors());
app.use(express.json({ limit: '2mb' }));

const roomManager = new RoomManager();

// --- REST API ---

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, model: getNeuralNet().meta.architecture });
});

app.get('/api/explainer-video', (_req, res) => {
  const candidates = [
    path.resolve(process.cwd(), 'video/how_guandan_ai_works_3b1b.mp4'),
    path.resolve(__dirname, '../../video/how_guandan_ai_works_3b1b.mp4'),
  ];
  const videoPath = candidates.find((p) => fs.existsSync(p));
  if (!videoPath) {
    res.status(404).json({ error: 'Explainer video not found.' });
    return;
  }
  res.sendFile(videoPath);
});

app.get('/api/model-info', (_req, res) => {
  const m = getNeuralNet().meta;
  res.json({
    version: m.version,
    architecture: m.architecture,
    inputDim: m.inputDim,
    hiddenDim: m.hiddenDim,
    trainedEpisodes: m.trainedEpisodes,
    trainingSamples: m.trainingSamples,
    trainedAt: m.trainedAt,
    benchmark: m.benchmark,
    trainingHistory: m.trainingHistory,
  });
});

app.get('/api/rooms', (_req, res) => {
  res.json({ rooms: roomManager.listPublicRooms() });
});

app.post('/api/rooms', (req, res) => {
  const { hostPlayerId, hostName, botDifficulty, rules, allowCoachHint, soloQuickStart } =
    req.body ?? {};
  const pid = String(hostPlayerId || `p_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`);
  const room = roomManager.createRoom({
    hostPlayerId: pid,
    hostName: String(hostName || 'Player'),
    botDifficulty,
    rules,
    allowCoachHint,
    soloQuickStart,
  });
  res.json({ room, playerId: pid });
});

app.post('/api/random-deal', (req, res) => {
  const level = (Number(req.body?.level) || 2) as LevelRank;
  const deck = shuffleCards(createDeck());
  const hand = sortHand(deck.slice(0, 27), level);
  res.json({ hand, level });
});

app.post('/api/classify', (req, res) => {
  try {
    const { cards, level, rules } = req.body as {
      cards: Card[];
      level: LevelRank;
      rules?: RulesConfig;
    };
    const combos = classifyCards(cards ?? [], level ?? 2, {
      ...PAGAT_MAIN_RULES,
      ...(rules ?? {}),
    });
    res.json({ combos });
  } catch (err: any) {
    res.status(400).json({ error: err?.message ?? 'Classification failed' });
  }
});

app.post('/api/solve', (req, res) => {
  try {
    const body = req.body as {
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
    };

    if (!Array.isArray(body.hand) || body.hand.length === 0) {
      res.status(400).json({ error: 'Provide at least 1 card in hand.' });
      return;
    }

    const seat = (body.seat ?? 0) as Seat;
    const level = (body.level ?? 2) as LevelRank;
    const handCounts: [number, number, number, number] = body.handCounts ?? [
      body.hand.length,
      27,
      27,
      27,
    ];
    handCounts[seat] = body.hand.length;

    const rollouts = Math.max(0, Math.min(40, Number(body.rollouts ?? 16)));
    const result = solvePosition({
      seat,
      hand: body.hand,
      level,
      handCounts,
      lastCombo: body.lastCombo ?? null,
      lastComboSeat: body.lastComboSeat ?? null,
      playedCards: body.playedCards ?? [],
      finishOrder: body.finishOrder ?? [],
      history: body.history,
      rules: { ...PAGAT_MAIN_RULES, ...(body.rules ?? {}) },
      rollouts,
      topKForRollouts: 6,
      userCandidate: body.userCandidate,
    });

    res.json(result);
  } catch (err: any) {
    res.status(400).json({ error: err?.message ?? 'Solver failed' });
  }
});

app.post('/api/solve-tribute', (req, res) => {
  try {
    const { hand, receivedCardId, level, rules } = req.body as {
      hand: Card[];
      receivedCardId?: number;
      level: LevelRank;
      rules?: Partial<RulesConfig>;
    };
    if (!Array.isArray(hand) || hand.length < 2) {
      res.status(400).json({ error: 'Provide at least 2 cards in hand.' });
      return;
    }
    const recs = recommendTributeReturn(
      hand,
      receivedCardId ?? -1,
      level ?? 2,
      { ...PAGAT_MAIN_RULES, ...(rules ?? {}) }
    );
    res.json({ recommendations: recs });
  } catch (err: any) {
    res.status(400).json({ error: err?.message ?? 'Tribute solver failed' });
  }
});

// Serve built client in production
const distClientDir = path.resolve(process.cwd(), 'dist/client');
if (fs.existsSync(distClientDir)) {
  app.use(express.static(distClientDir));
  app.get('*', (req, res, next) => {
    if (req.path.startsWith('/api') || req.path.startsWith('/ws')) return next();
    res.sendFile(path.join(distClientDir, 'index.html'));
  });
}

const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/ws' });

wss.on('connection', (ws, req) => {
  const url = new URL(req.url ?? '/ws', `http://${req.headers.host ?? 'localhost'}`);
  const roomCode = (url.searchParams.get('room') ?? '').toUpperCase();
  const playerId =
    url.searchParams.get('playerId') ||
    `p_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
  const name = url.searchParams.get('name') || 'Player';

  if (!roomCode) {
    ws.send(JSON.stringify({ type: 'ERROR', message: 'Missing room code.' }));
    ws.close();
    return;
  }

  roomManager.handleConnect(ws, roomCode, playerId, name);

  ws.on('message', (raw) => {
    try {
      const parsed = JSON.parse(raw.toString());
      roomManager.handleMessage(roomCode, playerId, parsed);
    } catch {
      ws.send(JSON.stringify({ type: 'ERROR', message: 'Invalid JSON payload.' }));
    }
  });

  ws.on('close', () => {
    roomManager.handleDisconnect(roomCode, playerId);
  });
});

const PORT = Number(process.env.PORT ?? 3001);
server.listen(PORT, '0.0.0.0', () => {
  console.log(`[Server] Guan Dan Pagat Solver & Multiplayer server listening on http://localhost:${PORT}`);
});
