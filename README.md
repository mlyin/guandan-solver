# Guan Dan Solver (`DanZero-v5`)

A full-stack **Guan Dan (掼蛋)** engine, real-time multiplayer table, and machine-learning strategy solver built strictly to the [Pagat.com Guan Dan rules](https://www.pagat.com/climbing/guan_dan.html).

- **Live Zero-Backend Browser Demo**: [matthewlandonyin.com/demos/guandan-solver](https://matthewlandonyin.com/demos/guandan-solver/index.html)
- **Project Overview & 1:54 3Blue1Brown-Style 3D Explainer Video**: [matthewlandonyin.com/#project/guandan-solver](https://matthewlandonyin.com/#project/guandan-solver)

---

## Features

- **Strict Pagat Rules Engine (`shared/rules.ts`, `shared/combinations.ts`, `shared/gameEngine.ts`)**:
  - 2 decks + 4 Jokers (108 cards), 27 cards/player, counterclockwise play, 2v2 partnerships (South & North vs. East & West).
  - Exact Pagat Level Order (`2..A` + active level rank promoted above Aces + Black Joker + Red Joker) and wild Heart level cards (`红桃配`, usable in any combo except Jokers).
  - Complete 9-tier bomb ladder (Quadruple → Quintuple → Straight Flush → Sextuple → Septuple → Octuple → Nonuple → Decuple → Four-Joker Bomb), Tubes (3 consecutive pairs), Plates (2 consecutive triples), Full Houses, and Straights.
  - Full Pagat progression (`+4` for 1–2 double win with configurable `+3` variant, `+2` for 1–3, `+1` for 1–4), Tribute & Anti-Tribute (2 Red Jokers), and Ace-level clearing rules (including 3-attempt reset and all-Aces finish demotion).
- **PyTorch Cross-Action Set-Context ResNet (`DanZero-v5`, `version: "5.0.0"`, `766,344` trainable parameters, `5.46 MB` JSON export)**:
  - **192D level-invariant state-action encoder** (`ml/features.py` ↔ `shared/ml/features.ts`) covering hand/unseen counts, level order, partition deltas, card counting, bomb-tier power & downgrade detection, seat-order blocking (`顶下家`) & safe partner-feeding, pass-history belief signals, combo inventory before/after, 4-to-Straight-Flush draws, per-seat bomb & pass ceilings, partner combo-type affinity, `接风` partner-out free-lead alert, and 2v2 race ratios — verified to **`0.000e+00`** floating-point parity across 16 multi-level test cases (`Lv 2`, `Lv 7`, `Lv 8`, `Lv A`, Straight Flushes, non-empty history) via `ml/verify_parity.py`.
  - Architecture: `192 → 384 (SiLU) → 384 (SiLU + skip) → [Cross-Action Mean+Max Context Pool] → 384 (SiLU + skip)` jointly evaluating all legal actions into expected level gain `Q ∈ [-4, +4]`, 6 exact Pagat outcome probabilities, and a state value head `V(s)`.
  - Trained via **PerfectDou-style CTDE (512-wide 4-Hand Oracle Critic) + Dense Counterfactual Menu Advantages + 4-Way CRN Rollouts + Win-First Payoff Shaping (`±4.0 / ±3.0 / ±2.5`)** across **82,000 self-play league hands** (`3,120,117` state-action samples) on Apple Silicon MPS GPU.
  - **100,000-Game Duplicate 2v2 Benchmarks** (unseen deals × 2 seat-swapped games across all 13 levels `2..A`):
    - **100,000g (`50,000` pairs) `DanZero-v5 Master` vs. Frozen `DanZero-v4 Master`**: **`58.12% ± 0.26%` win rate** (`58,119–41,881`, **`+56.9 Elo`**, `z = +61.82`, `p < 10⁻⁸⁰⁰`), **`+0.3114 ± 0.0125`** avg level gain (`z = +48.88`), sweeps **`13,343–31,433–5,224`** (`2.55:1`), **`26.22%`** 1–2 double wins vs `19.41%`, winning `57.05%–59.20%` on every single one of the 13 levels — while running **`1.94×` faster** (`9.26 ms/turn` vs `17.99 ms/turn`).
    - **100,000g (`50,000` pairs) Diagnostic (`Pure DanZero-v4 Q-Net` vs. Frozen `DanZero-v4 Master`)**: **`51.22% ± 0.26%` win rate** (`+8.5 Elo`, `z = +9.19`), confirming v4's uncalibrated midgame heuristic overrides + rollout noise leaked `-8.5 Elo` — fixed in `v5` via `0.15×` calibrated priors + hard zero-blunder safety floors + expanded Win-First PIMC α–β.
  - **Held-Out Raw Neural Policy Benchmarks**:
    - **1,000g vs. Frozen `DanZero-v4` Q-Net**: **`55.90%` win rate** (`+41 Elo`), **`+0.257`** avg level gain, **`25.40%`** 1–2 double wins
    - **600g vs. Strong Heuristic**: **`73.67%` win rate**, **`+1.625`** avg level gain, **`44.50%`** 1–2 double wins
    - **400g vs. Greedy AI**: **`99.75%` win rate** (`399–1`), **`+3.862`** avg level gain, **`94.25%`** 1–2 double wins
- **End-to-End TypeScript Solver (`DanZero-v5` + Positive-Play/Pass Bayesian Beliefs + Expanded Win-First Exact PIMC α–β Endgame Solver, `shared/ml/solver.ts`)**:
  - **Zero-dependency flat `Float64Array` neural inference** (`shared/ml/neuralNet.ts`) with 4-way unrolled matmul and reusable scratch buffers.
  - **Action-History Bayesian Belief Sampling** tracks non-partner passes and positive pair plays across all combo types (`SINGLE`, `PAIR`, `TRIPLE`, `STRAIGHT`, `FULL_HOUSE`, `TUBE`, `PLATE`, and bombs) to model per-seat rank/bomb ceilings and low-card structural posteriors.
  - **Expanded Win-First Exact PIMC α–β Endgame Solver** performs perfect-information minimax / alpha-beta endgame tree search over belief-sampled worlds (`<= 20` active / `<= 14` unseen cards in Master & ML Coach, `<= 16` in Strong), paired with `0.15×` calibrated priors, hard 0-blunder safety guards, and 2v2 partner-momentum (`顶下家` blocking and safe partner-feeding).
  - Powers Play vs. Computer, Live Auto ML Coach, Strategy Calculator, and Tribute Return Advisor.
- **Verification & Zero-Blunder Stress Audit (`tests/`)**:
  - **`92/92` automated tests** passing (`71` tactical/endgame cases in `tests/tactical_audit.test.ts`, `15` Pagat rules cases in `tests/rules.test.ts`, `6` solver cases in `tests/solver.test.ts`).
  - **500-game multi-level stress audit (`42,360` decisions, `162` tribute returns)**: **0 critical blunders**, **0 exceptions** verified via `tests/audit_bot_games.mjs`.
- **Real-Time WebSocket Multiplayer (`server/`) & Zero-Backend Static Demo Mode**:
  - Share room codes for 2–4 human players + configurable ML bots over WebSockets (`npm start`), or compile as a self-contained browser demo (`VITE_STATIC_DEMO=true`).
- **3Blue1Brown-Style 3D Explainer Film (`1:54`, 1080p30, `video/guandan_3b1b_studio/index.html`)**:
  - Built in pure Three.js + HiDPI Canvas with deterministic frame-stepping, Kokoro neural narration, procedural Foley SFX, and `-14 LUFS` mastering.

---

## Quick Start

```bash
npm install
npm test                       # Pagat rules + solver + 71-case tactical/endgame audit (92 tests)
node tests/audit_bot_games.mjs # Multi-level automated bot blunder audit
npm run build                  # Build React client + Express/WebSocket server
npm start                      # Launch on http://localhost:3001
```

### Retrain the PyTorch Model (`ml/`)

```bash
cd ml
uv sync
uv run python train_v5.py       # 82,000-hand CTDE PerfectDou Oracle + Win-First self-play training
uv run python verify_parity.py  # Verify 0.000e+00 Python <-> TypeScript 192D parity
```

### Build Zero-Backend Static Browser Demo

```bash
VITE_STATIC_DEMO=true npm run build:client
cp shared/ml/weights.json dist/client/weights.json
```
