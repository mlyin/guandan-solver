# Guan Dan Solver (`DanZero-v4`)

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
- **PyTorch Residual MLP (`DanZero-v4`, `version: "4.0.0"`, `166,407` trainable parameters, `1.19 MB` JSON export)**:
  - **128D level-invariant state-action encoder** (`ml/features.py` ↔ `shared/ml/features.ts`) covering hand/unseen counts, level order, partition deltas, card counting, bomb-tier power & downgrade detection, seat-order blocking (`顶下家`) & safe partner-feeding, and pass-history belief signals — verified to **`0.000e+00`** floating-point parity across multi-level test cases (`Lv 2`, `Lv 7`, `Lv 8`, `Lv A`, Straight Flushes, non-empty history) via `ml/verify_parity.py`.
  - Architecture: `128 → 256 (SiLU) → 256 (SiLU + skip) → 256 (SiLU + skip)` dual-headed into expected level gain `Q ∈ [-4, +4]` and 6 exact Pagat outcome probabilities.
  - Trained across **105,500 self-play league hands** (`4,072,414` state-action samples) via **4-way CRN Counterfactual Action-Contrast + Retrace/Watkins TD(λ) + Polyak EMA** on Apple Silicon MPS GPU with strict duplicate validation gating.
  - **Held-Out 2v2 Duplicate Tournament Benchmarks (Raw Neural Policy)** (unseen deals × 2 seat-swapped games so card luck cancels out):
    - **600g vs. Strong Heuristic**: **`69.17%` win rate**, **`+1.245`** avg level gain, **`40.83%`** 1–2 double wins
    - **400g vs. Frozen DanZero-v3**: **`57.50%` win rate**, **`+0.485`** avg level gain
    - **400g vs. Greedy AI**: **`99.00%` win rate**, **`+3.850`** avg level gain, **`95.00%`** 1–2 double wins
- **End-to-End TypeScript Solver (`DanZero-v4` + Bayesian Belief CRN + Exact PIMC α–β Endgame Solver + 2v2 Partner-Momentum, `shared/ml/solver.ts`)**:
  - **100-game live TS duplicate benchmark vs. Pure Strong Heuristic across all 13 levels (`2..A`)**: **`76.00%` win rate**, **`+1.610`** avg level gain, **`43.0%`** 1–2 double wins at **`12.5 ms/turn`** (`strong` `10.5 ms`, `master` `32.2 ms`, 27-card ML Coach `98.8 ms`).
  - **Action-History Bayesian Belief Sampling** tracks non-partner passes across all combo types (`SINGLE`, `PAIR`, `TRIPLE`, `STRAIGHT`, `FULL_HOUSE`, `TUBE`, `PLATE`, and bombs) to model per-seat rank/bomb ceilings and low-card structural posteriors during deterministic Common-Random-Numbers (CRN) rollouts.
  - **Exact PIMC α–β Endgame Solver** performs perfect-information minimax / alpha-beta endgame tree search over belief-sampled worlds (`<= 18` unseen cards or active endgame threats), paired with 2v2 partner-momentum (`顶下家` blocking and safe partner-feeding).
  - Powers Play vs. Computer, Live Auto ML Coach, Strategy Calculator, and Tribute Return Advisor.
- **Verification & Zero-Blunder Stress Audit (`tests/`)**:
  - **`92/92` automated tests** passing (`71` tactical/endgame cases in `tests/tactical_audit.test.ts`, `15` Pagat rules cases in `tests/rules.test.ts`, `6` solver cases in `tests/solver.test.ts`).
  - **500-game multi-level stress audit (`43,426` decisions, `152` tribute returns)**: **0 critical blunders**, **0 exceptions** verified via `tests/audit_bot_games.mjs`.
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
uv run python train.py          # 105,500-hand counterfactual self-play league training + duplicate gate
uv run python verify_parity.py  # Verify 0.000e+00 Python <-> TypeScript 128D parity
```

### Build Zero-Backend Static Browser Demo

```bash
VITE_STATIC_DEMO=true npm run build:client
cp shared/ml/weights.json dist/client/weights.json
```
