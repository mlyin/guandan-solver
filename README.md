# Guan Dan Solver (`DanZero-v3`)

A full-stack **Guan Dan (掼蛋)** engine, real-time multiplayer table, and machine-learning strategy solver built strictly to the [Pagat.com Guan Dan rules](https://www.pagat.com/climbing/guan_dan.html).

- **Live Zero-Backend Browser Demo**: [matthewlandonyin.com/demos/guandan-solver](https://matthewlandonyin.com/demos/guandan-solver/index.html)
- **Project Overview & 3Blue1Brown-Style 3D Explainer Video**: [matthewlandonyin.com/#project/guandan-solver](https://matthewlandonyin.com/#project/guandan-solver)

---

## Features

- **Strict Pagat Rules Engine (`shared/rules.ts`, `shared/combinations.ts`, `shared/gameEngine.ts`)**:
  - 2 decks + 4 Jokers (108 cards), 27 cards/player, counterclockwise play, 2v2 partnerships (South & North vs. East & West).
  - Exact Pagat Level Order (`2..A` + active level rank promoted above Aces + Black Joker + Red Joker) and wild Heart level cards (`红桃配`, usable in any combo except Jokers).
  - Complete 9-tier bomb ladder (Quadruple → Quintuple → Straight Flush → Sextuple → Septuple → Octuple → Nonuple → Decuple → Four-Joker Bomb), Tubes (3 consecutive pairs), Plates (2 consecutive triples), Full Houses, and Straights.
  - Full Pagat progression (`+4` for 1–2 double win with configurable `+3` variant, `+2` for 1–3, `+1` for 1–4), Tribute & Anti-Tribute (2 Red Jokers), and Ace-level clearing rules (including 3-attempt reset and all-Aces finish demotion).
- **PyTorch Residual MLP (`DanZero-v3`, `166,407` trainable parameters, `1.19 MB` JSON export)**:
  - **128D level-invariant state-action encoder** (`ml/features.py` ↔ `shared/ml/features.ts`) covering hand/unseen counts, level order, partition deltas, card counting, bomb-tier power & downgrade detection, seat-order blocking (`顶下家`) & safe partner-feeding, and pass-history belief signals — verified to **`0.000e+00`** floating-point parity across multi-level test cases (`Lv 2`, `Lv 7`, `Lv 8`, `Lv A`, Straight Flushes, non-empty history) via `ml/verify_parity.py`.
  - Architecture: `128 → 256 (SiLU) → 256 (SiLU + skip) → 256 (SiLU + skip)` dual-headed into expected level gain `Q ∈ [-4, +4]` and 6 exact Pagat outcome probabilities.
  - Trained across **35,500 self-play league hands** (`1,428,034` state-action samples) via multi-core Self-Play League DMC + Double-Q TD(λ) (Self-Play, Hall-of-Fame checkpoints, Strong Heuristic, Greedy) on Apple Silicon MPS GPU with strict duplicate validation gating.
  - **400-game held-out 2v2 duplicate tournament benchmark** (200 unseen deals × 2 seat-swapped games so card luck cancels out): **`59.25%` win rate vs. Strong Heuristic** (`+0.590` avg levels, `32.25%` 1–2 double wins) and **`98.75%` win rate vs. Greedy** (`+3.805` avg levels, `93.25%` 1–2 double wins) at `< 0.2 ms` per forward pass.
- **Bayesian Belief CRN IS-MCTS & Dedicated Endgame Solver (`shared/ml/solver.ts`)**:
  - **Action-History Bayesian Belief Sampling** tracks non-partner passes across all combo types (`SINGLE`, `PAIR`, `TRIPLE`, `STRAIGHT`, `FULL_HOUSE`, `TUBE`, `PLATE`, and bombs) to model per-seat rank/bomb ceilings and low-card structural posteriors (`2c` Pair, `3c` Triple, `4c` 4-Bomb, `5c` Full House/Straight/Straight Flush, `6c` Tube/Plate) during deterministic Common-Random-Numbers (CRN) rollouts.
  - **Fast Dedicated Endgame Solver** (`<= 18` unseen cards or any active seat `<= 5` cards) combines exact 1–2 ply forced-checkmate & opponent immediate-loss analysis, belief-amplified `顶下家` blocking, and deeper CRN rollout budgets (`32–44` rollouts).
  - Powers Play vs. Computer, Live Auto ML Coach, Strategy Calculator, and Tribute Return Advisor.
- **Verification & Zero-Blunder Audit (`tests/`)**:
  - **`65/65` automated tests** passing (`51/51` adversarial tactical benchmark cases in `tests/tactical_audit.test.ts`, `6/6` in `tests/solver.test.ts`, `8/8` in `tests/rules.test.ts`).
  - **0 critical blunders across 200 audited bot games / `17,268` decisions** (plus `0/44` tribute return blunders) verified via `tests/audit_bot_games.mjs`.
- **Real-Time WebSocket Multiplayer (`server/`) & Zero-Backend Static Demo Mode**:
  - Share room codes for 2–4 human players + configurable ML bots over WebSockets (`npm start`), or compile as a self-contained browser demo (`VITE_STATIC_DEMO=true`).
- **3Blue1Brown-Style 3D Explainer Film (`video/guandan_3b1b_studio/index.html`)**:
  - Built in pure Three.js + HiDPI Canvas with deterministic frame-stepping, Kokoro neural narration, procedural Foley SFX, and `-14 LUFS` mastering.

---

## Quick Start

```bash
npm install
npm test                       # Pagat rules + solver + 51-case tactical audit (65 tests)
node tests/audit_bot_games.mjs # 100-game automated bot blunder audit
npm run build                  # Build React client + Express/WebSocket server
npm start                      # Launch on http://localhost:3001
```

### Retrain the PyTorch Model (`ml/`)

```bash
cd ml
uv sync
uv run python train.py          # 35,500-hand self-play league training + 400-game held-out gate
uv run python verify_parity.py  # Verify 0.000e+00 Python <-> TypeScript 128D parity
```

### Build Zero-Backend Static Browser Demo

```bash
VITE_STATIC_DEMO=true npm run build:client
cp shared/ml/weights.json dist/client/weights.json
```
