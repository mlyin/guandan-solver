# Guan Dan Solver (`DanZero-v2`)

A full-stack **Guan Dan (掼蛋)** engine, real-time multiplayer table, and machine-learning strategy solver built strictly to the [Pagat.com Guan Dan rules](https://www.pagat.com/climbing/guan_dan.html).

- **Live Zero-Backend Browser Demo**: [matthewlandonyin.com/demos/guandan-solver](https://matthewlandonyin.com/demos/guandan-solver/index.html)
- **Project Overview & 3Blue1Brown-Style 3D Explainer Video**: [matthewlandonyin.com/#project/guandan-solver](https://matthewlandonyin.com/#project/guandan-solver)

---

## Features

- **Strict Pagat Rules Engine (`shared/rules.ts`, `shared/combinations.ts`, `shared/gameEngine.ts`)**:
  - 2 decks + 4 Jokers (108 cards), 27 cards/player, counterclockwise play, 2v2 partnerships (South & North vs. East & West).
  - Exact Pagat Level Order (`2..A` + active level rank promoted above Aces + Black Joker + Red Joker) and wild Heart level cards (`红桃配`, usable in any combo except Jokers).
  - Complete bomb ladder (Quadruple → Quintuple → Straight Flush → Sextuple → Septuple → Octuple → Nonuple → Decuple → Four-Joker Bomb), Tubes (3 consecutive pairs), Plates (2 consecutive triples), Full Houses, and Straights.
  - Full Pagat progression (`+3` for 1–2 double win, `+2` for 1–3, `+1` for 1–4), Tribute & Anti-Tribute (2 Red Jokers), and Ace-level clearing rules (including 3-attempt reset).
- **PyTorch Residual MLP (`DanZero-v2`, 127,687 trainable parameters)**:
  - **112D level-invariant state-action encoder** (`ml/features.py` ↔ `shared/ml/features.ts`) verified to `0.000e+0` floating-point parity via `ml/verify_parity.py`.
  - Architecture: `112 → 224 (SiLU) → 224 (SiLU + skip) → 224 (SiLU + skip)` dual-headed into expected level gain `Q ∈ [-4, +4]` and 6 exact Pagat outcome probabilities.
  - Multi-task training loss (`SmoothL1 + 0.50 CE + 1.55 ListNet`) with explicit negative blunder rollouts to eliminate Trick-1 bomb extrapolation hallucinations.
  - **200-game 2v2 duplicate tournament benchmark** (identical deals played twice with teams rotated 90° so card luck cancels out): **98.5% win rate vs. Greedy** (`+3.79` avg levels, 93% double wins) and **51.0% win rate vs. Strong Heuristic** (`+0.06` avg levels) at `< 0.2 ms` per forward pass.
- **Common-Random-Numbers (CRN) IS-MCTS Solver (`shared/ml/solver.ts`)**:
  - Evaluates candidate moves with fast neural intuition + tactical bomb conservation prior, then runs determinized CRN rollouts over identical hidden-card deals to break close ties accurately.
  - Powers Play vs. Computer, Live ML Coach, Strategy Calculator, and Tribute Return Advisor.
- **Real-Time WebSocket Multiplayer (`server/`) & Zero-Backend Static Demo Mode**:
  - Share room codes for 2–4 human players + configurable ML bots over WebSockets (`npm start`), or compile as a self-contained browser demo (`VITE_STATIC_DEMO=true`).
- **3Blue1Brown-Style 3D Explainer Film (`video/guandan_3b1b_studio/index.html`)**:
  - Built in pure Three.js + HiDPI Canvas with deterministic frame-stepping, Kokoro neural narration, procedural Foley SFX, and `-14 LUFS` mastering.

---

## Quick Start

```bash
npm install
npm test            # Pagat rules + solver verification (11 tests)
npm run build       # Build React client + Express/WebSocket server
npm start           # Launch on http://localhost:3001
```

### Retrain the PyTorch Model (`ml/`)

```bash
cd ml
uv sync
uv run python train.py --episodes 1560 --eval-games 200
uv run python verify_parity.py
```

### Build Zero-Backend Static Browser Demo

```bash
VITE_STATIC_DEMO=true npm run build:client
cp shared/ml/weights.json dist/client/weights.json
```
