# Guan Dan Solver (`DanZero-v6`)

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
- **PyTorch Multi-Head Cross-Action Attention ResNet + Distilled World Critic (`DanZero-v6`, `version: "6.0.0"`, `1,135,753` parameters, `8.06 MiB` JSON export)**:
  - **224D level-invariant state-action encoder + 120D 4-hand world encoder** (`ml/features.py` ↔ `shared/ml/features.ts`) covering `[0..191]` DanZero-v5 features plus Block K `[192..223]` post-move control retention (remaining Jokers/level cards/wilds/boss groups), hand-regrouping quality (newly formed pairs/full houses/split flags), partner/opponent void & tempo signals, and 2v2 card/turn race differentials — verified to **`0.000e+00`** floating-point parity across 46 action + 12 world multi-level test cases (`active_weights_val_diff = 2.532e-07`) via `ml/verify_parity.py`.
  - Architecture: `224 → 384 (SiLU) → 384 (SiLU + skip) → [Pre-LN 4-Head Cross-Action Self-Attention, 4×48=192] → [Mean+Max Context Pool] → 384 (SiLU + skip)` (`1,075,272` params) jointly evaluating all legal actions into expected level gain `Q ∈ [-4, +4]`, 6 exact Pagat outcome probabilities, and a fast private-info state value head `V(s)`, paired with a distilled 4-hand **`WorldValueNet`** (`120 → 192 → 192 → 1`, `60,481` params, `~46 µs/call`) for PIMC α–β endgame leaf evaluation.
  - Trained via **PFSP (Prioritized Fictitious Self-Play) League + Continuously Updated 512-wide 4-Hand PerfectDou CTDE Oracle Critic + 4-Way CRN Rollouts + Win-First Payoff Shaping (`±4.0 / ±3.0 / ±2.5`)** across **426,000 self-play league hands** (`16,555,417` state-action evaluations) on Apple Silicon MPS GPU.
  - **100,000-Game Duplicate 2v2 Promotion Benchmarks** (`50,000` unseen deals × 2 seat-swapped games across all 13 levels `2..A`):
    - **100,000g (`50,000` pairs) `DanZero-v6 Master` vs. Immutable Frozen `DanZero-v5 Master`**: **`56.65% ± 0.24%` win rate** (`56,654–43,346`, **`+46.5 Elo`**, **`z = +54.28`**, `p < 10⁻⁶⁰⁰`), **`+0.3879 ± 0.0117`** avg level gain (`z = +64.88`), sweeps **`11,282–34,090–4,628`** (`2.44:1`), **`28.61%`** 1–2 double wins vs `18.30%` (`+10.31 pp`), winning **`55.98%–57.37%`** on every single one of the 13 levels (`Lv2..LvA`) at **`12.62 ms/turn`** — bringing total verified gain over `DanZero-v4 Master` to **`+103.4 Elo`**!
    - **Prior Generation Baseline (`100,000g` `DanZero-v5 Master` vs. Frozen `DanZero-v4 Master`)**: `58.12% ± 0.26%` win rate (`+56.9 Elo`, `+0.3114` lv, `z = +61.82`).
  - **Held-Out Raw Neural Policy Benchmarks (zero search, quantized `shared/ml/weights.json`)**:
    - **4,000g vs. Frozen `DanZero-v5` Q-Net**: **`58.45%` win rate** (`+59.3 Elo`), **`+0.626`** avg level gain, **`29.65%`** 1–2 double wins (all 13 levels `>= 55.2%`)
    - **600g vs. Strong Heuristic**: **`80.33%` win rate**, **`+1.965`** avg level gain, **`51.33%`** 1–2 double wins (up from v5's `73.67%` / `+1.625`)
    - **400g vs. Greedy AI**: **`100.00%` win rate** (`400–0`), **`+3.938`** avg level gain, **`97.50%`** 1–2 double wins
- **End-to-End TypeScript Solver (`DanZero-v6` + 8-Category Bayesian Beliefs + Neural-Leaf Win-First PIMC α–β Endgame Solver, `shared/ml/solver.ts`)**:
  - **Zero-dependency flat `Float64Array` neural inference** (`shared/ml/neuralNet.ts`) with 4-row cache-tiled GEMM and reusable scratch buffers (`~6.0 ms/turn` for 20-candidate menus).
  - **Upgraded 8-Category Bayesian Belief Sampling** tracks positive plays AND passes across all 7 ordinary combo types plus bombs, Tube/Plate rank ceilings, stale historical pass relaxation after restructuring, and strict partner-yield separation.
  - **Neural-Leaf Win-First Exact PIMC α–β Endgame Solver** blends exact minimax / alpha-beta search over belief-sampled worlds (`<= 20` active / `<= 14` unseen cards in Master & ML Coach, `<= 16` in Strong) with zero-alloc memoized 4-hand `WorldValueNet` leaf evaluation (`w = 0.35`, `0.9×` Win-First alignment, TT PV move ordering), `0.12×` calibrated tactical priors, and hard zero-blunder safety floors — verified monotonic ladder `v6 Master > v6 Strong > v6 Pure NN` (`v6 Master` beats `v6 Pure NN` `51.55%` / `+10.8 Elo`, `z = 3.40` over 6,000g).
  - Powers Play vs. Computer, Live Auto ML Coach (with **post-move hand-restructure previews**, `? % W / lv` scale tooltips, and live model version pill + cache-busted `weights.json`), Strategy Calculator, and Tribute Return Advisor.
- **Verification & Zero-Blunder Stress Audit (`tests/`)**:
  - **`97/97` automated tests** passing (`76` tactical/endgame/belief cases in `tests/tactical_audit.test.ts`, `15` Pagat rules cases in `tests/rules.test.ts`, `6` solver cases in `tests/solver.test.ts`).
  - **500-game multi-level stress audit (`43,107` decisions, `158` tribute returns)**: **0 critical blunders**, **0 exceptions** (`strong = 8.5 ms/turn`, `master = 12.8 ms/turn`) verified via `tests/audit_bot_games.mjs`.
- **Real-Time WebSocket Multiplayer (`server/`) & Zero-Backend Static Demo Mode**:
  - Share room codes for 2–4 human players + configurable ML bots over WebSockets (`npm start`), or compile as a self-contained browser demo (`VITE_STATIC_DEMO=true`).
- **3Blue1Brown-Style 3D Explainer Film (`1:54`, 1080p30, `video/guandan_3b1b_studio/index.html`)**:
  - Built in pure Three.js + HiDPI Canvas with deterministic frame-stepping, Kokoro neural narration, procedural Foley SFX, and `-14 LUFS` mastering.

---

## Quick Start

```bash
npm install
npm test                       # Pagat rules + solver + 76-case tactical/endgame audit (97 tests)
node tests/audit_bot_games.mjs # Multi-level automated bot blunder audit
npm run build                  # Build React client + Express/WebSocket server
npm start                      # Launch on http://localhost:3001
```

### Retrain the PyTorch Model (`ml/`)

```bash
cd ml
uv sync
uv run python train_v6.py       # 426,000-hand PFSP + CTDE PerfectDou Oracle + WorldValueNet training
uv run python verify_parity.py  # Verify 0.000e+00 Python <-> TypeScript 224D + 120D parity
```

### Build Zero-Backend Static Browser Demo

```bash
VITE_STATIC_DEMO=true npm run build:client
cp shared/ml/weights.json dist/client/weights.json
```
