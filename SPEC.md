# NPC AI — Simulation Spec (v1)

The simulation lives in `sim/`. It is plain TypeScript with **no Phaser and no DOM
imports**, so it runs under Node (including the Python training bridge) and in the
browser through Vite. `src/` is browser-only; `ml/` is Python training code.

## Grid and movement

This is a top-down 2D grid: positions are integers with `x` in `[0, width]` and
`y` in `[0, height]` (`y` grows downward). The default map is 60x60 (`width = 60`,
`height = 60`, so `width + height = 120`). There are exactly four unit directions:

| Index | Direction | Delta |
|-------|-----------|-------|
| 0 | right | `(1, 0)` |
| 1 | left | `(-1, 0)` |
| 2 | down | `(0, 1)` |
| 3 | up | `(0, -1)` |

No diagonals, momentum, or collision: each move adds `direction * speed` to one
axis, then clamps to bounds. `directionToward(from, to)` picks the axis with the
larger absolute delta; exact ties (and equal positions) are broken by the seeded
RNG. `directionAway` is the opposite index (`direction ^ 1`). Distances and ranges
use **Manhattan distance** `|dx| + |dy|`, normalized by `width + height`.

## Determinism

All randomness comes from one seeded `mulberry32` RNG (`sim/rng.ts`) stored in
`World`: NPC spawn positions and traits, the player's random direction, tie-breaks,
damage rolls. The scheduled hostility plan (below) is chosen from the seed with its
own separate RNG stream (`seed + 100003`), so it never disturbs the world's own
randomness. The sim never calls `Math.random()`; `npm run sim:check` enforces it
and verifies that replaying a seed and action sequence gives identical state.

Core API: `createWorld(config?)`, `stepWorld(world, actions)`,
`observe(world, npcId)` / `observeAll(world)`, `setPlayerHostile(world, bool)`,
`snapshotWorld(world)`. Actions are indexed by NPC id, one per NPC per tick.

## Player (scripted, not part of the NPC action space)

- `hostile = false`: picks one of the 4 directions uniformly from the seeded RNG
  and moves `playerSpeed` units that way (a fixed-length random walk).
- `hostile = true`: targets the nearest living NPC by Manhattan distance, moves
  `playerSpeed` toward it, and deals `attackDamage * rng.float(0.3, 0.7)` when
  within `attackRange`; fall back to the random walk if no NPC is alive.
- `config.hostility = "manual"` (default): hostility is an external boolean set
  through `setPlayerHostile`, the bridge's `hostile` command, or `playerHostile`
  on `reset`/`step`.
- `config.hostility = "scheduled"`: the world picks one hostility plan from the
  seed at creation and drives the player's `hostile` flag from it each tick. The
  player is hostile on ticks in `[hostileFrom, hostileUntil)`. The five plans,
  exported on `World` as `scenario`, are:
  - `peaceful` — never hostile.
  - `hostile` — hostile for the whole episode.
  - `turns_hostile` — peaceful at first, hostile from `hostileFrom` onward.
  - `calms_down` — hostile at first, peaceful from `hostileUntil` onward.
  - `burst` — hostile for a window inside the episode, then calm again.
  `snapshotWorld` includes `scenario` so Python reads the plan from the reset reply.

## Action space (4 discrete NPC actions)

| # | Name | Range / effect | Reward signal |
|---|------|----------------|---------------|
| 0 | `move_toward` | One cardinal step of `moveSpeed` toward the player when visible; otherwise a blind random step | `+/-0.02 * closeness` when visible, `0` when blind (positive while player peaceful, negative while hostile) |
| 1 | `move_away` | One cardinal step away from the player when visible; otherwise a blind random step | Inverse of `move_toward` when visible, `0` when blind |
| 2 | `interact` | Within `interactRange` (6): NPC gains `interactPay * (0.5 + trust)` money, trust +0.08; otherwise a miss | `+0.2 + 0.05 * pay`, `-0.02` on miss |
| 3 | `attack` | Within `attackRange` (5): player takes `attackDamage * (0.5 + aggression)`, NPC trust -0.2, aggression +0.02; hostile player counters | `+0.4 + 0.02 * damage` vs hostile player, `-0.35` vs peaceful player, `-0.02` on miss |

`closeness = 1 - manhattanDistance / (width + height)`. Damage taken costs
`-0.05 * damage`; death costs `-2`. An episode ends when the player dies, all NPCs
die, or `maxTicks` is reached.

Sight uses one shared rule, `canSee(ax, ay, bx, by, radius)` in `sim/math.ts`:
`manhattan(ax, ay, bx, by) <= perceptionRadius`. Seeing the player and witnessing
crimes both use this same function and the same `perceptionRadius`. When the player
is not visible, `move_toward` and `move_away` are blind random cardinal steps and
give zero reward — an NPC cannot move toward a player it cannot see.

## Feature list (v1, 12 features, all in `[0, 1]`)

`observe(world, npcId)` returns, in this exact order. NPCs cannot observe the
player's `hostile` flag; they only act on crimes they still remember:

| # | Name | Definition | Normalization |
|---|------|------------|---------------|
| 0 | `money` | NPC money | `/ maxMoney` |
| 1 | `health` | NPC current health | `/ maxHealth` |
| 2 | `aggression` | NPC aggression trait | already `0..1` |
| 3 | `trust_in_player` | NPC trust toward player | already `0..1` |
| 4 | `player_distance` | Manhattan distance to player (`1.0` when the player is not visible) | `/ (width + height)` |
| 5 | `player_visible` | `1` if the player is within `perceptionRadius` (`canSee`), else `0` | `0` or `1` |
| 6 | `nearest_npc_distance` | Manhattan distance to nearest other living NPC (`1` if none) | `/ (width + height)` |
| 7 | `nearby_npc_count` | Living NPCs within `perceptionRadius` (`canSee`) | `/ max(1, npcCount - 1)` |
| 8 | `recently_damaged` | NPC damaged in last 5 ticks | `0` or `1` |
| 9 | `tick_phase` | Cyclic time signal | `(tick % 100) / 100` |
| 10 | `hit_memory` | Decaying memory of being hit by the player (`+1` per hit) | `/ 5`, clamped to `[0, 1]` |
| 11 | `witness_memory` | Decaying memory of hits on other NPCs seen via `canSee` within `perceptionRadius` (`+1` per hit seen) | `/ 5`, clamped to `[0, 1]` |

Out of sight the NPC does not know where the player is, so `player_distance`
reads `1.0` and `player_visible` reads `0`; both seeing the player and witnessing
crimes use `canSee` with `perceptionRadius`.

A crime adds `1` to the relevant memory, and at the start of every tick both
memories are multiplied by `memoryRetention` (default `0.9`): the fraction of
memory kept each tick, not the fraction lost. Decay runs before the player acts,
so a fresh hit is at full strength when next observed. One value therefore
encodes both how many crimes were remembered and how recent they were.

Names are exported as `FEATURE_NAMES` and `ACTION_NAMES`; the Python side reads
them from the bridge's `meta` command so the two sides cannot drift.

## Node <-> Python bridge

`sim/bridge.ts` is newline-delimited JSON over stdin/stdout: `meta`, `reset`,
`observe`, `step` (with `actions` and optional `playerHostile`), `hostile`,
`state`, `close`. Build with `npm run sim:build`; `ml/sim_env.py` wraps it.

## XGBoost training pipeline

There is no REINFORCE trainer in `ml/`. The supervised route is:

1. `rule_policy.py` — deterministic baseline: hostile + close + healthy/aggressive → attack,
   hostile otherwise → move away, peaceful + close + trusting → interact, else move toward.
   `CLOSE_DISTANCE = 6 / (width + height) = 0.05` on the default 60x60 map (interact range
   6 cells); `src/eval.ts` uses the same constant. Out of sight `player_distance` is `1.0`,
   so "close" is false.
2. `collect.py` — replays the baseline with 25% random action exploration across seeds and
   writes `(features, action, reward, episode, agent, tick)` to `trajectories.npz`.
   Exploration ensures every state/action pair appears in the labels; the pure baseline is
   evaluated separately during training.
3. `label.py` — for each `(episode, agent)`, the N-step discounted return
   (`sum gamma^k * reward[t+k]`, horizon 5) labels the transition `1` when it exceeds the
   threshold (default 0), else `0`; writes `labeled.npz`.
4. `train_xgb.py` — XGBClassifier over the 12 features + 4 one-hot actions (16 inputs),
   episode-wise holdout, saves `xgb_model.json`. Both policies are evaluated on the
   **unseen** seeds `--eval-seed .. +--episodes - 1` (defaults 1000..1099, 100 episodes),
   far from the collection seeds 0..39. Each mean is printed with std, SEM, and action mix.
5. `export_onnx.py` — `onnxmltools.convert_xgboost` to `npc_policy.onnx` (opset 15),
   checked with `onnx.checker` and compared against the booster via `onnxruntime`.
   The converted model outputs `label` and `probabilities` `(N, 2)`; index `2*i + 1` is the
   good-outcome probability. It also writes 500 deterministic sample rows plus expected
   probabilities to `ml/parity_fixture.json` and copies both files into `public/`.
6. `run_pipeline.py` — runs all of the above in one command and takes the same seed flags.

Reward function:
damageTakenPenalty: 0.02,
deathPenalty: 10,
interactPay: 1,

Python dependencies are in `ml/requirements.txt`. System Python is externally managed,
so use a local virtualenv.

## Browser inference smoke test

`src/main.ts` loads `public/npc_policy.onnx` with `onnxruntime-web`, runs the 500 fixture
rows as one `[500, 16]` `Float32Array`, compares `probabilities[2*i + 1]` to the fixture,
and prints the maximum difference. It then builds 4 candidate rows for one NPC (12
features + each one-hot action), scores them in one batch, and prints the argmax action.
The browser runtime fetches its WASM binary from its default CDN path, so this check
needs network access; `npm run build` bundles the WASM asset into `dist/`.

## Commands

```bash
npm install
npm run build       # typecheck (src + sim) and bundle the browser demo
npm run sim:check   # determinism, feature ranges, 4-direction invariants, no Math.random
npm run sim:demo    # seeded Node demo
npm run dev         # Vite browser demo
python3 -m venv .venv
.venv/bin/python -m pip install -r ml/requirements.txt
npm run sim:build
.venv/bin/python ml/run_pipeline.py
```
