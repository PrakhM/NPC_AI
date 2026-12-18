import {
  ACTION_COUNT,
  FEATURE_NAMES,
  createWorld,
  observe,
  stepWorld,
  type Action,
  type World,
} from "../sim/index.js";

export type Policy = (world: World) => Action[] | Promise<Action[]>;

const CLOSE_DISTANCE = 0.05; // same as ml/rule_policy.py (interact range 6 / (width + height) 120)
const col = (name: string) => (FEATURE_NAMES as readonly string[]).indexOf(name);
const HIT_MEMORY = col("hit_memory");
const WITNESS_MEMORY = col("witness_memory");
const THREAT_MEMORY = 0.1;
const DISTANCE = col("player_distance");
const HEALTH = col("health");
const AGGRESSION = col("aggression");
const TRUST = col("trust_in_player");

/** Port of ml/rule_policy.py */
export const rulePolicy: Policy = (world) =>
  world.npcs.map((npc) => {
    const f = observe(world, npc.id);
    const threat = f[HIT_MEMORY]! > THREAT_MEMORY || f[WITNESS_MEMORY]! > THREAT_MEMORY;
    const close = f[DISTANCE]! <= CLOSE_DISTANCE;
    if (threat) return close && (f[HEALTH]! > 0.4 || f[AGGRESSION]! > 0.6) ? 3 : 1;
    return close && f[TRUST]! > 0.5 ? 2 : 0;
  });

/** Exploit detector: interact when in range, otherwise walk toward the player. */
export const alwaysInteractPolicy: Policy = (world) =>
  world.npcs.map((npc) => (observe(world, npc.id)[DISTANCE]! <= CLOSE_DISTANCE ? 2 : 0));

export interface RunStats {
  returns: number[]; // per episode: mean over NPCs of summed reward
  actionCounts: number[];
  deaths: number;
  scenarios: string[]; // hostility scenario of each episode
}

/** Same protocol as ml/train_xgb.py evaluate_policy: seed+episode worlds, hostile player on even episodes. */
export async function runEpisodes(
  policy: Policy,
  opts: { episodes?: number; seed?: number; npcCount?: number; maxTicks?: number; onProgress?: (done: number) => void } = {},
): Promise<RunStats> {
  const { episodes = 300, seed = 1000, npcCount = 4, maxTicks = 60 } = opts;
  const returns: number[] = [];
  const actionCounts: number[] = new Array<number>(ACTION_COUNT).fill(0);
  let deaths = 0;
  const scenarios: string[] = [];
  for (let ep = 0; ep < episodes; ep += 1) {
    const world = createWorld({ seed: seed + ep, npcCount, maxTicks, hostility: "scheduled" });
    scenarios.push(world.scenario);
    const totals: number[] = new Array<number>(npcCount).fill(0);
    while (!world.finished) {
      const actions = await policy(world);
      for (const a of actions) actionCounts[a]! += 1;
      stepWorld(world, actions);
      world.lastRewards.forEach((r, i) => (totals[i]! += r));
      deaths += world.events.filter((e) => e.type === "death").length;
    }
    returns.push(totals.reduce((s, v) => s + v, 0) / npcCount);
    if ((ep + 1) % 25 === 0) {
      opts.onProgress?.(ep + 1);
      await new Promise((resolve) => setTimeout(resolve)); // let the page repaint
    }
  }
  return { returns, actionCounts, deaths, scenarios };
}

export function summarize(name: string, s: RunStats): string {
  const n = s.returns.length;
  const mean = s.returns.reduce((a, b) => a + b, 0) / n;
  const std = Math.sqrt(s.returns.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  return `${name.padEnd(16)} | mean ${mean >= 0 ? "+" : ""}${mean.toFixed(3)} ± ${(std / Math.sqrt(n)).toFixed(3)} | deaths ${s.deaths} | actions ${s.actionCounts.join("/")}`;
}

/** Compare the browser's per-episode returns with python_returns.json (written by the pipeline). */
export async function compareWithPython(key: string, returns: number[], seed: number): Promise<string[]> {
  const response = await fetch("/python_returns.json");
  if (!response.ok) return ["python_returns.json not found (rerun the pipeline with --eval-episodes 300)"];
  const file = (await response.json()) as { seed: number; returns: Record<string, number[]> };
  const py = file.returns[key];
  if (!py || file.seed !== seed || py.length < returns.length) {
    return [`python_returns.json does not match (seed ${file.seed}, ${py?.length ?? 0} episodes)`];
  }
  const bad = returns
    .map((r, i) => ({ i, r, p: py[i]!, d: Math.abs(r - py[i]!) }))
    .filter((x) => x.d > 1e-3);
  const lines = [`${key}: episodes differing from Python by >1e-3: ${bad.length}/${returns.length}`];
  for (const x of bad.slice(0, 5)) {
    lines.push(`  ep ${x.i} (seed ${seed + x.i}) browser ${x.r.toFixed(4)} python ${x.p.toFixed(4)}`);
  }
  return lines;
}