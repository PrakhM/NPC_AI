import "./style.css";
import * as ort from "onnxruntime-web";
import {
  ACTION_NAMES,
  FEATURE_NAMES,
  createWorld,
  observe,
  setPlayerHostile,
  stepWorld,
} from "../sim/index.js";
import { type Policy, alwaysInteractPolicy, compareWithPython, rulePolicy, runEpisodes, summarize } from "./eval.js";
import { type ModelSession, decide, loadModel } from "./model_policy.js";

interface Fixture {
  input_width: number;
  rows: number[][];
  probabilities: number[][];
}

type World = ReturnType<typeof createWorld>;

function probabilities(output: ort.InferenceSession.ReturnType): Float32Array {
  return output.probabilities!.data as Float32Array;
}

async function onnxSmoke(world: World, lines: string[]): Promise<void> {
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create("/npc_policy.onnx");
  const response = await fetch("/parity_fixture.json");
  const fixture = (await response.json()) as Fixture;
  const width = fixture.input_width;

  const batch = new Float32Array(fixture.rows.length * width);
  for (let i = 0; i < fixture.rows.length; i += 1) {
    for (let j = 0; j < width; j += 1) batch[i * width + j] = fixture.rows[i]![j]!;
  }

  const parity = probabilities(
    await session.run({ input: new ort.Tensor("float32", batch, [fixture.rows.length, width]) }),
  );
  let maxDiff = 0;
  for (let i = 0; i < fixture.rows.length; i += 1) {
    const diff = Math.abs(parity[2 * i + 1]! - fixture.probabilities[i]![1]!);
    maxDiff = Math.max(maxDiff, diff);
  }
  lines.push(`onnx parity (${fixture.rows.length} rows) | max diff ${maxDiff.toExponential(2)}`);

  const npc = world.npcs.find((candidate) => candidate.alive);
  if (!npc) return;
  const features = observe(world, npc.id);
  const candidates = new Float32Array(ACTION_NAMES.length * width);
  for (let action = 0; action < ACTION_NAMES.length; action += 1) {
    for (let f = 0; f < features.length; f += 1) {
      candidates[action * width + f] = features[f]!;
    }
    candidates[action * width + features.length + action] = 1;
  }

  const scored = probabilities(
    await session.run({ input: new ort.Tensor("float32", candidates, [ACTION_NAMES.length, width]) }),
  );
  let best = 0;
  for (let action = 1; action < ACTION_NAMES.length; action += 1) {
    if (scored[2 * action + 1]! > scored[2 * best + 1]!) best = action;
  }
  lines.push(
    `onnx model_actions npc ${npc.id} | ${ACTION_NAMES[best]} ` +
      `| p=${scored[2 * best + 1]!.toFixed(4)}`,
  );
}

const SEED = 1000;
const BENCH_EPISODES = 300;
let session: ModelSession | null = null;

async function demo(useModel: boolean): Promise<string[]> {
  const out = [`demo | policy: ${useModel && session ? "model" : "rule"}`];
  const world = createWorld({ seed: 42, npcCount: 4, maxTicks: 60 });
  for (let i = 0; i < 40 && !world.finished; i += 1) {
    if (i === 15) setPlayerHostile(world, true);
    if (i === 30) setPlayerHostile(world, false);
    const decision = useModel && session ? await decide(session, world) : null;
    const actions = decision ? decision.actions : await rulePolicy(world);
    stepWorld(world, actions);
    out.push(
      `tick ${String(world.tick).padStart(2)} | hostile ${world.player.hostile ? "y" : "n"} ` +
        `| npc hp ${world.npcs.map((n) => n.health.toFixed(0)).join("/")} ` +
        `| money ${world.npcs.map((n) => n.money.toFixed(0)).join("/")}`,
    );
    if (decision) {
      world.npcs.forEach((npc, n) => {
        const p = decision.probs[n]!.map((v) => v.toFixed(2)).join(" ");
        out.push(`   npc ${npc.id} ${ACTION_NAMES[actions[n]!]!.padEnd(11)} | p(${ACTION_NAMES.join(" ")}) = ${p}`);
      });
    }
  }
  return out;
}

async function benchmark(show: (lines: string[]) => void): Promise<void> {
  const lines = [`benchmark | seeds ${SEED}..${SEED + BENCH_EPISODES - 1}`];
  const policies: [string, Policy][] = [
    ["rule baseline", rulePolicy],
    ["always-interact", alwaysInteractPolicy],
  ];
  if (session) {
    const s = session;
    policies.push(["xgboost policy", async (w) => (await decide(s, w)).actions]);
  }
  for (const [name, policy] of policies) {
    const stats = await runEpisodes(policy, {
      episodes: BENCH_EPISODES,
      seed: SEED,
      onProgress: (done) => show([...lines, `${name}: ${done}/${BENCH_EPISODES} episodes`]),
    });
    lines.push(summarize(name, stats), ...(await compareWithPython(name, stats.returns, SEED)));
    show(lines);
  }
}

async function start(): Promise<void> {
  const header = [`features: ${FEATURE_NAMES.join(", ")}`, `actions: ${ACTION_NAMES.join(", ")}`, ""];
  try {
    session = await loadModel();
    header.push("model loaded");
  } catch (error: unknown) {
    header.push(`model failed to load (${error instanceof Error ? error.message : String(error)}); using rule policy`);
  }

  const app = document.querySelector<HTMLDivElement>("#app");
  if (!app) return;
  app.innerHTML =
    "<h1>NPC AI</h1><p>4-direction grid simulation (seeded, deterministic).</p>" +
    '<p><button id="demo-model">Demo: model</button> <button id="demo-rule">Demo: rule</button> ' +
    `<button id="bench">Benchmark (${BENCH_EPISODES} episodes)</button></p><pre id="log"></pre>`;
  const log = app.querySelector<HTMLPreElement>("#log")!;
  const show = (lines: string[]) => (log.textContent = lines.join("\n"));
  show(header);

  const run = async (task: () => Promise<string[] | void>) => {
    const buttons = app.querySelectorAll("button");
    buttons.forEach((b) => (b.disabled = true));
    try {
      const result = await task();
      if (result) show([...header, ...result]);
    } catch (error: unknown) {
      show([...header, `error: ${error instanceof Error ? error.message : String(error)}`]);
    } finally {
      buttons.forEach((b) => (b.disabled = false));
    }
  };
  app.querySelector("#demo-model")!.addEventListener("click", () => void run(() => demo(true)));
  app.querySelector("#demo-rule")!.addEventListener("click", () => void run(() => demo(false)));
  app.querySelector("#bench")!.addEventListener("click", () => void run(() => benchmark((l) => show([...header, ...l]))));

  // existing 500-row parity check, appended to the header when it finishes
  const world = createWorld({ seed: 42, npcCount: 3, maxTicks: 80 });
  const smoke: string[] = [];
  await onnxSmoke(world, smoke).catch((error: unknown) => {
    smoke.push(`onnx smoke failed: ${error instanceof Error ? error.message : String(error)}`);
  });
  header.push(...smoke);
  show(header);
}

void start();