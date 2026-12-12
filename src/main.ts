import "./style.css";
import * as ort from "onnxruntime-web";
import {
  ACTION_NAMES,
  type Action,
  FEATURE_NAMES,
  createWorld,
  observe,
  setPlayerHostile,
  stepWorld,
} from "../sim/index.js";

interface Fixture {
  input_width: number;
  rows: number[][];
  probabilities: number[][];
}

type World = ReturnType<typeof createWorld>;

function policy(world: World): Action[] {
  return world.npcs.map((npc) => {
    const features = observe(world, npc.id);
    if (features[5] === 1 && features[4] < 0.03) return 3;
    if (features[3] > 0.65 && features[4] < 0.03) return 2;
    return features[4] > 0.18 ? 1 : 0;
  });
}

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

const world = createWorld({ seed: 42, npcCount: 3, maxTicks: 80 });
const lines = [
  `features: ${FEATURE_NAMES.join(", ")}`,
  `actions: ${ACTION_NAMES.join(", ")}`,
  "",
];

for (let i = 0; i < 40; i += 1) {
  if (i === 15) setPlayerHostile(world, true);
  if (i === 30) setPlayerHostile(world, false);
  stepWorld(world, policy(world));
  lines.push(
    `tick ${String(world.tick).padStart(2)} | player (${world.player.x},${world.player.y}) ` +
      `hp ${world.player.health.toFixed(1)} | npc hp ${world.npcs.map((n) => n.health.toFixed(0)).join("/")} ` +
      `| money ${world.npcs.map((n) => n.money.toFixed(0)).join("/")} ` +
      `| ${world.events.map((e) => e.type).join(",") || "-"}`,
  );
}

const app = document.querySelector<HTMLDivElement>("#app");
if (app) {
  app.innerHTML =
    '<h1>NPC AI</h1><p>4-direction grid simulation (seeded, deterministic).</p><pre id="log"></pre>';
  const log = app.querySelector<HTMLPreElement>("#log");
  if (log) log.textContent = lines.join("\n");

  void onnxSmoke(world, lines)
    .catch((error: unknown) => {
      lines.push(`onnx smoke failed: ${error instanceof Error ? error.message : String(error)}`);
    })
    .then(() => {
      if (log) log.textContent = lines.join("\n");
    });
}
