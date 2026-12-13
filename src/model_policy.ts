import * as ort from "onnxruntime-web";
import { ACTION_COUNT, FEATURE_COUNT, observe, type Action, type World } from "../sim/index.js";

export const INPUT_WIDTH = FEATURE_COUNT + ACTION_COUNT; // 10 features + one-hot action = 14

export type ModelSession = ort.InferenceSession;

export async function loadModel(source: string | Uint8Array = "/npc_policy.onnx"): Promise<ModelSession> {
  ort.env.wasm.numThreads = 1;
  if (typeof source === "string") return ort.InferenceSession.create(source);
  return ort.InferenceSession.create(source);
}

export interface Decision {
  actions: Action[]; // one per NPC, in world.npcs order
  probs: number[][]; // probs[npc][action] = P(this action is good)
}

/** One batched model call: every NPC x every action, then argmax per NPC (same as model_actions in Python). */
export async function decide(session: ModelSession, world: World): Promise<Decision> {
  const n = world.npcs.length;
  const rows = new Float32Array(n * ACTION_COUNT * INPUT_WIDTH);
  world.npcs.forEach((npc, i) => {
    const features = observe(world, npc.id);
    for (let a = 0; a < ACTION_COUNT; a += 1) {
      const base = (i * ACTION_COUNT + a) * INPUT_WIDTH;
      for (let f = 0; f < FEATURE_COUNT; f += 1) rows[base + f] = features[f]!;
      rows[base + FEATURE_COUNT + a] = 1; // one-hot goes in columns 10..13
    }
  });

  const output = await session.run({
    input: new ort.Tensor("float32", rows, [n * ACTION_COUNT, INPUT_WIDTH]),
  });
  const p = output.probabilities!.data as Float32Array; // 2 values per row; index 1 = "good"

  const actions: Action[] = [];
  const probs: number[][] = [];
  for (let i = 0; i < n; i += 1) {
    const row: number[] = [];
    let best = 0;
    for (let a = 0; a < ACTION_COUNT; a += 1) {
      row.push(p[2 * (i * ACTION_COUNT + a) + 1]!);
      if (row[a]! > row[best]!) best = a; // strict ">" keeps the first max, like numpy argmax
    }
    actions.push(best as Action);
    probs.push(row);
  }
  return { actions, probs };
}