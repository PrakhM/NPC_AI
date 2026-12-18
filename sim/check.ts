import { strict as assert } from "node:assert";
import { readFileSync, readdirSync } from "node:fs";
import { ACTION_COUNT, ACTION_NAMES, type Action } from "./actions.js";
import { FEATURE_COUNT, FEATURE_NAMES, observe, observeAll } from "./features.js";
import { snapshotWorld } from "./snapshot.js";
import { createWorld, setPlayerHostile, stepWorld } from "./world.js";
import type { Vec2, World } from "./types.js";

function run(seed: number, hostileAt: number): unknown {
  const world = createWorld({ seed, npcCount: 3, maxTicks: 30 });
  for (let tick = 0; tick < 30; tick += 1) {
    if (tick === hostileAt) setPlayerHostile(world, true);
    const actions = world.npcs.map((_, i) => ((i + tick) % ACTION_COUNT) as Action);
    stepWorld(world, actions);
    for (const features of observeAll(world)) {
      assert.equal(features.length, FEATURE_COUNT);
      for (const value of features) {
        assert.ok(Number.isFinite(value) && value >= 0 && value <= 1, `bad feature: ${value}`);
      }
    }
  }
  return snapshotWorld(world);
}

function assertCardinal(before: Vec2, after: Vec2, speed: number): void {
  assert.ok(Number.isInteger(after.x) && Number.isInteger(after.y));
  const dx = Math.abs(after.x - before.x);
  const dy = Math.abs(after.y - before.y);
  assert.ok(dx === 0 || dy === 0, `movement was not axis-aligned: ${dx}, ${dy}`);
  assert.ok(dx + dy <= speed, `movement exceeded speed: ${dx + dy} > ${speed}`);
}

function checkGrid(): void {
  const world: World = createWorld({ seed: 11, npcCount: 3, maxTicks: 25 });
  for (let tick = 0; tick < 25; tick += 1) {
    if (tick === 10) setPlayerHostile(world, true);
    const prevNpcs = world.npcs.map((npc) => ({ x: npc.x, y: npc.y }));
    const prevPlayer = { x: world.player.x, y: world.player.y };
    const actions: Action[] = world.npcs.map((_, i) => (i % 2 === 0 ? 0 : 1));
    stepWorld(world, actions);
    assertCardinal(prevPlayer, world.player, world.config.playerSpeed);
    for (let i = 0; i < world.npcs.length; i += 1) {
      assertCardinal(prevNpcs[i]!, world.npcs[i]!, world.config.moveSpeed);
    }
  }
}

assert.deepEqual(ACTION_NAMES, ["move_toward", "move_away", "interact", "attack"]);
assert.equal(FEATURE_NAMES.length, 12);
assert.deepEqual(run(7, 5), run(7, 5));
assert.notDeepEqual(run(7, 5), run(8, 5));
checkGrid();

const badWorld = createWorld({ seed: 1, npcCount: 2 });
assert.throws(() => stepWorld(badWorld, [0, 9]));
assert.throws(() => stepWorld(badWorld, [0]));

const forbiddenCall = "Math" + ".random";
const simDir = new URL("../../sim/", import.meta.url);
for (const file of readdirSync(simDir)) {
  if (!file.endsWith(".ts")) continue;
  const source = readFileSync(new URL(file, simDir), "utf8");
  assert.ok(!source.includes(forbiddenCall), `${file} must not call ${forbiddenCall}`);
}

console.log(
  `sim checks passed (${ACTION_COUNT} actions, ${FEATURE_COUNT} features, 4-direction grid, deterministic)`,
);

{
  // forgetting: with a peaceful player, memory shrinks by exactly memoryRetention per tick
  const world = createWorld({ seed: 1, npcCount: 2 });
  world.npcs[0]!.hitMemory = 1;
  stepWorld(world, [0, 0]);
  assert.ok(Math.abs(world.npcs[0]!.hitMemory - world.config.memoryRetention) < 1e-12);
}

{
  // vision: an NPC far from the player cannot see it, a close one can
  const world = createWorld({ seed: 3, npcCount: 2 });
  world.player.x = 30;
  world.player.y = 30;
  world.npcs[0]!.x = 32;
  world.npcs[0]!.y = 30;
  world.npcs[1]!.x = 0;
  world.npcs[1]!.y = 0;
  const visible = FEATURE_NAMES.indexOf("player_visible");
  const distance = FEATURE_NAMES.indexOf("player_distance");
  assert.equal(observe(world, 0)[visible], 1);
  assert.equal(observe(world, 1)[visible], 0);
  assert.equal(observe(world, 1)[distance], 1);
}

{
  // scheduled hostility: deterministic per seed, follows its window, and all five scenarios occur
  const seen = new Set<string>();
  for (let seed = 0; seed < 200; seed += 1) {
    const a = createWorld({ seed, maxTicks: 60, hostility: "scheduled" });
    const b = createWorld({ seed, maxTicks: 60, hostility: "scheduled" });
    assert.equal(a.scenario, b.scenario);
    assert.equal(a.hostileFrom, b.hostileFrom);
    seen.add(a.scenario);
    for (let t = 0; t < 60 && !a.finished; t += 1) {
      stepWorld(a, a.npcs.map(() => 0));
      assert.equal(a.player.hostile, a.tick >= a.hostileFrom && a.tick < a.hostileUntil);
    }
  }
  assert.equal(seen.size, 5);
}
