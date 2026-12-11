import { actionName, type Action } from "./actions.js";
import { FEATURE_NAMES, observe } from "./features.js";
import { snapshotWorld } from "./snapshot.js";
import { createWorld, setPlayerHostile, stepWorld } from "./world.js";

function scriptedPolicy(world: ReturnType<typeof createWorld>): Action[] {
  return world.npcs.map((npc) => {
    const features = observe(world, npc.id);
    if (features[5] === 1 && features[4] < 0.03) return 3;
    if (features[3] > 0.7 && features[4] < 0.03) return 2;
    return features[4] > 0.18 ? 1 : 0;
  });
}

const world = createWorld({ seed: 42, npcCount: 3, maxTicks: 40 });
console.log("features:", FEATURE_NAMES.join(", "));
console.log("initial:", JSON.stringify(snapshotWorld(world)));

for (let i = 0; i < 12; i += 1) {
  if (i === 6) setPlayerHostile(world, true);
  const actions = scriptedPolicy(world);
  stepWorld(world, actions);
  console.log(
    `tick ${world.tick}: actions=[${actions.map(actionName).join(", ")}] ` +
      `player=(${world.player.x},${world.player.y}) hp=${world.player.health.toFixed(1)} ` +
      `rewards=[${world.lastRewards.map((r) => r.toFixed(3)).join(", ")}] ` +
      `events=${world.events.map((e) => e.type).join(",") || "-"}`,
  );
}

console.log("final:", JSON.stringify(snapshotWorld(world)));
