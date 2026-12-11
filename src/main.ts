import "./style.css";
import {
  type Action,
  FEATURE_NAMES,
  createWorld,
  observe,
  setPlayerHostile,
  stepWorld,
} from "../sim/index.js";

function policy(world: ReturnType<typeof createWorld>): Action[] {
  return world.npcs.map((npc) => {
    const features = observe(world, npc.id);
    if (features[5] === 1 && features[4] < 0.03) return 3;
    if (features[3] > 0.65 && features[4] < 0.03) return 2;
    return features[4] > 0.18 ? 1 : 0;
  });
}

const world = createWorld({ seed: 42, npcCount: 3, maxTicks: 80 });
const lines = [
  `features: ${FEATURE_NAMES.join(", ")}`,
  "actions: move_toward, move_away, interact, attack",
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
  app.innerHTML = "<h1>NPC AI</h1><p>4-direction grid simulation (seeded, deterministic).</p><pre id=\"log\"></pre>";
  const log = app.querySelector<HTMLPreElement>("#log");
  if (log) log.textContent = lines.join("\n");
}
