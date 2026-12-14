import { clamp01, manhattan } from "./math.js";
import type { World } from "./types.js";

export const FEATURE_NAMES = [
  "money",
  "health",
  "aggression",
  "trust_in_player",
  "player_distance",
  "nearest_npc_distance",
  "nearby_npc_count",
  "recently_damaged",
  "tick_phase",
  "hit_memory",
  "witness_memory",
] as const;

export const FEATURE_COUNT = FEATURE_NAMES.length;

export type FeatureVector = number[];

const DAMAGE_MEMORY_TICKS = 5;
const TICK_PHASE_PERIOD = 100;
const MEMORY_CAP = 5; // memory values above this count as fully alarmed

export function observe(world: World, npcId: number): FeatureVector {
  const npc = world.npcs[npcId];
  if (!npc) throw new Error(`observe: unknown npcId ${npcId}`);

  const { config, player } = world;
  const gridDiagonal = config.width + config.height;
  const playerDistance = manhattan(npc.x, npc.y, player.x, player.y) / gridDiagonal;

  let nearestNpcDistance = 1;
  let nearbyNpcCount = 0;
  for (const other of world.npcs) {
    if (other.id === npcId || !other.alive) continue;
    const d = manhattan(npc.x, npc.y, other.x, other.y);
    nearestNpcDistance = Math.min(nearestNpcDistance, d / gridDiagonal);
    if (d <= config.perceptionRadius) nearbyNpcCount += 1;
  }

  const recentDamage = world.tick - npc.lastDamageTick;
  return [
    clamp01(npc.money / config.maxMoney),
    clamp01(npc.health / npc.maxHealth),
    clamp01(npc.aggression),
    clamp01(npc.trustInPlayer),
    clamp01(playerDistance),
    clamp01(nearestNpcDistance),
    clamp01(nearbyNpcCount / Math.max(1, config.npcCount - 1)),
    recentDamage >= 0 && recentDamage <= DAMAGE_MEMORY_TICKS ? 1 : 0,
    (world.tick % TICK_PHASE_PERIOD) / TICK_PHASE_PERIOD,
    clamp01(npc.hitMemory / MEMORY_CAP),
    clamp01(npc.witnessMemory / MEMORY_CAP),
  ];
}

export function observeAll(world: World): FeatureVector[] {
  return world.npcs.map((npc) => observe(world, npc.id));
}
