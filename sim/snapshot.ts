import type { World } from "./types.js";

export function snapshotWorld(world: World): unknown {
  return {
    tick: world.tick,
    finished: world.finished,
    rngState: world.rng.getState(),
    player: { ...world.player },
    npcs: world.npcs.map((npc) => ({ ...npc })),
    rewards: [...world.lastRewards],
    events: world.events.map((event) => ({ ...event })),
  };
}
