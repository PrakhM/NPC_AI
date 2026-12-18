import {
  ATTACK,
  INTERACT,
  isAction,
  MOVE_AWAY,
  MOVE_TOWARD,
  type Action,
} from "./actions.js";
import {
  canSee,
  clamp,
  clamp01,
  DIRECTIONS,
  directionToward,
  manhattan,
  opposite,
  type DirectionIndex,
} from "./math.js";
import { RNG } from "./rng.js";
import { DEFAULT_CONFIG, type NPC, type SimConfig, type Vec2, type World } from "./types.js";

export function createWorld(options: Partial<SimConfig> = {}): World {
  const config: SimConfig = { ...DEFAULT_CONFIG, ...options };
  if (config.npcCount < 1) throw new Error("createWorld: npcCount must be >= 1");
  if (config.seed < 0 || !Number.isFinite(config.seed)) {
    throw new Error("createWorld: seed must be a non-negative finite number");
  }

  const rng = new RNG(config.seed);
  const npcs: NPC[] = [];
  for (let id = 0; id < config.npcCount; id += 1) {
    npcs.push({
      id,
      x: rng.int(0, config.width + 1),
      y: rng.int(0, config.height + 1),
      money: rng.float(10, config.maxMoney * 0.6),
      health: config.maxHealth,
      maxHealth: config.maxHealth,
      aggression: rng.next(),
      trustInPlayer: rng.next(),
      alive: true,
      lastDamageTick: -1000,
      hitMemory: 0,
      witnessMemory: 0,
    });
  }

  return {
    tick: 0,
    finished: false,
    config,
    rng,
    player: {
      x: Math.floor(config.width / 2),
      y: Math.floor(config.height / 2),
      health: config.maxHealth,
      maxHealth: config.maxHealth,
      hostile: false,
    },
    npcs,
    events: [],
    lastRewards: new Array<number>(config.npcCount).fill(0),
    ...hostilityPlan(config),
  };
}

export const SCENARIOS = ["peaceful", "hostile", "turns_hostile", "calms_down", "burst"] as const;

/** Mixed hostility inside one episode, chosen from the seed with its own RNG stream. */
function hostilityPlan(config: SimConfig): { scenario: string; hostileFrom: number; hostileUntil: number } {
  if (config.hostility !== "scheduled") return { scenario: "manual", hostileFrom: 0, hostileUntil: 0 };
  const plan = new RNG(config.seed + 100003); // separate stream: never disturbs the world's own randomness
  const end = config.maxTicks;
  const lo = Math.floor(end / 6);
  const hi = Math.floor((2 * end) / 3);
  const scenario = SCENARIOS[plan.int(0, SCENARIOS.length)]!;
  if (scenario === "peaceful") return { scenario, hostileFrom: 0, hostileUntil: 0 };
  if (scenario === "hostile") return { scenario, hostileFrom: 0, hostileUntil: end + 1 };
  if (scenario === "turns_hostile") return { scenario, hostileFrom: plan.int(lo, hi + 1), hostileUntil: end + 1 };
  if (scenario === "calms_down") return { scenario, hostileFrom: 0, hostileUntil: plan.int(lo, hi + 1) };
  const hostileFrom = plan.int(lo, Math.floor(end / 2) + 1); // burst: hostile for a while, then calm again
  return { scenario, hostileFrom, hostileUntil: hostileFrom + plan.int(Math.floor(end / 6), Math.floor(end / 3) + 1) };
}

export function setPlayerHostile(world: World, hostile: boolean): void {
  world.player.hostile = hostile;
}

function moveEntity(entity: Vec2, direction: DirectionIndex, speed: number, config: SimConfig): void {
  const delta = DIRECTIONS[direction]!;
  entity.x = clamp(entity.x + delta.dx * speed, 0, config.width);
  entity.y = clamp(entity.y + delta.dy * speed, 0, config.height);
}

function stepPlayer(world: World, rewards: number[]): void {
  const { player, config, rng } = world;
  let target: NPC | undefined;

  if (player.hostile) {
    let nearest = Infinity;
    for (const npc of world.npcs) {
      if (!npc.alive) continue;
      const d = manhattan(player.x, player.y, npc.x, npc.y);
      if (d < nearest) {
        nearest = d;
        target = npc;
      }
    }
  }

  const direction: DirectionIndex = target
    ? directionToward(player.x, player.y, target.x, target.y, rng)
    : (rng.int(0, 4) as DirectionIndex);
  moveEntity(player, direction, config.playerSpeed, config);

  if (target && manhattan(player.x, player.y, target.x, target.y) <= config.attackRange) {
    const damage = config.attackDamage * rng.float(0.3, 0.7);
    target.health = clamp(target.health - damage, 0, target.maxHealth);
    target.lastDamageTick = world.tick;
    rewards[target.id] -= config.damageTakenPenalty * damage;
    target.hitMemory += 1;
    for (const other of world.npcs) {
      if (other.id === target.id || !other.alive) continue;
      if (canSee(other.x, other.y, target.x, target.y, config.perceptionRadius)) {
        other.witnessMemory += 1; // witnessed: it only knows what it saw
      }
    }
    world.events.push({
      tick: world.tick,
      type: "player-hit",
      npcId: target.id,
      amount: damage,
    });
  }
}

export function stepWorld(world: World, actions: readonly number[]): void {
  if (actions.length !== world.npcs.length) {
    throw new Error(`stepWorld: expected ${world.npcs.length} actions, got ${actions.length}`);
  }
  for (const action of actions) {
    if (!isAction(action)) throw new Error(`stepWorld: invalid action ${action}`);
  }

  world.tick += 1;
  world.events = [];
  const rewards = new Array<number>(world.npcs.length).fill(0);

  if (world.finished) {
    world.lastRewards = rewards;
    return;
  }

  for (const npc of world.npcs) {
    npc.hitMemory *= world.config.memoryRetention; // forgetting: older crimes fade
    npc.witnessMemory *= world.config.memoryRetention;
  }

  if (world.config.hostility === "scheduled") {
    world.player.hostile = world.tick >= world.hostileFrom && world.tick < world.hostileUntil;
  }
  stepPlayer(world, rewards);
  const { config, rng, player } = world;
  const gridDiagonal = config.width + config.height;

  for (let i = 0; i < world.npcs.length; i += 1) {
    const npc = world.npcs[i]!;
    if (!npc.alive) continue;
    const action: Action = actions[i] as Action;
    const d = manhattan(npc.x, npc.y, player.x, player.y);
    const closeness = 1 - clamp01(d / gridDiagonal);

    if (action === MOVE_TOWARD || action === MOVE_AWAY) {
      if (canSee(npc.x, npc.y, player.x, player.y, config.perceptionRadius)) {
        const toward = directionToward(npc.x, npc.y, player.x, player.y, rng);
        const direction = action === MOVE_AWAY ? opposite(toward) : toward;
        moveEntity(npc, direction, config.moveSpeed, config);
        const desirability = player.hostile ? -1 : 1;
        const sign = action === MOVE_TOWARD ? 1 : -1;
        rewards[i] += desirability * sign * 0.02 * closeness;
      } else {
        // blind: it cannot know where the player is, so it just wanders (no reward either way)
        moveEntity(npc, rng.int(0, 4) as DirectionIndex, config.moveSpeed, config);
      }
    } else if (action === INTERACT) {
      if (d <= config.interactRange) {
        const pay = config.interactPay * (0.5 + npc.trustInPlayer);
        npc.money = clamp(npc.money + pay, 0, config.maxMoney);
        npc.trustInPlayer = clamp01(npc.trustInPlayer + 0.08);
        rewards[i] += 0.05 * pay;
        world.events.push({ tick: world.tick, type: "interact", npcId: npc.id, amount: pay });
      } else {
        rewards[i] -= 0.02;
        world.events.push({ tick: world.tick, type: "interact-miss", npcId: npc.id });
      }
    } else if (action === ATTACK) {
      if (d <= config.attackRange) {
        const damage = config.attackDamage * (0.5 + npc.aggression);
        player.health = clamp(player.health - damage, 0, player.maxHealth);
        npc.trustInPlayer = clamp01(npc.trustInPlayer - 0.2);
        npc.aggression = clamp01(npc.aggression + 0.02);
        if (player.hostile) {
          rewards[i] += 0.4 + 0.02 * damage;
          const counter = damage * 0.3 * rng.float(0.5, 1);
          npc.health = clamp(npc.health - counter, 0, npc.maxHealth);
          npc.lastDamageTick = world.tick;
          rewards[i] -= 0.05 * counter;
        } else {
          rewards[i] -= 0.35;
        }
        world.events.push({ tick: world.tick, type: "attack", npcId: npc.id, amount: damage });
      } else {
        rewards[i] -= 0.02;
        world.events.push({ tick: world.tick, type: "attack-miss", npcId: npc.id });
      }
    }
  }

  for (let i = 0; i < world.npcs.length; i += 1) {
    const npc = world.npcs[i]!;
    if (npc.alive && npc.health <= 0) {
      npc.alive = false;
      rewards[i] -= config.deathPenalty;
      world.events.push({ tick: world.tick, type: "death", npcId: npc.id });
    }
  }

  if (player.health <= 0) {
    world.finished = true;
    world.events.push({ tick: world.tick, type: "player-down", npcId: -1 });
  }
  if (world.npcs.every((npc) => !npc.alive) || world.tick >= config.maxTicks) {
    world.finished = true;
  }

  world.lastRewards = rewards;
}
