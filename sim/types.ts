import type { RNG } from "./rng.js";

export interface Vec2 {
  x: number;
  y: number;
}

export interface Player extends Vec2 {
  health: number;
  maxHealth: number;
  hostile: boolean;
}

export interface NPC extends Vec2 {
  id: number;
  money: number;
  health: number;
  maxHealth: number;
  aggression: number;
  trustInPlayer: number;
  alive: boolean;
  lastDamageTick: number;
  hitMemory: number; // decaying memory of being hit by the player (+1 per hit)
  witnessMemory: number; // decaying memory of seeing the player hit someone else (+1 per hit seen)
}

export interface SimConfig {
  seed: number;
  width: number;
  height: number;
  npcCount: number;
  maxMoney: number;
  maxHealth: number;
  moveSpeed: number;
  playerSpeed: number;
  perceptionRadius: number; // how far an NPC sees (the player and crimes)
  hostility: "manual" | "scheduled"; // scheduled: the world picks a hostility plan from the seed
  memoryRetention: number; // fraction of crime memory kept each tick (0.9 keeps 90%)
  interactRange: number;
  attackRange: number;
  attackDamage: number;
  damageTakenPenalty: number;
  deathPenalty: number;
  interactPay: number;
  maxTicks: number;
}

export const DEFAULT_CONFIG: SimConfig = {
  seed: 1,
  width: 60,
  height: 60,
  npcCount: 4,
  maxMoney: 100,
  maxHealth: 100,
  moveSpeed: 2,
  playerSpeed: 2,
  perceptionRadius: 30,
  hostility: "manual",
  memoryRetention: 0.9,
  interactRange: 6,
  attackRange: 5,
  attackDamage: 8,
  damageTakenPenalty: 0.02,
  deathPenalty: 10,
  interactPay: 1.3,
  maxTicks: 500,
};

export type SimEventType =
  | "interact"
  | "interact-miss"
  | "attack"
  | "attack-miss"
  | "player-hit"
  | "death"
  | "player-down";

export interface SimEvent {
  tick: number;
  type: SimEventType;
  npcId: number;
  amount?: number;
}

export interface World {
  tick: number;
  finished: boolean;
  config: SimConfig;
  rng: RNG;
  player: Player;
  npcs: NPC[];
  events: SimEvent[];
  lastRewards: number[];
  scenario: string; // name of the hostility plan ("manual" when not scheduled)
  hostileFrom: number; // player is hostile on ticks in [hostileFrom, hostileUntil)
  hostileUntil: number;
}
