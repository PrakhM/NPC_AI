import type { RNG } from "./rng.js";

export interface DirectionDelta {
  readonly dx: number;
  readonly dy: number;
}

export type DirectionIndex = 0 | 1 | 2 | 3;

export const DIRECTIONS: readonly DirectionDelta[] = [
  { dx: 1, dy: 0 },
  { dx: -1, dy: 0 },
  { dx: 0, dy: 1 },
  { dx: 0, dy: -1 },
];

export const DIRECTION_NAMES = ["right", "left", "down", "up"] as const;

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

export function manhattan(ax: number, ay: number, bx: number, by: number): number {
  return Math.abs(ax - bx) + Math.abs(ay - by);
}

/** The one sight rule: used for seeing the player and for witnessing crimes. */
export function canSee(ax: number, ay: number, bx: number, by: number, radius: number): boolean {
  return manhattan(ax, ay, bx, by) <= radius;
}

export function opposite(direction: DirectionIndex): DirectionIndex {
  return (direction ^ 1) as DirectionIndex;
}

export function directionToward(
  fromX: number,
  fromY: number,
  toX: number,
  toY: number,
  rng: RNG,
): DirectionIndex {
  const dx = toX - fromX;
  const dy = toY - fromY;
  if (dx === 0 && dy === 0) return rng.int(0, 4) as DirectionIndex;

  const absX = Math.abs(dx);
  const absY = Math.abs(dy);
  if (absX === absY) {
    if (rng.chance(0.5)) return dx > 0 ? 0 : 1;
    return dy > 0 ? 2 : 3;
  }
  return absX > absY ? (dx > 0 ? 0 : 1) : dy > 0 ? 2 : 3;
}
