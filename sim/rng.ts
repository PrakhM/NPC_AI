export class RNG {
  private stateValue: number;

  constructor(seed: number) {
    this.stateValue = seed >>> 0;
  }

  next(): number {
    this.stateValue = (this.stateValue + 0x6d2b79f5) >>> 0;
    let t = this.stateValue;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  float(min: number, max: number): number {
    return min + (max - min) * this.next();
  }

  int(minInclusive: number, maxExclusive: number): number {
    return minInclusive + Math.floor(this.next() * (maxExclusive - minInclusive));
  }

  chance(probability: number): boolean {
    return this.next() < probability;
  }

  pick<T>(items: readonly T[]): T {
    if (items.length === 0) throw new Error("RNG.pick: empty array");
    return items[this.int(0, items.length)]!;
  }

  fork(salt = 0x9e3779b9): RNG {
    return new RNG((this.stateValue ^ salt) >>> 0);
  }

  getState(): number {
    return this.stateValue >>> 0;
  }

  setState(state: number): void {
    this.stateValue = state >>> 0;
  }
}

export function mulberry32(seed: number): () => number {
  const rng = new RNG(seed);
  return () => rng.next();
}
