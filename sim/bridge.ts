import { createInterface } from "node:readline";
import { stdin, stdout } from "node:process";
import { ACTION_NAMES } from "./actions.js";
import { FEATURE_NAMES, observeAll } from "./features.js";
import { snapshotWorld } from "./snapshot.js";
import type { SimConfig, World } from "./types.js";
import { createWorld, setPlayerHostile, stepWorld } from "./world.js";

interface Command {
  cmd: string;
  config?: Partial<SimConfig>;
  actions?: number[];
  playerHostile?: boolean;
  hostile?: boolean;
}

let world: World | null = null;

function reply(payload: unknown): void {
  stdout.write(`${JSON.stringify(payload)}\n`);
}

function requireWorld(): World {
  if (!world) throw new Error("no world: send a reset command first");
  return world;
}

function handle(line: string): void {
  let command: Command;
  try {
    command = JSON.parse(line) as Command;
  } catch {
    reply({ ok: false, error: "invalid JSON" });
    return;
  }

  try {
    switch (command.cmd) {
      case "meta":
        reply({ ok: true, actions: ACTION_NAMES, features: FEATURE_NAMES });
        break;
      case "reset":
        world = createWorld(command.config ?? {});
        if (command.playerHostile !== undefined) {
          setPlayerHostile(world, command.playerHostile);
        }
        reply({ ok: true, state: snapshotWorld(world) });
        break;
      case "hostile":
        setPlayerHostile(requireWorld(), Boolean(command.hostile));
        reply({ ok: true });
        break;
      case "observe":
        reply({ ok: true, features: observeAll(requireWorld()) });
        break;
      case "step": {
        const current = requireWorld();
        if (command.playerHostile !== undefined) {
          setPlayerHostile(current, command.playerHostile);
        }
        if (!command.actions) throw new Error("step: actions array is required");
        stepWorld(current, command.actions);
        reply({
          ok: true,
          rewards: [...current.lastRewards],
          features: observeAll(current),
          finished: current.finished,
          tick: current.tick,
          events: current.events,
        });
        break;
      }
      case "state":
        reply({ ok: true, state: snapshotWorld(requireWorld()) });
        break;
      case "close":
        reply({ ok: true });
        break;
      default:
        reply({ ok: false, error: `unknown command: ${command.cmd}` });
    }
  } catch (error) {
    reply({ ok: false, error: error instanceof Error ? error.message : String(error) });
  }
}

const rl = createInterface({ input: stdin });
rl.on("line", handle);
rl.on("close", () => process.exit(0));
