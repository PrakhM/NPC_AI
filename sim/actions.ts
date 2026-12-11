export const ACTION_NAMES = ["move_toward", "move_away", "interact", "attack"] as const;

export type Action = 0 | 1 | 2 | 3;

export const ACTION_COUNT = ACTION_NAMES.length;

export const MOVE_TOWARD: Action = 0;
export const MOVE_AWAY: Action = 1;
export const INTERACT: Action = 2;
export const ATTACK: Action = 3;

export function isAction(value: number): value is Action {
  return Number.isInteger(value) && value >= 0 && value < ACTION_COUNT;
}

export function actionName(action: Action): string {
  return ACTION_NAMES[action];
}
