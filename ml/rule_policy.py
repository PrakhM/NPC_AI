from __future__ import annotations

from typing import Mapping

CLOSE_DISTANCE = 0.03


def rule_action(features: Mapping[str, float]) -> int:
    hostile = features["player_hostile"] > 0.5
    close = features["player_distance"] <= CLOSE_DISTANCE
    health = features["health"]
    aggression = features["aggression"]
    trust = features["trust_in_player"]

    if hostile:
        if close and (health > 0.4 or aggression > 0.6):
            return 3
        return 1
    if close and trust > 0.5:
        return 2
    return 0
