from __future__ import annotations

from typing import Mapping

CLOSE_DISTANCE = 0.05
THREAT_MEMORY = 0.1  # memory features are scaled by 5; 0.1 is about half a hit's worth left


def rule_action(features: Mapping[str, float]) -> int:
    # The NPC cannot see the player's mood. It only acts on crimes it still remembers.
    threat = features["hit_memory"] > THREAT_MEMORY or features["witness_memory"] > THREAT_MEMORY
    close = features["player_distance"] <= CLOSE_DISTANCE
    health = features["health"]
    aggression = features["aggression"]
    trust = features["trust_in_player"]

    if threat:
        if close and (health > 0.4 or aggression > 0.6):
            return 3
        return 1
    if close and trust > 0.5:
        return 2
    return 0
