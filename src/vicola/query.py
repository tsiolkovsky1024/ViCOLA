"""Natural-language query parsing for the public query types."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from .models import QuerySpec


OBJECTS = ("person", "pedestrian", "car", "truck", "bus", "bicycle", "motorcycle")
COLORS = ("red", "blue", "white", "black", "yellow", "green", "silver")
ACTION_PATTERNS: Dict[str, tuple] = {
    "turn_left": ("turning left", "turn left", "left turn"),
    "turn_right": ("turning right", "turn right", "right turn"),
    "u_turn": ("u-turn", "u turn"),
    "crossing": ("crossing", "crosswalk"),
}


class QueryParser:
    def __init__(self, encoder: Any) -> None:
        self.encoder = encoder

    def parse(self, text: str, *, budget: Optional[int] = None) -> QuerySpec:
        lower = str(text).lower()
        objects = set()
        for value in OBJECTS:
            if re.search(r"\b{}\b".format(re.escape(value)), lower):
                objects.add("person" if value in {"person", "pedestrian"} else value)
        colors = {value for value in COLORS if re.search(r"\b{}\b".format(value), lower)}
        actions = {
            name
            for name, patterns in ACTION_PATTERNS.items()
            if any(pattern in lower for pattern in patterns)
        }
        if actions and colors:
            kind = "action_color"
        elif actions:
            kind = "action"
        elif re.search(r"\b(how many|count|number of)\b", lower):
            kind = "count"
        elif re.search(r"\b(average|total|aggregate)\b", lower):
            kind = "aggregation"
        else:
            kind = "selection"
        return QuerySpec(
            raw_text=text,
            embedding=self.encoder.encode_text(text),
            objects=objects,
            actions=actions,
            colors=colors,
            query_kind=kind,
            verification_budget=max(0, int(budget or 0)),
        )
