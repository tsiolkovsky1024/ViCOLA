"""Natural-language query parsing for the public query types."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from .models import QuerySpec


OBJECTS = ("person", "pedestrian", "car", "truck", "bus", "bicycle", "motorcycle")
COLORS = ("red", "blue", "white", "black", "yellow", "green", "silver")
# Words surrounding stored class and color tags in simple index queries.
INDEX_WORDS = set("a all an and are average count find how many number of show the total".split())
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
        words = set(re.findall(r"[a-z0-9]+", lower))
        objects = set()
        recognized = INDEX_WORDS.union(COLORS)
        for value in OBJECTS:
            aliases = {value, value + "s"}
            if value == "bus":
                aliases = {"bus", "buses"}
            elif value == "person":
                aliases.add("people")
            if words.intersection(aliases):
                objects.add("person" if value in {"person", "pedestrian"} else value)
                recognized.update(aliases)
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
        embedding = None
        if actions or not (objects or colors) or not words.issubset(recognized):
            if self.encoder is None:
                raise RuntimeError("This query requires a text encoder")
            embedding = self.encoder.encode_text(text)
        return QuerySpec(
            raw_text=text,
            embedding=embedding,
            objects=objects,
            actions=actions,
            colors=colors,
            query_kind=kind,
            verification_budget=max(0, int(budget or 0)),
        )
