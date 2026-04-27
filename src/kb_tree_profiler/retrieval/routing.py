from __future__ import annotations

import re
from dataclasses import dataclass


SYSTEM_RAW_GLOBAL = "raw-global"
SYSTEM_HYBRID_GLOBAL = "raw-hybrid-global"
SYSTEM_PROFILE_RAW = "profile-route+raw-within-kb"
SYSTEM_PROFILE_TREE = "profile-route+tree-guided-within-kb"
SYSTEM_ORACLE_TREE = "oracle-kb+tree-guided-within-kb"

DEFAULT_SYSTEMS = [SYSTEM_RAW_GLOBAL, SYSTEM_PROFILE_RAW, SYSTEM_PROFILE_TREE]

ROUTING_MODE_LEGACY = "legacy"
ROUTING_MODE_MEDOID_ONLY = "medoid_only"
ROUTING_MODE_CENTROID_ONLY = "centroid_only"
ROUTING_MODE_PROTOTYPE_ONLY = "prototype_only"
ROUTING_MODE_PROTOTYPE_CHUNKS = "prototype_chunks"
ROUTING_MODE_PARENT_ONLY_DESCENDANTS = "parent_only_descendants"
ROUTING_MODE_MEDOID_PLUS_PROTOTYPE = "medoid_plus_prototype"
ROUTING_MODE_PROTOTYPE_PLUS_KEYWORDS = "prototype_plus_keywords"
ROUTING_MODE_MEDOID_PLUS_PROTOTYPE_PLUS_KEYWORDS = "medoid_plus_prototype_plus_keywords"

ROUTING_MODES = {
    ROUTING_MODE_LEGACY,
    ROUTING_MODE_MEDOID_ONLY,
    ROUTING_MODE_CENTROID_ONLY,
    ROUTING_MODE_PROTOTYPE_ONLY,
    ROUTING_MODE_PROTOTYPE_CHUNKS,
    ROUTING_MODE_PARENT_ONLY_DESCENDANTS,
    ROUTING_MODE_MEDOID_PLUS_PROTOTYPE,
    ROUTING_MODE_PROTOTYPE_PLUS_KEYWORDS,
    ROUTING_MODE_MEDOID_PLUS_PROTOTYPE_PLUS_KEYWORDS,
}

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
ROUTING_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(slots=True)
class RoutingConfig:
    mode: str = ROUTING_MODE_LEGACY
    alpha: float = 0.5
    beta: float = 0.5
    gamma: float = 0.2
    keyword_match: str = "token_overlap"


@dataclass(slots=True)
class NodeScoreRow:
    node_id: str
    level: int
    score: float
