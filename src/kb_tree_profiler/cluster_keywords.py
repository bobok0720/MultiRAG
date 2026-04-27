from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _SKLEARN_STOPWORDS
except Exception:  # pragma: no cover - optional in lightweight environments.
    _SKLEARN_STOPWORDS = frozenset()


EmbeddingFn = Callable[[list[str]], list[list[float]] | np.ndarray]

BASE_STOPWORDS = frozenset(
    {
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
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "with",
    }
)
STOPWORDS = frozenset(set(BASE_STOPWORDS) | set(_SKLEARN_STOPWORDS))
GENERIC_STOP_PHRASES = frozenset(
    {
        "abstract",
        "appendix",
        "conclusion",
        "conclusions",
        "experimental results",
        "future work",
        "introduction",
        "materials and methods",
        "method",
        "methods",
        "related work",
        "results",
        "supplementary material",
        "this paper",
        "this study",
    }
)
INTRO_SECTION_HINTS = frozenset(
    {
        "abstract",
        "background",
        "conclusion",
        "discussion",
        "finding",
        "findings",
        "intro",
        "introduction",
        "overview",
        "result",
        "results",
        "summary",
    }
)
EXCLUDED_ENTITY_LABELS = frozenset({"CARDINAL", "DATE", "MONEY", "ORDINAL", "PERCENT", "QUANTITY", "TIME"})

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
DOI_RE = re.compile(r"\bdoi\s*:\s*\S+|\b10\.\d{4,9}/\S+\b", flags=re.IGNORECASE)
BRACKET_CITATION_RE = re.compile(r"\[(?:\d+(?:\s*,\s*\d+)*|\d+\s*-\s*\d+)\]")
AUTHOR_YEAR_CITATION_RE = re.compile(
    r"\((?:[A-Z][A-Za-z'`.-]+(?:\s+et al\.)?,?\s*\d{4}[a-z]?(?:;\s*)?)+\)"
)
REPEATED_JUNK_RE = re.compile(r"([^\w\s])\1{3,}")
ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9-]{1,}$")
TITLE_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}|of|for|and|the)){0,4}\b")


DEFAULT_CLUSTER_KEYWORD_CONFIG: dict[str, Any] = {
    "enabled": True,
    "spacy": {
        "model": "en_core_web_sm",
        "fallback_models": ["en_core_web_md", "en_core_web_lg"],
    },
    "text": {
        "min_chunk_chars": 40,
        "max_chars_per_chunk": 1400,
        "max_duplicate_text_occurrences": 2,
        "custom_stop_phrases": [],
    },
    "filters": {
        "excluded_chunk_types": ["references"],
        "excluded_index_tiers": ["low_priority"],
        "drop_appendix": True,
        "drop_references": True,
        "allowed_chunk_types": [],
    },
    "boosts": {
        "title": 2.4,
        "heading": 1.7,
        "intro_section": 1.35,
        "retrieval_priority": {"high": 1.35, "normal": 1.0, "low": 0.85},
        "index_tier": {"primary": 1.15, "secondary": 1.0, "low_priority": 0.75},
        "chunk_type": {
            "body_paragraph": 1.0,
            "code_pseudocode": 0.75,
            "figures_captions": 0.85,
            "heading": 1.1,
            "references": 0.0,
            "tables": 0.95,
        },
    },
    "candidate_generation": {
        "min_ngram": 1,
        "max_ngram": 3,
        "min_chars": 3,
        "max_chars": 84,
        "min_tokens": 1,
        "max_tokens": 6,
        "max_candidates_per_cluster": 120,
        "semantic_candidate_limit": 48,
    },
    "scoring": {
        "lexical_weight": 0.72,
        "semantic_weight": 0.18,
        "coverage_weight": 0.10,
        "specificity_weight": 0.0,
        "entity_bonus": 0.04,
        "noun_phrase_bonus": 0.02,
    },
    "diversity": {
        "substring_overlap_threshold": 0.9,
        "token_jaccard_threshold": 0.8,
        "mmr_lambda": 0.76,
    },
    "output": {
        "top_keyphrases": 8,
        "top_keywords": 8,
        "top_entities": 5,
        "max_label_words": 6,
        "include_diagnostics": True,
    },
    "parent": {
        "candidate_generation": {"max_ngram": 3},
        "scoring": {
            "coverage_weight": 0.15,
            "semantic_weight": 0.12,
            "specificity_weight": -0.04,
        },
        "output": {"top_keyphrases": 6, "max_label_words": 5},
    },
    "child": {
        "candidate_generation": {"max_ngram": 4},
        "scoring": {
            "coverage_weight": 0.08,
            "semantic_weight": 0.22,
            "specificity_weight": 0.05,
        },
        "output": {"top_keyphrases": 8, "max_label_words": 6},
    },
}


@dataclass(slots=True)
class KeywordChunk:
    chunk_id: str
    text: str
    chunk_type: str = "body_paragraph"
    doc_title: str = ""
    major_section: str = ""
    subsection: str = ""
    retrieval_priority: str = "normal"
    index_tier: str = "primary"
    is_reference: bool = False
    is_appendix: bool = False
    is_heading: bool = False


@dataclass(slots=True)
class KeywordCluster:
    cluster_id: str
    level: str
    centroid_embedding: list[float]
    member_chunks: list[KeywordChunk]


@dataclass(slots=True)
class WeightedTextSpan:
    chunk_id: str
    span_type: str
    text: str
    normalized_text: str
    weight: float


@dataclass(slots=True)
class ClusterDocument:
    cluster_id: str
    level: str
    centroid_embedding: np.ndarray
    spans: list[WeightedTextSpan]
    raw_chunk_count: int
    selected_chunk_count: int
    filtered_chunk_count: int
    member_chunk_ids: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CandidatePhrase:
    phrase: str
    normalized_phrase: str
    token_count: int
    source_types: set[str] = field(default_factory=set)
    surface_forms: Counter[str] = field(default_factory=Counter)
    entity_labels: set[str] = field(default_factory=set)
    chunk_ids: set[str] = field(default_factory=set)
    weighted_frequency: float = 0.0
    lexical_score: float = 0.0
    lexical_score_norm: float = 0.0
    centroid_similarity: float = 0.0
    centroid_similarity_norm: float = 0.0
    coverage_score: float = 0.0
    specificity_score: float = 0.0
    final_score: float = 0.0
    embedding: list[float] = field(default_factory=list)

    @property
    def is_entity(self) -> bool:
        return "entity" in self.source_types

    def display_phrase(self) -> str:
        if self.surface_forms:
            return max(self.surface_forms.items(), key=lambda item: (item[1], len(item[0])))[0]
        return self.phrase


@dataclass(slots=True)
class ClusterKeywordProfile:
    cluster_id: str
    level: str
    label: str
    top_keyphrases: list[str]
    top_keywords: list[str]
    top_entities: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def resolve_cluster_keyword_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if not config:
        return _deep_merge(DEFAULT_CLUSTER_KEYWORD_CONFIG, {})
    return _deep_merge(DEFAULT_CLUSTER_KEYWORD_CONFIG, dict(config))


def _level_bucket(level: str | int | None) -> str:
    if isinstance(level, str):
        normalized = level.strip().lower()
        if normalized in {"child", "leaf"}:
            return "child"
        if normalized in {"parent", "root", "internal"}:
            return "parent"
    if isinstance(level, int):
        return "child" if level <= 0 else "parent"
    return "child"


def _resolve_level_config(config: Mapping[str, Any] | None, level: str | int | None) -> dict[str, Any]:
    resolved = resolve_cluster_keyword_config(config)
    bucket = _level_bucket(level)
    if str(resolved.get("_resolved_level_bucket", "")).strip().lower() == bucket:
        return resolved
    if bucket in resolved:
        resolved = _deep_merge(resolved, resolved[bucket])
    resolved["_resolved_level_bucket"] = bucket
    return resolved


def preprocess_cluster_text(
    text: str,
    config: Mapping[str, Any] | None = None,
    *,
    lowercase: bool = False,
) -> str:
    """Normalize cluster text while keeping technical terms and acronyms intact."""

    _ = resolve_cluster_keyword_config(config)
    cleaned = unicodedata.normalize("NFKC", text or "")
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = DOI_RE.sub(" ", cleaned)
    cleaned = BRACKET_CITATION_RE.sub(" ", cleaned)
    cleaned = AUTHOR_YEAR_CITATION_RE.sub(" ", cleaned)
    cleaned = REPEATED_JUNK_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


def _is_acronym(text: str) -> bool:
    return bool(ACRONYM_RE.match(text.strip()))


def _tokenize_phrase(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _normalize_phrase(text: str, settings: Mapping[str, Any]) -> str:
    phrase = preprocess_cluster_text(text, settings, lowercase=False)
    phrase = re.sub(r"[\u2010-\u2015]", "-", phrase)
    phrase = re.sub(r"[\"'`]+", "", phrase)
    phrase = re.sub(r"\s*[-_/]\s*", " ", phrase)
    phrase = re.sub(r"\s+", " ", phrase).strip(" ,;:.()[]{}")
    if not phrase:
        return ""
    words = TOKEN_RE.findall(phrase)
    if len(words) > 1:
        while words and words[0].lower() in {"a", "an", "the", "this", "these", "those"}:
            words.pop(0)
        while words and words[-1].lower() in {"using", "via", "based"}:
            words.pop()
    normalized = " ".join(words).strip()
    if not normalized:
        return ""
    return normalized.lower()


def _is_low_quality_phrase(
    original_phrase: str,
    normalized_phrase: str,
    settings: Mapping[str, Any],
    *,
    source_type: str,
) -> bool:
    candidate_cfg = dict(settings.get("candidate_generation", {}))
    min_chars = max(1, int(candidate_cfg.get("min_chars", 3)))
    max_chars = max(min_chars, int(candidate_cfg.get("max_chars", 84)))
    min_tokens = max(1, int(candidate_cfg.get("min_tokens", 1)))
    max_tokens = max(min_tokens, int(candidate_cfg.get("max_tokens", 6)))
    custom_stop_phrases = {
        _normalize_phrase(phrase, settings)
        for phrase in settings.get("text", {}).get("custom_stop_phrases", [])
        if isinstance(phrase, str) and phrase.strip()
    }

    if not normalized_phrase:
        return True
    if len(normalized_phrase) < min_chars or len(normalized_phrase) > max_chars:
        return True
    if normalized_phrase in GENERIC_STOP_PHRASES or normalized_phrase in custom_stop_phrases:
        return True
    if re.fullmatch(r"[\d\s.-]+", normalized_phrase):
        return True
    if len(set(normalized_phrase)) == 1:
        return True

    tokens = _tokenize_phrase(normalized_phrase)
    if len(tokens) < min_tokens or len(tokens) > max_tokens:
        return True
    if all(token in STOPWORDS for token in tokens):
        return True
    if source_type == "ngram" and len(tokens) > 1 and (tokens[0] in STOPWORDS or tokens[-1] in STOPWORDS):
        return True
    if any(len(token) == 1 for token in tokens) and not any(_is_acronym(token.upper()) for token in tokens):
        return True
    if normalized_phrase in {"figure", "table", "section"}:
        return True
    if original_phrase.strip().count("(") != original_phrase.strip().count(")"):
        return True
    return False


def _is_intro_like(chunk: KeywordChunk) -> bool:
    section_text = " ".join(part for part in [chunk.major_section, chunk.subsection] if part).lower()
    return any(hint in section_text for hint in INTRO_SECTION_HINTS)


def _chunk_weight(chunk: KeywordChunk, settings: Mapping[str, Any]) -> float:
    boosts = dict(settings.get("boosts", {}))
    weight = 1.0
    retrieval_weights = dict(boosts.get("retrieval_priority", {}))
    index_tier_weights = dict(boosts.get("index_tier", {}))
    chunk_type_weights = dict(boosts.get("chunk_type", {}))

    weight *= float(retrieval_weights.get(chunk.retrieval_priority, 1.0))
    weight *= float(index_tier_weights.get(chunk.index_tier, 1.0))
    weight *= float(chunk_type_weights.get(chunk.chunk_type, 1.0))
    if chunk.is_heading or chunk.chunk_type == "heading":
        weight *= float(boosts.get("heading", 1.0))
    if _is_intro_like(chunk):
        weight *= float(boosts.get("intro_section", 1.0))
    return max(0.0, weight)


def _coerce_keyword_chunk(raw_chunk: Any, fallback_index: int) -> KeywordChunk:
    if isinstance(raw_chunk, KeywordChunk):
        return raw_chunk
    if isinstance(raw_chunk, Mapping):
        getter = raw_chunk.get
    else:
        getter = lambda key, default=None: getattr(raw_chunk, key, default)
    return KeywordChunk(
        chunk_id=str(getter("chunk_id", f"chunk-{fallback_index}")),
        text=str(getter("text", "")),
        chunk_type=str(getter("chunk_type", "body_paragraph")),
        doc_title=str(getter("doc_title", "")),
        major_section=str(getter("major_section", "")),
        subsection=str(getter("subsection", "")),
        retrieval_priority=str(getter("retrieval_priority", "normal")),
        index_tier=str(getter("index_tier", "primary")),
        is_reference=bool(getter("is_reference", False)),
        is_appendix=bool(getter("is_appendix", False)),
        is_heading=bool(getter("is_heading", False)),
    )


def _coerce_keyword_cluster(raw_cluster: Any, fallback_index: int) -> KeywordCluster:
    if isinstance(raw_cluster, KeywordCluster):
        return raw_cluster
    if isinstance(raw_cluster, Mapping):
        getter = raw_cluster.get
    else:
        getter = lambda key, default=None: getattr(raw_cluster, key, default)
    member_chunks = getter("member_chunks", []) or []
    raw_level = getter("level", "child")
    return KeywordCluster(
        cluster_id=str(getter("cluster_id", f"cluster-{fallback_index}")),
        level=str(raw_level) if isinstance(raw_level, str) else ("child" if int(raw_level) <= 0 else "parent"),
        centroid_embedding=[float(value) for value in getter("centroid_embedding", []) or []],
        member_chunks=[_coerce_keyword_chunk(chunk, idx) for idx, chunk in enumerate(member_chunks)],
    )


def build_cluster_documents(
    clusters: Sequence[KeywordCluster | Mapping[str, Any] | Any],
    config: Mapping[str, Any] | None = None,
) -> list[ClusterDocument]:
    """Aggregate clean, weighted cluster documents from member chunks."""

    documents: list[ClusterDocument] = []
    for cluster_index, raw_cluster in enumerate(clusters):
        cluster = _coerce_keyword_cluster(raw_cluster, cluster_index)
        settings = _resolve_level_config(config, cluster.level)
        text_cfg = dict(settings.get("text", {}))
        filter_cfg = dict(settings.get("filters", {}))
        excluded_types = {str(value).strip() for value in filter_cfg.get("excluded_chunk_types", []) if str(value).strip()}
        allowed_types = {str(value).strip() for value in filter_cfg.get("allowed_chunk_types", []) if str(value).strip()}
        excluded_tiers = {str(value).strip() for value in filter_cfg.get("excluded_index_tiers", []) if str(value).strip()}
        max_chars_per_chunk = max(200, int(text_cfg.get("max_chars_per_chunk", 1400)))
        min_chunk_chars = max(1, int(text_cfg.get("min_chunk_chars", 40)))
        max_duplicate_occurrences = max(1, int(text_cfg.get("max_duplicate_text_occurrences", 2)))

        spans: list[WeightedTextSpan] = []
        filtered_chunk_count = 0
        seen_body_counts: Counter[str] = Counter()
        seen_titles: set[str] = set()
        seen_headings: set[str] = set()
        selected_chunk_ids: list[str] = []

        for chunk_index, raw_chunk in enumerate(cluster.member_chunks):
            chunk = _coerce_keyword_chunk(raw_chunk, chunk_index)
            if chunk.chunk_type in excluded_types:
                filtered_chunk_count += 1
                continue
            if allowed_types and chunk.chunk_type not in allowed_types:
                filtered_chunk_count += 1
                continue
            if chunk.index_tier in excluded_tiers:
                filtered_chunk_count += 1
                continue
            if filter_cfg.get("drop_appendix", True) and chunk.is_appendix:
                filtered_chunk_count += 1
                continue
            if filter_cfg.get("drop_references", True) and chunk.is_reference:
                filtered_chunk_count += 1
                continue

            body_text = preprocess_cluster_text(chunk.text, settings, lowercase=False)[:max_chars_per_chunk]
            normalized_body = preprocess_cluster_text(body_text, settings, lowercase=True)
            if len(normalized_body) < min_chunk_chars:
                filtered_chunk_count += 1
                continue

            body_weight = _chunk_weight(chunk, settings)
            if body_weight <= 0:
                filtered_chunk_count += 1
                continue

            selected_chunk_ids.append(chunk.chunk_id)
            seen_body_counts[normalized_body] += 1
            if seen_body_counts[normalized_body] <= max_duplicate_occurrences:
                spans.append(
                    WeightedTextSpan(
                        chunk_id=chunk.chunk_id,
                        span_type="body",
                        text=body_text,
                        normalized_text=normalized_body,
                        weight=body_weight,
                    )
                )

            if chunk.doc_title:
                title_text = preprocess_cluster_text(chunk.doc_title, settings, lowercase=False)
                normalized_title = preprocess_cluster_text(title_text, settings, lowercase=True)
                title_key = f"{chunk.doc_title.strip().lower()}::{normalized_title}"
                if normalized_title and title_key not in seen_titles:
                    seen_titles.add(title_key)
                    spans.append(
                        WeightedTextSpan(
                            chunk_id=chunk.chunk_id,
                            span_type="title",
                            text=title_text,
                            normalized_text=normalized_title,
                            weight=body_weight * float(settings.get("boosts", {}).get("title", 1.0)),
                        )
                    )

            heading_text = " ".join(part for part in [chunk.major_section, chunk.subsection] if part and part != "Document").strip()
            if heading_text:
                cleaned_heading = preprocess_cluster_text(heading_text, settings, lowercase=False)
                normalized_heading = preprocess_cluster_text(cleaned_heading, settings, lowercase=True)
                heading_key = f"{chunk.chunk_id}::{normalized_heading}"
                if normalized_heading and heading_key not in seen_headings:
                    seen_headings.add(heading_key)
                    spans.append(
                        WeightedTextSpan(
                            chunk_id=chunk.chunk_id,
                            span_type="heading_context",
                            text=cleaned_heading,
                            normalized_text=normalized_heading,
                            weight=body_weight * float(settings.get("boosts", {}).get("heading", 1.0)),
                        )
                    )

        documents.append(
            ClusterDocument(
                cluster_id=cluster.cluster_id,
                level=_level_bucket(cluster.level),
                centroid_embedding=np.asarray(cluster.centroid_embedding or [], dtype=float),
                spans=spans,
                raw_chunk_count=len(cluster.member_chunks),
                selected_chunk_count=len(set(selected_chunk_ids)),
                filtered_chunk_count=filtered_chunk_count,
                member_chunk_ids=list(dict.fromkeys(selected_chunk_ids)),
                diagnostics={
                    "selected_chunk_ids": list(dict.fromkeys(selected_chunk_ids)),
                    "span_count": len(spans),
                },
            )
        )
    return documents


@lru_cache(maxsize=4)
def _load_spacy_pipeline(model_name: str, fallback_models: tuple[str, ...]) -> tuple[Any | None, bool, bool]:
    try:
        import spacy
    except Exception:  # pragma: no cover - optional dependency.
        return None, False, False

    model_candidates = [model_name, *fallback_models]
    for candidate in model_candidates:
        if not candidate:
            continue
        try:
            nlp = spacy.load(candidate)
            return nlp, nlp.has_pipe("parser"), nlp.has_pipe("ner")
        except Exception:
            continue

    try:
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp, False, False
    except Exception:  # pragma: no cover - unlikely once spaCy is importable.
        return None, False, False


def _iter_docs(texts: list[str], settings: Mapping[str, Any]) -> Iterable[Any]:
    spacy_cfg = dict(settings.get("spacy", {}))
    model_name = str(spacy_cfg.get("model", "en_core_web_sm")).strip()
    fallback_models = tuple(str(model).strip() for model in spacy_cfg.get("fallback_models", []) if str(model).strip())
    nlp, _, _ = _load_spacy_pipeline(model_name, fallback_models)
    if nlp is None:
        for text in texts:
            yield None, text
        return
    for doc in nlp.pipe(texts):
        yield doc, doc.text


def _fallback_entities(text: str) -> list[str]:
    matches = [match.group(0).strip() for match in TITLE_ENTITY_RE.finditer(text)]
    acronyms = [token for token in TOKEN_RE.findall(text) if _is_acronym(token)]
    return matches + acronyms


def _register_candidate(
    store: dict[str, CandidatePhrase],
    phrase: str,
    *,
    chunk_id: str,
    weight: float,
    source_type: str,
    settings: Mapping[str, Any],
    entity_label: str = "",
) -> bool:
    normalized = _normalize_phrase(phrase, settings)
    if _is_low_quality_phrase(phrase, normalized, settings, source_type=source_type):
        return False
    candidate = store.get(normalized)
    if candidate is None:
        candidate = CandidatePhrase(
            phrase=phrase.strip(),
            normalized_phrase=normalized,
            token_count=len(_tokenize_phrase(normalized)),
        )
        store[normalized] = candidate
    candidate.source_types.add(source_type)
    candidate.surface_forms[phrase.strip()] += max(0.1, weight)
    candidate.chunk_ids.add(chunk_id)
    candidate.weighted_frequency += max(0.1, weight)
    if entity_label:
        candidate.entity_labels.add(entity_label)
    return True


def generate_candidate_phrases(
    cluster_document: ClusterDocument,
    config: Mapping[str, Any] | None = None,
) -> list[CandidatePhrase]:
    """Generate noun phrases, n-grams, and named entities for one cluster."""

    settings = _resolve_level_config(config, cluster_document.level)
    candidate_cfg = dict(settings.get("candidate_generation", {}))
    min_ngram = max(1, int(candidate_cfg.get("min_ngram", 1)))
    max_ngram = max(min_ngram, int(candidate_cfg.get("max_ngram", 3)))
    candidates: dict[str, CandidatePhrase] = {}
    raw_events = 0
    accepted_events = 0

    texts = [span.text for span in cluster_document.spans]
    for (doc, raw_text), span in zip(_iter_docs(texts, settings), cluster_document.spans, strict=True):
        if doc is not None:
            has_parser = bool(getattr(doc, "has_annotation", lambda *_: False)("DEP"))
            has_ner = bool(getattr(doc, "ents", []))
            if has_parser:
                for noun_chunk in doc.noun_chunks:
                    raw_events += 1
                    if _register_candidate(
                        candidates,
                        noun_chunk.text,
                        chunk_id=span.chunk_id,
                        weight=span.weight,
                        source_type="noun_phrase",
                        settings=settings,
                    ):
                        accepted_events += 1
            if has_ner:
                for ent in doc.ents:
                    if ent.label_ in EXCLUDED_ENTITY_LABELS:
                        continue
                    raw_events += 1
                    if _register_candidate(
                        candidates,
                        ent.text,
                        chunk_id=span.chunk_id,
                        weight=span.weight,
                        source_type="entity",
                        settings=settings,
                        entity_label=ent.label_,
                    ):
                        accepted_events += 1

            token_texts = [token.text for token in doc if TOKEN_RE.fullmatch(token.text)]
        else:
            token_texts = TOKEN_RE.findall(raw_text)

        if not doc or not getattr(doc, "ents", None):
            for entity in _fallback_entities(raw_text):
                raw_events += 1
                if _register_candidate(
                    candidates,
                    entity,
                    chunk_id=span.chunk_id,
                    weight=span.weight,
                    source_type="entity",
                    settings=settings,
                    entity_label="FALLBACK",
                ):
                    accepted_events += 1

        normalized_tokens = [token for token in token_texts if token]
        for ngram_size in range(min_ngram, max_ngram + 1):
            if ngram_size > len(normalized_tokens):
                break
            for start in range(0, len(normalized_tokens) - ngram_size + 1):
                phrase = " ".join(normalized_tokens[start : start + ngram_size])
                raw_events += 1
                if _register_candidate(
                    candidates,
                    phrase,
                    chunk_id=span.chunk_id,
                    weight=span.weight,
                    source_type="ngram",
                    settings=settings,
                ):
                    accepted_events += 1

    max_candidates = max(10, int(candidate_cfg.get("max_candidates_per_cluster", 120)))
    ranked = sorted(
        candidates.values(),
        key=lambda candidate: (
            candidate.weighted_frequency,
            len(candidate.chunk_ids),
            candidate.token_count,
            candidate.display_phrase(),
        ),
        reverse=True,
    )[:max_candidates]

    cluster_document.diagnostics["candidate_generation"] = {
        "raw_candidate_events": raw_events,
        "accepted_candidate_events": accepted_events,
        "filtered_candidate_events": max(0, raw_events - accepted_events),
        "candidate_count": len(ranked),
    }
    return ranked


def compute_ctfidf_scores(
    cluster_documents: Sequence[ClusterDocument],
    candidates_by_cluster: Mapping[str, Sequence[CandidatePhrase]],
    config: Mapping[str, Any] | None = None,
) -> dict[str, list[CandidatePhrase]]:
    """Score phrase candidates with c-TF-IDF across cluster documents."""

    _ = resolve_cluster_keyword_config(config)
    doc_freq: Counter[str] = Counter()
    totals: dict[str, float] = {}
    cluster_lookup = {document.cluster_id: document for document in cluster_documents}

    for cluster_id, candidates in candidates_by_cluster.items():
        present = {candidate.normalized_phrase for candidate in candidates if candidate.weighted_frequency > 0}
        for phrase in present:
            doc_freq[phrase] += 1
        totals[cluster_id] = sum(candidate.weighted_frequency for candidate in candidates) or 1.0

    average_terms = float(np.mean([value for value in totals.values() if value > 0]) if totals else 1.0)
    scored: dict[str, list[CandidatePhrase]] = {}
    for cluster_id, candidates in candidates_by_cluster.items():
        document = cluster_lookup.get(cluster_id)
        selected_chunk_count = max(1, document.selected_chunk_count if document is not None else 1)
        total_frequency = totals.get(cluster_id, 1.0)
        max_lexical = 0.0
        for candidate in candidates:
            tf = float(candidate.weighted_frequency) / total_frequency
            idf = math.log((1.0 + average_terms) / (1.0 + float(doc_freq.get(candidate.normalized_phrase, 1)))) + 1.0
            candidate.lexical_score = tf * idf
            candidate.coverage_score = float(len(candidate.chunk_ids)) / float(selected_chunk_count)
            max_lexical = max(max_lexical, candidate.lexical_score)
        if max_lexical > 0:
            for candidate in candidates:
                candidate.lexical_score_norm = candidate.lexical_score / max_lexical
        scored[cluster_id] = list(candidates)
    return scored


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def rerank_with_centroid_similarity(
    cluster_documents: Sequence[ClusterDocument],
    candidates_by_cluster: Mapping[str, Sequence[CandidatePhrase]],
    config: Mapping[str, Any] | None = None,
    *,
    embed_texts: EmbeddingFn | None = None,
) -> dict[str, list[CandidatePhrase]]:
    """Refine lexical ranking with phrase-to-centroid semantic similarity."""

    cluster_map = {document.cluster_id: document for document in cluster_documents}
    lexical_sorted: dict[str, list[CandidatePhrase]] = {}
    phrases_to_embed: list[str] = []
    phrase_to_candidates: dict[str, list[CandidatePhrase]] = defaultdict(list)

    for cluster_id, candidates in candidates_by_cluster.items():
        document = cluster_map.get(cluster_id)
        settings = _resolve_level_config(config, document.level if document is not None else "child")
        candidate_cfg = dict(settings.get("candidate_generation", {}))
        semantic_limit = max(1, int(candidate_cfg.get("semantic_candidate_limit", 48)))
        lexical_ranked = sorted(candidates, key=lambda candidate: candidate.lexical_score, reverse=True)
        lexical_sorted[cluster_id] = lexical_ranked
        if embed_texts is None:
            continue
        for candidate in lexical_ranked[:semantic_limit]:
            phrase = candidate.display_phrase()
            phrase_to_candidates[phrase].append(candidate)
            phrases_to_embed.append(phrase)

    if embed_texts is not None and phrases_to_embed:
        unique_phrases = list(dict.fromkeys(phrases_to_embed))
        try:
            rows = np.asarray(embed_texts(unique_phrases), dtype=float)
        except Exception:
            rows = np.asarray([], dtype=float)
        if rows.size and len(rows) == len(unique_phrases):
            phrase_vectors = {phrase: rows[idx] for idx, phrase in enumerate(unique_phrases)}
            for phrase, candidates in phrase_to_candidates.items():
                vector = phrase_vectors.get(phrase)
                if vector is None:
                    continue
                for candidate in candidates:
                    candidate.embedding = vector.astype(float).tolist()

    refined: dict[str, list[CandidatePhrase]] = {}
    for cluster_id, candidates in lexical_sorted.items():
        document = cluster_map.get(cluster_id)
        settings = _resolve_level_config(config, document.level if document is not None else "child")
        scoring_cfg = dict(settings.get("scoring", {}))
        max_similarity = 0.0
        max_token_count = max(1, int(settings.get("candidate_generation", {}).get("max_ngram", 3)))
        for candidate in candidates:
            if document is not None and candidate.embedding:
                similarity = _cosine_similarity(np.asarray(candidate.embedding, dtype=float), document.centroid_embedding)
            else:
                similarity = 0.0
            candidate.centroid_similarity = similarity
            candidate.centroid_similarity_norm = (similarity + 1.0) / 2.0
            candidate.specificity_score = min(1.0, float(max(0, candidate.token_count - 1)) / float(max(1, max_token_count - 1)))
            max_similarity = max(max_similarity, candidate.centroid_similarity_norm)

        if max_similarity > 0:
            for candidate in candidates:
                candidate.centroid_similarity_norm = candidate.centroid_similarity_norm / max_similarity

        lexical_weight = max(0.0, float(scoring_cfg.get("lexical_weight", 0.72)))
        semantic_weight = max(0.0, float(scoring_cfg.get("semantic_weight", 0.18)))
        coverage_weight = max(0.0, float(scoring_cfg.get("coverage_weight", 0.10)))
        specificity_weight = float(scoring_cfg.get("specificity_weight", 0.0))
        entity_bonus = max(0.0, float(scoring_cfg.get("entity_bonus", 0.04)))
        noun_phrase_bonus = max(0.0, float(scoring_cfg.get("noun_phrase_bonus", 0.02)))

        for candidate in candidates:
            candidate.final_score = (
                lexical_weight * candidate.lexical_score_norm
                + semantic_weight * candidate.centroid_similarity_norm
                + coverage_weight * candidate.coverage_score
                + specificity_weight * candidate.specificity_score
            )
            if candidate.is_entity:
                candidate.final_score += entity_bonus
            if "noun_phrase" in candidate.source_types:
                candidate.final_score += noun_phrase_bonus
        refined[cluster_id] = sorted(candidates, key=lambda candidate: candidate.final_score, reverse=True)
    return refined


def _token_jaccard(a: str, b: str) -> float:
    tokens_a = set(_tokenize_phrase(a))
    tokens_b = set(_tokenize_phrase(b))
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return float(len(tokens_a & tokens_b)) / float(len(union))


def _is_acronym_duplicate(a: CandidatePhrase, b: CandidatePhrase) -> bool:
    short, long = (a, b) if a.token_count <= b.token_count else (b, a)
    short_phrase = short.display_phrase().strip()
    if not _is_acronym(short_phrase):
        return False
    initials = "".join(token[0].upper() for token in _tokenize_phrase(long.display_phrase()) if token)
    return bool(initials) and initials == short_phrase.replace("-", "").upper()


def _redundant_with_selected(
    candidate: CandidatePhrase,
    selected: Sequence[CandidatePhrase],
    settings: Mapping[str, Any],
) -> bool:
    diversity_cfg = dict(settings.get("diversity", {}))
    substring_threshold = float(diversity_cfg.get("substring_overlap_threshold", 0.9))
    jaccard_threshold = float(diversity_cfg.get("token_jaccard_threshold", 0.8))
    candidate_norm = candidate.normalized_phrase
    for chosen in selected:
        chosen_norm = chosen.normalized_phrase
        if candidate_norm == chosen_norm:
            return True
        if _is_acronym_duplicate(candidate, chosen):
            return True
        if candidate_norm in chosen_norm or chosen_norm in candidate_norm:
            shorter = min(len(candidate_norm), len(chosen_norm))
            longer = max(len(candidate_norm), len(chosen_norm))
            if longer > 0 and float(shorter) / float(longer) >= substring_threshold:
                return True
        if _token_jaccard(candidate_norm, chosen_norm) >= jaccard_threshold:
            return True
    return False


def _candidate_similarity(a: CandidatePhrase, b: CandidatePhrase) -> float:
    if a.embedding and b.embedding:
        return max(0.0, _cosine_similarity(np.asarray(a.embedding, dtype=float), np.asarray(b.embedding, dtype=float)))
    return _token_jaccard(a.normalized_phrase, b.normalized_phrase)


def filter_redundant_keywords(
    candidates: Sequence[CandidatePhrase],
    config: Mapping[str, Any] | None = None,
    *,
    level: str | int | None = None,
    limit: int | None = None,
) -> list[CandidatePhrase]:
    """Remove near-duplicate phrases and optionally diversify with MMR."""

    settings = _resolve_level_config(config, level)
    output_cfg = dict(settings.get("output", {}))
    diversity_cfg = dict(settings.get("diversity", {}))
    target_limit = max(1, int(limit if limit is not None else output_cfg.get("top_keyphrases", 8)))
    mmr_lambda = min(1.0, max(0.0, float(diversity_cfg.get("mmr_lambda", 0.76))))

    pool = [candidate for candidate in candidates if candidate.final_score > 0]
    if not pool:
        return []

    pool = sorted(pool, key=lambda candidate: candidate.final_score, reverse=True)
    selected: list[CandidatePhrase] = []
    while pool and len(selected) < target_limit:
        if not selected or mmr_lambda >= 0.999:
            next_candidate = pool.pop(0)
        else:
            best_idx = 0
            best_score = float("-inf")
            for idx, candidate in enumerate(pool):
                diversity_penalty = max(_candidate_similarity(candidate, chosen) for chosen in selected)
                mmr_score = mmr_lambda * candidate.final_score - (1.0 - mmr_lambda) * diversity_penalty
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            next_candidate = pool.pop(best_idx)

        if _redundant_with_selected(next_candidate, selected, settings):
            continue
        selected.append(next_candidate)
    return selected


def _build_label(
    keyphrases: Sequence[str],
    entities: Sequence[str],
    settings: Mapping[str, Any],
) -> str:
    output_cfg = dict(settings.get("output", {}))
    max_words = max(2, int(output_cfg.get("max_label_words", 6)))
    seeds = list(keyphrases[:2]) or list(entities[:1])
    if not seeds:
        return "Cluster Topic"
    parts: list[str] = []
    seen: set[str] = set()
    for phrase in seeds:
        tokens = phrase.split()
        shortened = " ".join(tokens[:max_words]).strip()
        normalized = _normalize_phrase(shortened, settings)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        parts.append(shortened)
        if len(parts) >= 2:
            break
    return " / ".join(parts) if parts else "Cluster Topic"


def _top_keywords_from_candidates(
    candidates: Sequence[CandidatePhrase],
    settings: Mapping[str, Any],
) -> list[str]:
    output_cfg = dict(settings.get("output", {}))
    limit = max(1, int(output_cfg.get("top_keywords", 8)))
    selected: list[str] = []
    seen: set[str] = set()
    unigram_candidates = [candidate for candidate in candidates if candidate.token_count == 1]
    unigram_candidates = filter_redundant_keywords(unigram_candidates, settings, level="child", limit=limit)
    for candidate in unigram_candidates:
        keyword = candidate.display_phrase()
        normalized = _normalize_phrase(keyword, settings)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        selected.append(keyword)
        if len(selected) >= limit:
            return selected

    token_scores: Counter[str] = Counter()
    for candidate in candidates:
        for token in _tokenize_phrase(candidate.display_phrase()):
            if token in STOPWORDS or len(token) < 3:
                continue
            token_scores[token] += candidate.final_score
    for token, _ in token_scores.most_common(limit):
        if token not in seen:
            selected.append(token)
            seen.add(token)
        if len(selected) >= limit:
            break
    return selected


def _top_entities_from_candidates(
    candidates: Sequence[CandidatePhrase],
    settings: Mapping[str, Any],
) -> list[str]:
    output_cfg = dict(settings.get("output", {}))
    limit = max(1, int(output_cfg.get("top_entities", 5)))
    entity_candidates = [candidate for candidate in candidates if candidate.is_entity]
    entity_candidates = filter_redundant_keywords(entity_candidates, settings, level="child", limit=limit)
    return [candidate.display_phrase() for candidate in entity_candidates[:limit]]


def build_cluster_keyword_profile(
    cluster_document: ClusterDocument,
    scored_candidates: Sequence[CandidatePhrase],
    config: Mapping[str, Any] | None = None,
) -> ClusterKeywordProfile:
    """Create final label, keyphrases, keywords, entities, and diagnostics for one cluster."""

    settings = _resolve_level_config(config, cluster_document.level)
    output_cfg = dict(settings.get("output", {}))
    top_phrase_limit = max(1, int(output_cfg.get("top_keyphrases", 8)))
    selected_candidates = filter_redundant_keywords(
        scored_candidates,
        settings,
        level=cluster_document.level,
        limit=top_phrase_limit,
    )
    top_keyphrases = [candidate.display_phrase() for candidate in selected_candidates[:top_phrase_limit]]
    top_keywords = _top_keywords_from_candidates(selected_candidates or scored_candidates, settings)
    top_entities = _top_entities_from_candidates(scored_candidates, settings)
    label = _build_label(top_keyphrases, top_entities, settings)

    diagnostics: dict[str, Any] = {}
    if bool(output_cfg.get("include_diagnostics", True)):
        generation_stats = dict(cluster_document.diagnostics.get("candidate_generation", {}))
        diagnostics = {
            "candidate_count": int(generation_stats.get("candidate_count", len(scored_candidates))),
            "filtered_count": int(generation_stats.get("filtered_candidate_events", 0)),
            "selected_chunk_count": cluster_document.selected_chunk_count,
            "selected_chunk_ids": list(cluster_document.diagnostics.get("selected_chunk_ids", [])),
            "top_candidates": [
                {
                    "phrase": candidate.display_phrase(),
                    "normalized_phrase": candidate.normalized_phrase,
                    "source_types": sorted(candidate.source_types),
                    "chunk_hits": len(candidate.chunk_ids),
                    "weighted_frequency": round(candidate.weighted_frequency, 6),
                    "lexical_score": round(candidate.lexical_score, 8),
                    "centroid_similarity": round(candidate.centroid_similarity, 8),
                    "coverage_score": round(candidate.coverage_score, 8),
                    "final_score": round(candidate.final_score, 8),
                }
                for candidate in selected_candidates[:top_phrase_limit]
            ],
        }

    return ClusterKeywordProfile(
        cluster_id=cluster_document.cluster_id,
        level=cluster_document.level,
        label=label,
        top_keyphrases=top_keyphrases,
        top_keywords=top_keywords,
        top_entities=top_entities,
        diagnostics=diagnostics,
    )


def build_all_cluster_keyword_profiles(
    clusters: Sequence[KeywordCluster | Mapping[str, Any] | Any],
    config: Mapping[str, Any] | None = None,
    *,
    embed_texts: EmbeddingFn | None = None,
) -> list[ClusterKeywordProfile]:
    """Run the full cluster keyword pipeline across all clusters."""

    cluster_documents = build_cluster_documents(clusters, config)
    candidates_by_cluster = {
        document.cluster_id: generate_candidate_phrases(document, config)
        for document in cluster_documents
    }
    ctfidf_scored = compute_ctfidf_scores(cluster_documents, candidates_by_cluster, config)
    reranked = rerank_with_centroid_similarity(cluster_documents, ctfidf_scored, config, embed_texts=embed_texts)
    return [build_cluster_keyword_profile(document, reranked.get(document.cluster_id, []), config) for document in cluster_documents]


def extract_cluster_keyphrases(
    texts: Sequence[str],
    *,
    top_k: int = 8,
    level: str | int = "child",
    config: Mapping[str, Any] | None = None,
    embed_texts: EmbeddingFn | None = None,
) -> list[str]:
    cleaned_texts = [str(text).strip() for text in texts if str(text).strip()]
    if not cleaned_texts:
        return []

    limit = max(1, int(top_k))
    bucket = _level_bucket(level)
    settings = _deep_merge(
        resolve_cluster_keyword_config(config),
        {
            "output": {"top_keyphrases": limit},
            bucket: {"output": {"top_keyphrases": limit}},
        },
    )
    centroid_embedding = [0.0]
    if embed_texts is not None:
        try:
            rows = np.asarray(embed_texts(cleaned_texts), dtype=float)
            if rows.size and rows.ndim == 2:
                centroid_embedding = rows.mean(axis=0).astype(float).tolist()
        except Exception:
            centroid_embedding = [0.0]
    cluster = KeywordCluster(
        cluster_id="ad-hoc-cluster",
        level=bucket,
        centroid_embedding=centroid_embedding,
        member_chunks=[
            KeywordChunk(chunk_id=f"ad-hoc-{index}", text=text, chunk_type="body_paragraph")
            for index, text in enumerate(cleaned_texts)
        ],
    )
    profiles = build_all_cluster_keyword_profiles([cluster], settings, embed_texts=embed_texts)
    if not profiles:
        return []
    return profiles[0].top_keyphrases[:limit]


def build_keyword_quality_snapshot(profiles: Sequence[ClusterKeywordProfile]) -> dict[str, Any]:
    """Simple evaluation helper for manual inspection."""

    if not profiles:
        return {"cluster_count": 0, "avg_keyphrases_per_cluster": 0.0, "avg_entities_per_cluster": 0.0}
    return {
        "cluster_count": len(profiles),
        "avg_keyphrases_per_cluster": round(
            float(sum(len(profile.top_keyphrases) for profile in profiles)) / float(len(profiles)),
            4,
        ),
        "avg_keywords_per_cluster": round(
            float(sum(len(profile.top_keywords) for profile in profiles)) / float(len(profiles)),
            4,
        ),
        "avg_entities_per_cluster": round(
            float(sum(len(profile.top_entities) for profile in profiles)) / float(len(profiles)),
            4,
        ),
    }


def _mock_embedding(texts: list[str]) -> list[list[float]]:
    rows: list[list[float]] = []
    for text in texts:
        lowered = text.lower()
        rows.append(
            [
                1.0 if "retrieval" in lowered or "rag" in lowered else 0.0,
                1.0 if "graph" in lowered or "node" in lowered else 0.0,
                1.0 if "protein" in lowered or "cell" in lowered else 0.0,
            ]
        )
    return rows


def build_mock_cluster_keyword_example() -> list[dict[str, Any]]:
    """Small runnable example with mock cluster data."""

    clusters = [
        {
            "cluster_id": "cluster-rag",
            "level": "child",
            "centroid_embedding": [1.0, 0.0, 0.0],
            "member_chunks": [
                {
                    "chunk_id": "rag-1",
                    "doc_title": "Retrieval-Augmented Generation for QA",
                    "major_section": "Introduction",
                    "text": "Retrieval-augmented generation improves question answering by combining dense retrieval, reranking, and grounded generation.",
                    "retrieval_priority": "high",
                    "index_tier": "primary",
                },
                {
                    "chunk_id": "rag-2",
                    "doc_title": "Retrieval-Augmented Generation for QA",
                    "major_section": "Method",
                    "text": "The RAG pipeline uses hybrid retrieval, query rewriting, and context compression for downstream generation.",
                    "retrieval_priority": "high",
                    "index_tier": "primary",
                },
            ],
        },
        {
            "cluster_id": "cluster-graph",
            "level": "child",
            "centroid_embedding": [0.0, 1.0, 0.0],
            "member_chunks": [
                {
                    "chunk_id": "graph-1",
                    "doc_title": "Graph Neural Networks for Knowledge Graphs",
                    "major_section": "Introduction",
                    "text": "Graph neural networks learn node representations over knowledge graphs with message passing and neighborhood aggregation.",
                    "retrieval_priority": "high",
                    "index_tier": "primary",
                },
                {
                    "chunk_id": "graph-2",
                    "doc_title": "Graph Neural Networks for Knowledge Graphs",
                    "major_section": "Results",
                    "text": "Knowledge graph completion improves when node embeddings capture relational structure and graph context.",
                    "retrieval_priority": "normal",
                    "index_tier": "primary",
                },
            ],
        },
    ]
    profiles = build_all_cluster_keyword_profiles(clusters, embed_texts=_mock_embedding)
    return [profile.to_dict() for profile in profiles]


if __name__ == "__main__":  # pragma: no cover - manual inspection helper.
    import json

    print(json.dumps(build_mock_cluster_keyword_example(), indent=2, ensure_ascii=False))
