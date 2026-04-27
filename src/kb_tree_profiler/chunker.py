from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

from .schemas import Chunk, SectionSpan


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        try:
            import tiktoken

            self._enc = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._enc = None

    def count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text))
        return max(1, len(text.split()))


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
TABLE_BORDER_RE = re.compile(r"^[\s|:\-+]+$")


@dataclass(slots=True)
class _ChunkUnit:
    doc_id: str
    doc_source_path: str
    section_path: list[str]
    text: str
    token_count: int
    doc_title: str
    major_section: str
    subsection: str
    chunk_type: str
    is_appendix: bool
    is_reference: bool
    is_heading: bool


def _is_virtual_jsonl_source_path(path: str) -> bool:
    lowered = path.strip().lower()
    return ".jsonl::" in lowered and lowered.endswith(".txt")


def _hard_split(text: str, max_tokens: int, counter: TokenCounter) -> list[str]:
    words = text.split()
    if not words:
        return []
    out: list[str] = []
    buf: list[str] = []
    for word in words:
        candidate = " ".join(buf + [word]).strip()
        if counter.count(candidate) <= max_tokens:
            buf.append(word)
            continue
        if buf:
            out.append(" ".join(buf))
            buf = [word]
        else:
            out.append(word)
            buf = []
    if buf:
        out.append(" ".join(buf))
    return out


def _apply_overlap(chunks: list[str], overlap_tokens: int, max_tokens: int, counter: TokenCounter) -> list[str]:
    if overlap_tokens <= 0 or len(chunks) < 2:
        return chunks
    out = [chunks[0]]
    for idx in range(1, len(chunks)):
        prev_words = out[-1].split()
        overlap = " ".join(prev_words[-overlap_tokens:]).strip()
        candidate = f"{overlap} {chunks[idx]}".strip() if overlap else chunks[idx]
        if counter.count(candidate) <= max_tokens:
            out.append(candidate)
        else:
            out.append(chunks[idx])
    return out


def _split_to_max_tokens(
    text: str,
    max_tokens: int,
    counter: TokenCounter,
    overlap_tokens: int = 0,
) -> list[str]:
    if counter.count(text) <= max_tokens:
        return [text]

    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            chunks.append("\n\n".join(current).strip())
            current.clear()

    for para in paras:
        candidate = ("\n\n".join(current + [para])).strip()
        if counter.count(candidate) <= max_tokens:
            current.append(para)
            continue
        flush()
        if counter.count(para) <= max_tokens:
            current.append(para)
            continue

        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
        sent_cur = ""
        for sentence in sentences:
            if counter.count(sentence) > max_tokens:
                if sent_cur:
                    chunks.append(sent_cur)
                    sent_cur = ""
                chunks.extend(_hard_split(sentence, max_tokens, counter))
                continue

            new = f"{sent_cur} {sentence}".strip()
            if counter.count(new) <= max_tokens:
                sent_cur = new
            else:
                if sent_cur:
                    chunks.append(sent_cur)
                sent_cur = sentence

        if sent_cur:
            chunks.append(sent_cur)

    flush()
    chunks = [c for c in chunks if c]
    return _apply_overlap(chunks, overlap_tokens=overlap_tokens, max_tokens=max_tokens, counter=counter)


def _max_tokens_for_type(span: SectionSpan, cfg: dict[str, int]) -> int:
    ctype = span.chunk_type
    if ctype in {"tables"}:
        return int(cfg.get("table_max_tokens", cfg.get("max_tokens_per_chunk", 400)))
    if ctype in {"figures_captions"}:
        return int(cfg.get("caption_max_tokens", 140))
    if ctype in {"references"}:
        return int(cfg.get("reference_max_tokens", 160))
    if ctype in {"code_pseudocode"}:
        return int(cfg.get("code_max_tokens", 260))
    if ctype in {"heading"}:
        return int(cfg.get("heading_max_tokens", 80))
    return int(cfg.get("prose_target_max_tokens", cfg.get("max_tokens_per_chunk", 400)))


def _drop_as_junk(unit: _ChunkUnit, tiny_fragment_tokens: int) -> bool:
    text = unit.text.strip()
    if not text:
        return True

    if unit.chunk_type == "tables":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines and all(TABLE_BORDER_RE.match(ln) for ln in lines):
            return True

    if unit.chunk_type == "figures_captions":
        alpha = sum(ch.isalpha() for ch in text)
        total = max(1, len(text))
        if unit.token_count < tiny_fragment_tokens and (alpha / total) < 0.35:
            return True

    return False


def _is_prose_like(unit: _ChunkUnit) -> bool:
    return unit.chunk_type in {"body_paragraph", "appendix"} and not unit.is_heading


def _can_merge(a: _ChunkUnit, b: _ChunkUnit, max_tokens: int) -> bool:
    if a.doc_id != b.doc_id:
        return False
    if a.section_path != b.section_path:
        return False
    if a.chunk_type != b.chunk_type:
        return False
    if not (_is_prose_like(a) and _is_prose_like(b)):
        return False
    return (a.token_count + b.token_count) <= max_tokens


def _merge_adjacent_small_prose(
    units: list[_ChunkUnit],
    counter: TokenCounter,
    tiny_fragment_tokens: int,
    min_tokens: int,
    max_tokens: int,
) -> list[_ChunkUnit]:
    if not units:
        return units

    merged: list[_ChunkUnit] = []
    for unit in units:
        if not merged:
            merged.append(unit)
            continue

        prev = merged[-1]
        prev_needs_merge = _is_prose_like(prev) and prev.token_count < min_tokens
        cur_is_tiny = _is_prose_like(unit) and unit.token_count < tiny_fragment_tokens

        if (prev_needs_merge or cur_is_tiny) and _can_merge(prev, unit, max_tokens=max_tokens):
            prev.text = f"{prev.text}\n\n{unit.text}".strip()
            prev.token_count = counter.count(prev.text)
            continue

        merged.append(unit)

    # Backward pass for tiny tail prose chunks.
    for idx in range(len(merged) - 1, 0, -1):
        unit = merged[idx]
        if not (_is_prose_like(unit) and unit.token_count < tiny_fragment_tokens):
            continue
        prev = merged[idx - 1]
        if _can_merge(prev, unit, max_tokens=max_tokens):
            prev.text = f"{prev.text}\n\n{unit.text}".strip()
            prev.token_count = counter.count(prev.text)
            merged.pop(idx)

    return merged


def _assign_priority(unit: _ChunkUnit, tiny_fragment_tokens: int) -> tuple[str, str]:
    if unit.is_reference or unit.chunk_type == "references":
        return "low", "low_priority"
    if unit.is_appendix or unit.chunk_type == "appendix":
        return "low", "secondary"
    if unit.token_count < tiny_fragment_tokens and not unit.is_heading:
        return "low", "secondary"
    if unit.chunk_type in {"tables", "figures_captions", "code_pseudocode"}:
        return "normal", "primary"
    if unit.chunk_type == "heading":
        return "high", "primary"
    return "normal", "primary"


def build_chunks(
    spans: list[SectionSpan],
    max_tokens_per_chunk: int,
    tokenizer: str = "cl100k_base",
    min_tokens_per_chunk: int = 40,
    tiny_fragment_tokens: int = 35,
    prose_overlap_tokens: int = 20,
    prose_target_min_tokens: int = 120,
    prose_target_max_tokens: int = 220,
    table_max_tokens: int = 450,
    caption_max_tokens: int = 140,
    reference_max_tokens: int = 160,
    code_max_tokens: int = 260,
    heading_max_tokens: int = 80,
) -> list[Chunk]:
    counter = TokenCounter(tokenizer)
    units_by_doc: dict[str, list[_ChunkUnit]] = defaultdict(list)

    cfg_tokens = {
        "max_tokens_per_chunk": max_tokens_per_chunk,
        "prose_target_max_tokens": prose_target_max_tokens,
        "table_max_tokens": table_max_tokens,
        "caption_max_tokens": caption_max_tokens,
        "reference_max_tokens": reference_max_tokens,
        "code_max_tokens": code_max_tokens,
        "heading_max_tokens": heading_max_tokens,
    }

    for span in sorted(spans, key=lambda s: (s.doc_id, s.order_index)):
        span_max = _max_tokens_for_type(span, cfg_tokens)
        overlap = prose_overlap_tokens if span.chunk_type in {"body_paragraph", "appendix"} else 0

        if _is_virtual_jsonl_source_path(span.source_path):
            # BEIR/JSONL rows are already condensed document summaries, so keep
            # the row payload intact instead of fragmenting it further.
            parts = [span.text.strip()] if span.text.strip() else []
        elif span.chunk_type == "tables":
            parts = [span.text.strip()] if span.text.strip() else []
            if parts and counter.count(parts[0]) > span_max:
                parts = _split_to_max_tokens(parts[0], max_tokens=span_max, counter=counter, overlap_tokens=0)
        else:
            parts = _split_to_max_tokens(
                span.text,
                max_tokens=span_max,
                counter=counter,
                overlap_tokens=overlap,
            )

        for part in parts:
            token_count = counter.count(part)
            unit = _ChunkUnit(
                doc_id=span.doc_id,
                doc_source_path=span.source_path,
                section_path=span.section_path,
                text=part,
                token_count=token_count,
                doc_title=span.doc_title,
                major_section=span.major_section,
                subsection=span.subsection,
                chunk_type=span.chunk_type,
                is_appendix=span.is_appendix,
                is_reference=span.is_reference,
                is_heading=span.is_heading,
            )
            if _drop_as_junk(unit, tiny_fragment_tokens=tiny_fragment_tokens):
                continue
            units_by_doc[span.doc_id].append(unit)

    all_chunks: list[Chunk] = []
    for doc_id in sorted(units_by_doc):
        seq = units_by_doc[doc_id]
        seq = _merge_adjacent_small_prose(
            seq,
            counter=counter,
            tiny_fragment_tokens=tiny_fragment_tokens,
            min_tokens=max(min_tokens_per_chunk, prose_target_min_tokens),
            max_tokens=prose_target_max_tokens,
        )

        filtered: list[_ChunkUnit] = []
        for unit in seq:
            if _is_prose_like(unit) and unit.token_count < tiny_fragment_tokens:
                # Remaining tiny prose fragments are low-signal and usually OCR debris.
                continue
            filtered.append(unit)

        if not filtered and seq:
            # Keep one strongest unit so very short documents still get indexed.
            keep = max(seq, key=lambda unit: unit.token_count)
            filtered = [keep]

        for idx, unit in enumerate(filtered):
            payload = f"{doc_id}|{idx}|{'/'.join(unit.section_path)}|{unit.chunk_type}"
            chunk_id = f"chk_{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:14]}"
            retrieval_priority, index_tier = _assign_priority(unit, tiny_fragment_tokens=tiny_fragment_tokens)
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_source_path=unit.doc_source_path,
                    section_path=unit.section_path,
                    chunk_index=idx,
                    text=unit.text,
                    token_count=unit.token_count,
                    prev_chunk_id=None,
                    next_chunk_id=None,
                    doc_title=unit.doc_title,
                    major_section=unit.major_section,
                    subsection=unit.subsection,
                    chunk_type=unit.chunk_type,
                    is_appendix=unit.is_appendix,
                    is_reference=unit.is_reference,
                    is_heading=unit.is_heading,
                    retrieval_priority=retrieval_priority,
                    index_tier=index_tier,
                )
            )

    chunks_by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in all_chunks:
        chunks_by_doc[chunk.doc_id].append(chunk)

    output: list[Chunk] = []
    for doc_id in sorted(chunks_by_doc):
        seq = sorted(chunks_by_doc[doc_id], key=lambda c: c.chunk_index)
        for idx, chunk in enumerate(seq):
            chunk.prev_chunk_id = seq[idx - 1].chunk_id if idx > 0 else None
            chunk.next_chunk_id = seq[idx + 1].chunk_id if idx < len(seq) - 1 else None
            output.append(chunk)

    return output
