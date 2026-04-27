from __future__ import annotations

import re
from pathlib import Path

from .schemas import Document, SectionSpan

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)\s*$")
FIGURE_CAPTION_RE = re.compile(r"^\s*(figure|fig\.)\s*\d+\s*[:.-]?\s+", re.IGNORECASE)
REFERENCE_HEADING_RE = re.compile(r"\b(references|bibliography|works\s+cited)\b", re.IGNORECASE)
APPENDIX_HEADING_RE = re.compile(r"\b(appendix|supplementary|supplemental)\b", re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"^\s*```")


def _normalize_heading(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned if cleaned else "Section"


def _looks_like_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    if "|" not in stripped:
        return False
    # Common markdown table row/separator forms.
    return stripped.startswith("|") or stripped.endswith("|") or bool(re.match(r"^\|?\s*[:\- ]+\|[:\- |]+$", stripped))


def _is_reference_heading(text: str) -> bool:
    return bool(REFERENCE_HEADING_RE.search(text or ""))


def _is_appendix_heading(text: str) -> bool:
    return bool(APPENDIX_HEADING_RE.search(text or ""))


def _section_flags(section_path: list[str]) -> tuple[bool, bool]:
    is_reference = any(_is_reference_heading(h) for h in section_path)
    is_appendix = any(_is_appendix_heading(h) for h in section_path)
    return is_reference, is_appendix


def _classify_block(text: str, is_reference: bool, is_appendix: bool) -> str:
    block = text.strip()
    if not block:
        return "body_paragraph"
    if is_reference:
        return "references"
    if CODE_FENCE_RE.search(block):
        return "code_pseudocode"
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if lines and all(_looks_like_table_line(ln) for ln in lines):
        return "tables"
    if FIGURE_CAPTION_RE.match(block):
        return "figures_captions"
    if is_appendix:
        return "appendix"
    return "body_paragraph"


def _split_markdown_blocks(text: str) -> list[str]:
    lines = text.splitlines()
    blocks: list[str] = []
    para_buf: list[str] = []
    table_buf: list[str] = []
    code_buf: list[str] = []
    in_code = False

    def flush_para() -> None:
        if para_buf:
            block = "\n".join(para_buf).strip()
            if block:
                blocks.append(block)
            para_buf.clear()

    def flush_table() -> None:
        if table_buf:
            block = "\n".join(table_buf).strip()
            if block:
                blocks.append(block)
            table_buf.clear()

    for line in lines:
        if CODE_FENCE_RE.match(line):
            flush_table()
            flush_para()
            code_buf.append(line)
            in_code = not in_code
            if not in_code:
                block = "\n".join(code_buf).strip()
                if block:
                    blocks.append(block)
                code_buf.clear()
            continue

        if in_code:
            code_buf.append(line)
            continue

        if _looks_like_table_line(line):
            flush_para()
            table_buf.append(line)
            continue

        if table_buf:
            flush_table()

        if not line.strip():
            flush_para()
            continue

        para_buf.append(line)

    if code_buf:
        blocks.append("\n".join(code_buf).strip())
    flush_table()
    flush_para()
    return [b for b in blocks if b.strip()]


def _docling_to_markdown(path: str, suffix: str) -> str:
    try:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(path)
        if hasattr(result.document, "export_to_markdown"):
            return result.document.export_to_markdown()
    except Exception:
        if suffix == ".pdf":
            raise RuntimeError("PDF parsing requires Docling and a working converter installation.")
    return Path(path).read_text(encoding="utf-8")


def _infer_doc_title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        m = HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            return _normalize_heading(m.group(2))
    return fallback


def _emit_section_spans(
    doc_id: str,
    source_path: str,
    doc_title: str,
    section_path: list[str],
    text: str,
    order_start: int,
) -> tuple[list[SectionSpan], int]:
    spans: list[SectionSpan] = []
    order = order_start
    section = section_path[:] if section_path else ["Document"]
    major = section[0] if section else doc_title
    subsection = section[-1] if section else major
    is_reference, is_appendix = _section_flags(section)

    for block in _split_markdown_blocks(text):
        spans.append(
            SectionSpan(
                doc_id=doc_id,
                source_path=source_path,
                section_path=section,
                text=block,
                order_index=order,
                doc_title=doc_title,
                major_section=major,
                subsection=subsection,
                chunk_type=_classify_block(block, is_reference=is_reference, is_appendix=is_appendix),
                is_appendix=is_appendix,
                is_reference=is_reference,
                is_heading=False,
            )
        )
        order += 1

    return spans, order


def _markdown_to_sections(doc_id: str, source_path: str, markdown: str, doc_title: str) -> list[SectionSpan]:
    lines = markdown.splitlines()
    stack: list[str] = [doc_title]
    buffer: list[str] = []
    order = 0
    sections: list[SectionSpan] = []

    def flush_body() -> None:
        nonlocal order
        body = "\n".join(buffer).strip()
        if body:
            emitted, order = _emit_section_spans(doc_id, source_path, doc_title, stack, body, order)
            sections.extend(emitted)

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            flush_body()
            buffer.clear()

            level = len(m.group(1))
            heading = _normalize_heading(m.group(2))
            stack = stack[: max(1, level)]
            if level == 1:
                stack = [doc_title, heading]
            else:
                stack.append(heading)

            is_reference, is_appendix = _section_flags(stack)
            sections.append(
                SectionSpan(
                    doc_id=doc_id,
                    source_path=source_path,
                    section_path=stack[:],
                    text=heading,
                    order_index=order,
                    doc_title=doc_title,
                    major_section=stack[1] if len(stack) > 1 else stack[0],
                    subsection=heading,
                    chunk_type="heading",
                    is_appendix=is_appendix,
                    is_reference=is_reference,
                    is_heading=True,
                )
            )
            order += 1
            continue

        buffer.append(line)

    flush_body()
    if not sections:
        sections.append(
            SectionSpan(
                doc_id=doc_id,
                source_path=source_path,
                section_path=[doc_title, "Document"],
                text=markdown.strip(),
                order_index=0,
                doc_title=doc_title,
                major_section="Document",
                subsection="Document",
                chunk_type="body_paragraph",
                is_appendix=False,
                is_reference=False,
                is_heading=False,
            )
        )
    return sections


def parse_document(doc: Document) -> list[SectionSpan]:
    suffix = Path(doc.source_path).suffix.lower()
    metadata_title = str(doc.metadata.get("doc_title", "")).strip() if isinstance(doc.metadata, dict) else ""
    fallback_title = metadata_title or Path(doc.source_path).stem.replace("_", " ").replace("-", " ").strip().title() or "Document"
    if suffix == ".txt":
        text = doc.text.strip() if doc.text else Path(doc.source_path).read_text(encoding="utf-8").strip()
        return [
            SectionSpan(
                doc_id=doc.doc_id,
                source_path=doc.source_path,
                section_path=[fallback_title, "Document"],
                text=text,
                order_index=0,
                doc_title=fallback_title,
                major_section="Document",
                subsection="Document",
                chunk_type="body_paragraph",
                is_appendix=False,
                is_reference=False,
                is_heading=False,
            )
        ]

    extracted = _docling_to_markdown(doc.source_path, suffix)
    doc_title = _infer_doc_title(extracted, fallback_title)
    return _markdown_to_sections(doc.doc_id, doc.source_path, extracted, doc_title)


def parse_documents(docs: list[Document]) -> list[SectionSpan]:
    spans: list[SectionSpan] = []
    for doc in docs:
        spans.extend(parse_document(doc))
    return spans
