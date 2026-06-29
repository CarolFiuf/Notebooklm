"""
Structure-aware parent-child chunk builder (spec §5.6.2).

Consumes normalized MinerU blocks (reading order + heading levels) and produces:
  - text chunks as parent/child (small-to-big): children are embedded, parents are
    returned to the LLM for context;
  - tables as a single chunk (modality='table', never split);
  - images/charts as assets (+ an optional caption text chunk for text search).

Sizes are measured in TOKENS. The tokenizer is injected (`token_count`) so this
module is dependency-free and unit-testable; the real pipeline passes the BGE-M3
tokenizer. Default is a rough char-based heuristic.

Output chunk dict shape matches DocumentProcessor._chunk_record_kwargs:
  chunk_index, content, retrieval_text, chunk_role, modality, parent_key,
  structure_path, page_number, content_hash, metadata
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.processing.parsers.mineru_parser import NormalizedBlock

TokenCount = Callable[[str], int]


def _default_token_count(s: str) -> int:
    """Rough heuristic (~4 chars/token). Real pipeline injects BGE-M3 tokenizer."""
    return max(1, len(s) // 4)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()  # 64 hex chars


def _breadcrumb(structure_path: Dict[str, Any]) -> str:
    parts = [str(v) for k, v in structure_path.items() if k.startswith("h") and v]
    return " > ".join(parts)


def _split_words_by_tokens(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    count: TokenCount,
) -> List[Tuple[int, int]]:
    """Split into child spans (start_word, end_word) each ≤ max_tokens, with overlap."""
    words = text.split()
    n = len(words)
    if n == 0:
        return []
    overlap_words = max(0, int(overlap_tokens / 1.3)) if overlap_tokens else 0
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and count(" ".join(words[i:j + 1])) <= max_tokens:
            j += 1
        spans.append((i, j))
        if j >= n:
            break
        i = max(j - overlap_words, i + 1)
    return spans


class StructureAwareChunker:
    def __init__(
        self,
        token_count: Optional[TokenCount] = None,
        target_child_tokens: int = 320,
        child_overlap_tokens: int = 64,
        target_parent_tokens: int = 1024,
        min_chunk_chars: int = 1,
    ):
        self.count = token_count or _default_token_count
        self.target_child_tokens = target_child_tokens
        self.child_overlap_tokens = child_overlap_tokens
        self.target_parent_tokens = target_parent_tokens
        self.min_chunk_chars = min_chunk_chars

    # ------------------------------------------------------------------ public

    def build(
        self,
        blocks: List[NormalizedBlock],
        doc_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        doc_metadata = doc_metadata or {}
        chunks: List[Dict[str, Any]] = []
        assets: List[Dict[str, Any]] = []
        self._idx = 0
        self._section_no = 0
        heading: Dict[int, str] = {}
        buffer: List[str] = []
        buffer_page: Optional[int] = None

        def structure_for(page: Optional[int]) -> Dict[str, Any]:
            sp: Dict[str, Any] = {}
            for lvl in sorted(heading):
                sp[f"h{lvl}"] = heading[lvl]
            if page is not None:
                sp["page"] = page
            return sp

        def flush():
            nonlocal buffer, buffer_page
            text = "\n".join(p for p in buffer if p.strip()).strip()
            buffer = []
            page = buffer_page
            buffer_page = None
            if not text:
                return
            self._emit_text_section(chunks, text, structure_for(page), page, doc_metadata)

        for blk in blocks:
            btype = blk.type
            if btype in {"header", "footer"}:
                continue

            if btype == "title" or (btype == "text" and blk.text_level and blk.text_level > 0):
                flush()
                lvl = blk.text_level or 1
                heading[lvl] = (blk.text or "").strip()
                for deeper in [k for k in heading if k > lvl]:
                    heading.pop(deeper, None)
                continue

            if btype == "table":
                flush()
                self._emit_table(chunks, blk, structure_for(blk.page), doc_metadata)
                continue

            if btype in {"image", "chart"}:
                flush()
                self._emit_image(chunks, assets, blk, structure_for(blk.page), doc_metadata)
                continue

            # body text / list / equation / code → accumulate
            piece = blk.text
            if btype == "equation" and piece:
                piece = f"$$ {piece} $$"
            if piece and piece.strip():
                if buffer_page is None:
                    buffer_page = blk.page
                buffer.append(piece.strip())

        flush()
        return chunks, assets

    # ----------------------------------------------------------------- private

    def _new_index(self) -> int:
        i = self._idx
        self._idx += 1
        return i

    def _emit_text_section(self, chunks, text, structure_path, page, doc_metadata):
        words = text.split()
        spans = _split_words_by_tokens(
            text, self.target_child_tokens, self.child_overlap_tokens, self.count
        )
        if not spans:
            return
        crumb = _breadcrumb(structure_path)

        # Single small child → standalone 'text' chunk (no pointless parent).
        if len(spans) == 1:
            content = " ".join(words[spans[0][0]:spans[0][1]]).strip()
            self._append_chunk(chunks, content, "text", "text", None,
                               structure_path, page, crumb, doc_metadata)
            return

        # Group children into parents by parent-token budget (contiguous word spans).
        self._section_no += 1
        groups: List[List[Tuple[int, int]]] = []
        cur: List[Tuple[int, int]] = []
        cur_tok = 0
        for sp in spans:
            seg = " ".join(words[sp[0]:sp[1]])
            t = self.count(seg)
            if cur and cur_tok + t > self.target_parent_tokens:
                groups.append(cur)
                cur, cur_tok = [], 0
            cur.append(sp)
            cur_tok += t
        if cur:
            groups.append(cur)

        for gi, group in enumerate(groups):
            parent_key = f"sec{self._section_no}-p{gi}"
            p_start, p_end = group[0][0], group[-1][1]
            parent_content = " ".join(words[p_start:p_end]).strip()
            # Parent: stored for context, NOT embedded (retrieval_text=None).
            self._append_chunk(chunks, parent_content, "parent", "text", parent_key,
                               structure_path, page, crumb, doc_metadata, retrieval_text=None)
            for sp in group:
                child_content = " ".join(words[sp[0]:sp[1]]).strip()
                if not child_content:
                    continue
                self._append_chunk(chunks, child_content, "child", "text", parent_key,
                                   structure_path, page, crumb, doc_metadata)

    def _emit_table(self, chunks, blk, structure_path, doc_metadata):
        content = (blk.table_html or "").strip()
        if not content:
            return
        crumb = _breadcrumb(structure_path)
        # Embed caption + de-tagged table text; keep HTML as content for display/LLM.
        text_for_retrieval = blk.caption or ""
        meta = {"img_path": blk.img_path, "caption": blk.caption, "bbox": blk.bbox}
        self._append_chunk(chunks, content, "text", "table", None,
                           structure_path, blk.page, crumb, doc_metadata,
                           retrieval_text=self._with_crumb(crumb, (text_for_retrieval + "\n" + content).strip()),
                           extra_meta=meta)

    def _emit_image(self, chunks, assets, blk, structure_path, doc_metadata):
        assets.append({
            "modality": "image",
            "asset_type": "image",
            "file_path": blk.img_path,
            "page_number": blk.page,
            "bbox": blk.bbox,
            "caption": blk.caption,
            "structure_path": structure_path,
        })
        # Caption becomes a tiny searchable text chunk (if present).
        if blk.caption and blk.caption.strip():
            crumb = _breadcrumb(structure_path)
            self._append_chunk(chunks, blk.caption.strip(), "text", "image", None,
                               structure_path, blk.page, crumb, doc_metadata,
                               extra_meta={"img_path": blk.img_path, "bbox": blk.bbox})

    def _with_crumb(self, crumb: str, content: str) -> str:
        return f"{crumb}\n{content}" if crumb else content

    def _append_chunk(self, chunks, content, role, modality, parent_key,
                      structure_path, page, crumb, doc_metadata,
                      retrieval_text: Optional[str] = "__auto__",
                      extra_meta: Optional[Dict[str, Any]] = None):
        if not content or len(content) < self.min_chunk_chars:
            return
        if retrieval_text == "__auto__":
            retrieval_text = self._with_crumb(crumb, content)
        meta = {**doc_metadata}
        if extra_meta:
            meta.update({k: v for k, v in extra_meta.items() if v is not None})
        meta.update({"chunk_role": role, "modality": modality})
        chunks.append({
            "chunk_index": self._new_index(),
            "content": content,
            "retrieval_text": retrieval_text,
            "chunk_role": role,
            "modality": modality,
            "parent_key": parent_key,
            "structure_path": structure_path or None,
            "page_number": page,
            "content_hash": _content_hash(content),
            "metadata": meta,
        })
