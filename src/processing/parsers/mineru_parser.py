"""
MinerU parser — Ingestion & Parsing layer (spec §5.1 / §5.6).

Replaces the per-format extractors (PyMuPDF / python-docx / …) with a single
unified parser. MinerU converts PDF / image / DOCX / PPTX / XLSX into structured
output; we read its flat, reading-order `*_content_list.json` and normalize each
block into a stable shape consumed by the structure-aware chunker (Bước 3).

Backend is chosen at runtime via settings.MINERU_BACKEND (pipeline | vlm | hybrid)
— same output format across backends, so this code is identical regardless.

Note: MinerU is a heavy dependency (models + optional GPU). It is invoked as a
subprocess (`mineru` CLI) so this module stays import-safe even when MinerU is not
installed; the binary is only required at parse() time.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class NormalizedBlock:
    """One content block from MinerU, normalized to a stable shape."""
    type: str                                   # text | title | table | image | equation | code | list | header | footer | ...
    text: Optional[str] = None                  # body/title text, or LaTeX for equations
    text_level: int = 0                         # 0 = body; 1 = h1; 2 = h2; ...
    page: int = 0                               # 0-based page index
    bbox: Optional[List[float]] = None          # [x0, y0, x1, y1], normalized 0-1000
    table_html: Optional[str] = None            # table_body (HTML)
    img_path: Optional[str] = None              # relative path to extracted image/chart/table image
    caption: Optional[str] = None               # joined image/table caption


@dataclass
class ParseResult:
    blocks: List[NormalizedBlock]
    source_path: str
    output_dir: Optional[str] = None            # MinerU output dir (holds images referenced by img_path)
    markdown_path: Optional[str] = None
    raw_content_list_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class MinerUParserError(Exception):
    pass


class MinerUParser:
    """Invoke MinerU and return normalized, reading-order blocks."""

    def __init__(
        self,
        backend: Optional[str] = None,
        device: Optional[str] = None,
        lang: Optional[str] = None,
        output_root: Optional[Path] = None,
        timeout_seconds: int = 1800,
        binary: str = "mineru",
    ):
        # Lazy import so the module (and the pure _normalize_blocks logic) stays
        # importable/testable without pydantic-settings installed.
        from config.settings import settings
        self.backend = (backend or settings.MINERU_BACKEND or "pipeline").lower()
        self.device = device if device is not None else settings.MINERU_DEVICE
        self.lang = lang if lang is not None else settings.MINERU_LANG
        self.output_root = Path(output_root or settings.MINERU_OUTPUT_DIR)
        self.timeout_seconds = timeout_seconds
        self.binary = binary

    # ------------------------------------------------------------------ public

    def parse(self, file_path: str) -> ParseResult:
        src = Path(file_path)
        if not src.exists():
            raise MinerUParserError(f"File not found: {file_path}")

        out_dir = self.output_root / src.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        self._run_mineru(src, out_dir)

        content_list_path = self._find_content_list(out_dir, src.stem)
        if not content_list_path:
            raise MinerUParserError(
                f"MinerU produced no *_content_list.json under {out_dir}"
            )

        raw = json.loads(content_list_path.read_text(encoding="utf-8"))
        blocks = self._normalize_blocks(raw)
        md = self._find_sibling(content_list_path, ".md")

        logger.info(
            "MinerU parsed %s → %d blocks (backend=%s)",
            src.name, len(blocks), self.backend,
        )
        return ParseResult(
            blocks=blocks,
            source_path=str(src),
            output_dir=str(content_list_path.parent),
            markdown_path=str(md) if md else None,
            raw_content_list_path=str(content_list_path),
        )

    # ----------------------------------------------------------------- private

    def _build_command(self, src: Path, out_dir: Path) -> List[str]:
        # Known-stable flags: -p (path), -o (output), -b (backend).
        # device/lang flag names can vary by MinerU version; only added when set.
        cmd = [self.binary, "-p", str(src), "-o", str(out_dir), "-b", self.backend]
        if self.lang:
            cmd += ["-l", self.lang]
        if self.device and self.backend != "pipeline":
            cmd += ["-d", self.device]
        return cmd

    def _run_mineru(self, src: Path, out_dir: Path) -> None:
        if shutil.which(self.binary) is None:
            raise MinerUParserError(
                f"MinerU binary '{self.binary}' not found on PATH. "
                f"Install with: pip install \"mineru[all]\""
            )
        cmd = self._build_command(src, out_dir)
        logger.info("Running MinerU: %s", " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise MinerUParserError(f"MinerU timed out after {self.timeout_seconds}s") from exc

        if proc.returncode != 0:
            raise MinerUParserError(
                f"MinerU failed (exit {proc.returncode}): {proc.stderr.strip()[:1000]}"
            )

    def _find_content_list(self, out_dir: Path, stem: str) -> Optional[Path]:
        # MinerU nests output as <out_dir>/<stem>/<backend>/<stem>_content_list.json.
        # Be tolerant: prefer an exact stem match, else newest *_content_list.json.
        candidates = sorted(
            out_dir.rglob("*_content_list.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            return None
        for p in candidates:
            if p.name == f"{stem}_content_list.json":
                return p
        return candidates[0]

    @staticmethod
    def _find_sibling(content_list_path: Path, suffix: str) -> Optional[Path]:
        stem = content_list_path.name.replace("_content_list.json", "")
        sibling = content_list_path.with_name(f"{stem}{suffix}")
        return sibling if sibling.exists() else None

    @staticmethod
    def _join_caption(value: Any) -> Optional[str]:
        if isinstance(value, list):
            parts = [str(v).strip() for v in value if str(v).strip()]
            return "\n".join(parts) or None
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @classmethod
    def _normalize_blocks(cls, raw: List[Dict[str, Any]]) -> List[NormalizedBlock]:
        """Map MinerU content_list.json items → NormalizedBlock (pure, unit-tested)."""
        blocks: List[NormalizedBlock] = []
        if not isinstance(raw, list):
            return blocks

        for item in raw:
            if not isinstance(item, dict):
                continue
            btype = str(item.get("type") or "text").lower()
            page = int(item.get("page_idx") or 0)
            bbox = item.get("bbox")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = None

            block = NormalizedBlock(type=btype, page=page, bbox=bbox)

            if btype in {"text", "title", "header", "footer", "list"}:
                if btype == "list":
                    items = item.get("list_items") or []
                    block.text = "\n".join(str(x).strip() for x in items if str(x).strip()) or None
                else:
                    block.text = (item.get("text") or "").strip() or None
                block.text_level = int(item.get("text_level") or 0)
            elif btype == "table":
                block.table_html = item.get("table_body") or None
                block.img_path = item.get("img_path") or None
                block.caption = cls._join_caption(item.get("table_caption"))
            elif btype in {"image", "chart"}:
                block.img_path = item.get("img_path") or None
                block.caption = cls._join_caption(item.get("image_caption"))
            elif btype == "equation":
                block.text = (item.get("text") or "").strip() or None
                block.img_path = item.get("img_path") or None
            elif btype == "code":
                block.text = (item.get("code_body") or "").strip() or None
                block.caption = cls._join_caption(item.get("code_caption"))
            else:
                block.text = (item.get("text") or "").strip() or None

            blocks.append(block)

        return blocks
