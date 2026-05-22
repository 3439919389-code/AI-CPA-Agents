from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto

from loguru import logger


class DocType(Enum):
    MARKDOWN = auto()
    PDF = auto()
    HTML = auto()
    PLAIN = auto()


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.text)


# ── token counter ─────────────────────────────────────────────

class TokenCounter:
    """Token counter with tiktoken primary + char-based fallback."""

    CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿]")

    def __init__(self, model: str = "cl100k_base"):
        self.model = model
        self.enc = None
        try:
            import tiktoken
            self.enc = tiktoken.get_encoding(model)
        except Exception:
            logger.warning(
                f"tiktoken unavailable for '{model}', using char-based fallback"
            )

    def count(self, text: str) -> int:
        if self.enc is not None:
            return len(self.enc.encode(text))
        return self._fallback_count(text)

    def truncate(self, text: str, max_tokens: int) -> str:
        if self.enc is not None:
            tokens = self.enc.encode(text)[:max_tokens]
            return self.enc.decode(tokens)
        # fallback: 1 CJK char ≈ 1.5 tokens, 1 word ≈ 1.3 tokens
        return self._fallback_truncate(text, max_tokens)

    def _fallback_count(self, text: str) -> int:
        """Rough estimation: CJK chars ~1.5 tokens, words ~1.3 tokens."""
        cjk_count = len(self.CJK_RE.findall(text))
        other = text
        for _ in range(cjk_count):
            other = self.CJK_RE.sub("", other, count=1)
        words = len(other.split())
        return int(cjk_count * 1.6 + words * 1.3)

    def _fallback_truncate(self, text: str, max_tokens: int) -> str:
        """Truncate to roughly max_tokens using character ratio."""
        limit = int(max_tokens * 0.7)  # conservative
        return text[:limit]


# ── step 1: structure-aware split ─────────────────────────────

def _split_by_headings(text: str) -> list[str]:
    """Split markdown by # headings, keep heading as prefix."""
    parts = re.split(r"(?=^#{1,6}\s)", text, flags=re.MULTILINE)
    return [p.strip() for p in parts if p.strip()]


def _split_by_pdf_sections(text: str) -> list[str]:
    """Split PDF text by form-feed or double-newline section markers."""
    parts = re.split(r"\f|\n(?=[A-Z0-9][\w\s]{2,60}\n)", text)
    return [p.strip() for p in parts if p.strip()]


def _split_by_html_sections(text: str) -> list[str]:
    """Split HTML by <section>, <article>, <h1>-<h6> tags."""
    parts = re.split(
        r"(?=<(?:section|article|h[1-6]|div\s+class\s*=\s*[\"'][\w-]*section)[^>]*>)",
        text, flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p.strip()]


def structural_split(text: str, doc_type: DocType) -> list[str]:
    if doc_type == DocType.MARKDOWN:
        return _split_by_headings(text)
    elif doc_type == DocType.PDF:
        return _split_by_pdf_sections(text)
    elif doc_type == DocType.HTML:
        return _split_by_html_sections(text)
    else:
        return [text]


# ── step 2: blank-line paragraph split ────────────────────────

def paragraph_split(text: str) -> list[str]:
    """Split by one or more blank lines."""
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


# ── step 3: length control ────────────────────────────────────

def _split_long_chunk(
    text: str, max_tokens: int, counter: TokenCounter
) -> list[str]:
    """Split a single chunk on sentence boundaries until under max_tokens."""
    if counter.count(text) <= max_tokens:
        return [text]

    sentences = re.split(r"(?<=[。！？.!?])\s*", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        candidate = f"{current} {sent}".strip()
        if counter.count(candidate) > max_tokens and current:
            chunks.append(current)
            current = sent
        else:
            current = candidate

    if current:
        # last resort: hard cut
        if counter.count(current) > max_tokens:
            chunks.append(counter.truncate(current, max_tokens))
        else:
            chunks.append(current)

    return chunks


# ── step 4: merge optimization ─────────────────────────────────

def _merge_short_chunks(
    chunks: list[str], min_tokens: int, counter: TokenCounter
) -> list[str]:
    """Merge short adjacent chunks so each satisfies min_tokens if possible."""
    if not chunks:
        return chunks

    merged: list[str] = []
    buffer = ""

    for ch in chunks:
        test = f"{buffer}\n\n{ch}".strip() if buffer else ch
        if counter.count(test) <= min_tokens * 2:
            buffer = test
        else:
            if buffer:
                merged.append(buffer)
            buffer = ch

    if buffer:
        merged.append(buffer)

    return merged


# ── step 5: sliding window overlap ────────────────────────────

def sliding_window(
    chunks: list[str],
    window_size: int = 2,
    overlap_tokens: int = 100,
    counter: TokenCounter | None = None,
) -> list[str]:
    """Generate overlapping chunks via sliding window.

    Each output chunk is formed by concatenating `window_size`
    adjacent source chunks, preserving context across boundaries.
    """
    if window_size <= 1:
        return chunks

    counter = counter or TokenCounter()
    result: list[str] = []

    for i in range(0, len(chunks), max(1, window_size - 1)):
        if i + window_size <= len(chunks):
            window = chunks[i : i + window_size]
            result.append("\n\n".join(window))
        else:
            # tail: join remaining
            tail = chunks[i:]
            if tail:
                result.append("\n\n".join(tail))
            break

    # If overlap_tokens is set, trim each chunk to that overlap from the
    # previous chunk's ending context (applied to the source chunks, not output)
    return result


# ── pipeline ───────────────────────────────────────────────────

@dataclass
class ChunkingConfig:
    doc_type: DocType = DocType.PLAIN
    max_tokens: int = 512
    min_tokens: int = 80
    overlap_tokens: int = 0
    tokenizer_model: str = "cl100k_base"
    window_size: int = 1          # >1 enables sliding window
    merge_short: bool = True
    include_metadata: bool = True


class ChunkingPipeline:
    """Multi-step chunking: structure → paragraph → length → merge → overlap."""

    def __init__(self, config: ChunkingConfig | None = None):
        self.config = config or ChunkingConfig()
        self.counter = TokenCounter(self.config.tokenizer_model)

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        meta = metadata or {}

        # step 1: structural
        sections = structural_split(text, self.config.doc_type)
        logger.debug(f"Step 1 structural: {len(sections)} sections")

        # step 2: paragraph
        paragraphs: list[str] = []
        for sec in sections:
            paragraphs.extend(paragraph_split(sec))
        logger.debug(f"Step 2 paragraph: {len(paragraphs)} paragraphs")

        # step 3: length control
        sized: list[str] = []
        for para in paragraphs:
            sized.extend(
                _split_long_chunk(para, self.config.max_tokens, self.counter)
            )
        logger.debug(f"Step 3 length-control: {len(sized)} chunks")

        # step 4: merge short
        if self.config.merge_short:
            sized = _merge_short_chunks(
                sized, self.config.min_tokens, self.counter
            )
            logger.debug(f"Step 4 merge: {len(sized)} chunks")

        # step 5: sliding window
        if self.config.window_size > 1:
            sized = sliding_window(
                sized,
                window_size=self.config.window_size,
                overlap_tokens=self.config.overlap_tokens,
                counter=self.counter,
            )
            logger.debug(f"Step 5 sliding-window: {len(sized)} chunks")

        chunks = [
            Chunk(text=t, metadata={**meta, "chunk_index": i, "token_count": self.counter.count(t)})
            for i, t in enumerate(sized)
        ]
        return chunks


# ── convenience functions ──────────────────────────────────────

def chunk_markdown(
    text: str,
    max_tokens: int = 512,
    min_tokens: int = 80,
    overlap_tokens: int = 0,
    window_size: int = 1,
) -> list[Chunk]:
    pipe = ChunkingPipeline(ChunkingConfig(
        doc_type=DocType.MARKDOWN,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        overlap_tokens=overlap_tokens,
        window_size=window_size,
    ))
    return pipe.chunk(text)


def chunk_pdf(
    text: str,
    max_tokens: int = 512,
    min_tokens: int = 80,
) -> list[Chunk]:
    pipe = ChunkingPipeline(ChunkingConfig(
        doc_type=DocType.PDF, max_tokens=max_tokens, min_tokens=min_tokens,
    ))
    return pipe.chunk(text)


def chunk_html(
    text: str,
    max_tokens: int = 512,
    min_tokens: int = 80,
) -> list[Chunk]:
    pipe = ChunkingPipeline(ChunkingConfig(
        doc_type=DocType.HTML, max_tokens=max_tokens, min_tokens=min_tokens,
    ))
    return pipe.chunk(text)


def auto_chunk(
    source: str,
    max_tokens: int = 512,
    min_tokens: int = 80,
) -> list[Chunk]:
    """自动识别文件类型，解析 + 切分一步完成。

    用法:
        chunks = auto_chunk('data.md')
        chunks = auto_chunk('report.pdf')
        chunks = auto_chunk('page.html')
    """
    from pathlib import Path

    path = Path(source)
    suffix = path.suffix.lower()

    # 读取文件
    if suffix in ('.md', '.markdown', '.txt'):
        text = path.read_text(encoding='utf-8')
        doc_type = DocType.MARKDOWN if suffix == '.md' or suffix == '.markdown' else DocType.PLAIN

    elif suffix == '.pdf':
        from ingestion.pdf_parser import PDFParser
        doc = PDFParser(extract_tables=False).parse(source)
        text = doc.full_text
        doc_type = DocType.PDF

    elif suffix in ('.html', '.htm'):
        text = path.read_text(encoding='utf-8')
        doc_type = DocType.HTML

    else:
        raise ValueError(f"不支持的文件类型: {suffix}")

    pipe = ChunkingPipeline(ChunkingConfig(
        doc_type=doc_type, max_tokens=max_tokens, min_tokens=min_tokens,
    ))
    return pipe.chunk(text, metadata={"source": str(path)})
