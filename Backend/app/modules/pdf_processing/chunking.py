from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
import re

from app.modules.pdf_processing.errors import ChunkingError
from app.modules.pdf_processing.extraction import ExtractedPage, SourceSpan
from app.modules.pdf_processing.text import ligature_edits


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    page_number: int
    text: str
    page_text_start: int | None = None
    source_spans: tuple[SourceSpan, ...] = ()

    def storage_fields(self) -> dict:
        fields = {"chunk_index": self.chunk_index, "page_number": self.page_number, "text": self.text}
        if self.page_text_start is not None:
            fields["page_text_start"] = self.page_text_start
            fields["source_spans"] = [
                {"start": span.start, "end": span.end, "bbox": [round(value, 2) for value in span.bbox],
                 "kind": span.kind, **({"issues": list(span.issues)} if span.issues else {})}
                for span in self.source_spans
            ]
            if edits := ligature_edits(self.text):
                fields["retrieval_edits"] = edits
        return fields


class PageAwareChunker:
    """Split each source page independently so chunks never cross page bounds."""

    def __init__(self, chunk_size: int = 1_200, overlap: int = 200) -> None:
        if not 200 <= chunk_size <= 5_000:
            raise ChunkingError("Chunk size must be between 200 and 5000 characters.")
        if overlap < 0 or overlap >= chunk_size:
            raise ChunkingError("Chunk overlap must be zero or greater and smaller than chunk size.")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_pages(self, pages: list[ExtractedPage]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        for page in pages:
            if not page.spans:
                text = page.text.strip()
                for start, end in self._split_text(text):
                    chunks.append(TextChunk(len(chunks), page.page_number, text[start:end]))
                continue
            for eligible, source_spans in groupby(page.spans, key=lambda span: span.eligible):
                if eligible:
                    chunks.extend(self._chunk_region(page, len(chunks), list(source_spans)))
        if not chunks:
            raise ChunkingError("No text was available for chunking.")
        return chunks

    def _chunk_region(self, page, first_index, source_spans):
        offset = source_spans[0].start
        text = page.text[offset:source_spans[-1].end]
        ends = [span.end for span in source_spans]
        for index, (start, end) in enumerate(self._split_text(text, align_overlap=True)):
            begin_on_page, end_on_page = offset + start, offset + end
            overlaps = []
            for neighbor in range(bisect_right(ends, begin_on_page), len(source_spans)):
                span = source_spans[neighbor]
                if span.start >= end_on_page:
                    break
                overlaps.append(SourceSpan(max(span.start, begin_on_page) - begin_on_page,
                                           min(span.end, end_on_page) - begin_on_page,
                                           span.bbox, span.kind, span.issues))
            yield TextChunk(first_index + index, page.page_number, text[start:end], begin_on_page, tuple(overlaps))

    def _split_text(self, text, *, align_overlap=False):
        start = 0
        length = len(text)
        while start < length:
            end = min(start + self.chunk_size, length)
            if end < length:
                end = self._preferred_break(text, start, end, allow_line_break=align_overlap)
            window = text[start:end]
            if window.strip():
                yield start + len(window) - len(window.lstrip()), start + len(window.rstrip())
            if end >= length:
                break
            start = max(end - self.overlap, start + 1)
            if align_overlap and not text[start - 1].isspace() and not text[start].isspace():
                next_break = re.search(r"\s", text[start:end])
                if next_break:
                    start += next_break.start()
            while start < length and text[start].isspace():
                start += 1

    def _preferred_break(self, text: str, start: int, end: int, *, allow_line_break: bool) -> int:
        """Prefer paragraph then sentence boundaries in the latter half of a window."""
        lower_bound = start + (self.chunk_size // 2)
        window = text[lower_bound:end]
        paragraph = window.rfind("\n\n")
        if paragraph >= 0:
            return lower_bound + paragraph + 2
        sentence_matches = list(re.finditer(r"[.!?][\"')\]]?\s+", window))
        if sentence_matches:
            return lower_bound + sentence_matches[-1].end()
        space = window.rfind(" ")
        if allow_line_break:
            line_break = window.rfind("\n")
            if line_break > 0 and window[line_break - 1] not in "-‐‑\u00ad−":
                space = max(space, line_break)
        return lower_bound + space + 1 if space >= 0 else end
