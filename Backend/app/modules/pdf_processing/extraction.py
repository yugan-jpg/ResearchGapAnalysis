from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
import re
import unicodedata

import pymupdf

from app.modules.pdf_processing.errors import (
    EmptyPdfError,
    InvalidPdfError,
    PasswordProtectedPdfError,
    ScannedPdfError,
    UnusablePdfTextError,
)
from app.modules.pdf_processing.layout import Box, Region, RegionKind, classify_regions, enclosing_box, horizontal_groups, order_regions


LAYOUT_VERSION = "layout-v2"
MAX_ISSUE_PAGE_EXAMPLES = 12
_TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~(pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
                                         | getattr(pymupdf, "TEXT_USE_GID_FOR_UNKNOWN_UNICODE", 0))
_SUPER_DIGITS = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
_INVALID_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_WARNINGS = {
    "no_extractable_text": "Some pages contain no extractable text. Image-only content requires OCR.",
    "image_only_page": "Some pages have images and no extractable text. OCR was not run.",
    "sparse_page": "Some pages have very little extracted text. Inspect the original PDF.",
    "unmapped_character": "Some source regions contain unmapped characters and were excluded from automated processing.",
    "private_use_character": "Some regions contain private-use characters. Verify their meaning in the original PDF.",
    "possible_line_break_hyphenation": "Some possible word continuations retain their original hyphens and line breaks.",
    "ambiguous_reading_order": "Some blocks may have ambiguous reading order. Check the original page layout.",
    "possible_table": "Some possible table regions were excluded. Inspect the original tables for row and column relationships.",
    "possible_equation": "Some regions contain possible equations. Verify mathematical layout in the original PDF.",
    "possible_subscript": "Some regions may contain subscripts whose layout requires review in the original PDF.",
    "repeated_marginalia": "Repeated margin text or page numbers were excluded from automated processing.",
    "no_usable_region": "Some pages have no text regions eligible for automated processing.",
}
_OBSERVED_ISSUES = {"no_extractable_text", "image_only_page", "unmapped_character", "private_use_character", "no_usable_region"}


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    bbox: Box
    kind: RegionKind
    issues: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return self.kind not in {"table", "marginalia"} and "unmapped_character" not in self.issues


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str
    spans: tuple[SourceSpan, ...] = ()


@dataclass(frozen=True)
class ExtractionResult:
    total_pages: int
    pages: list[ExtractedPage]
    metadata: dict[str, str]
    page_issues: dict[int, tuple[str, ...]] = field(default_factory=dict)
    layout_extraction_version: str | None = None
    extraction_engine_version: str | None = None

    @property
    def pages_with_text(self) -> int:
        return len(self.pages)

    @property
    def warnings(self) -> list[str]:
        if self.layout_extraction_version:
            issues = {code for codes in self.page_issues.values() for code in codes}
            return [message for code, message in _WARNINGS.items() if code in issues]
        warnings = []
        if self.pages_with_text < self.total_pages:
            warnings.append("Some pages contain no extractable text; scanned content requires OCR.")
        if any(len(page.text.strip()) < 40 for page in self.pages):
            warnings.append("Some pages have very little extracted text; inspect the PDF for extraction quality.")
        return warnings

    def storage_metadata(self) -> dict:
        if not self.layout_extraction_version:
            return {"extraction_warnings": self.warnings}
        issue_pages = defaultdict(list)
        for page_number, issues in sorted(self.page_issues.items()):
            for issue in issues:
                issue_pages[issue].append(page_number)
        needs_review = set(issue_pages) - {"repeated_marginalia", "possible_line_break_hyphenation"}
        return {
            "layout_extraction_version": self.layout_extraction_version,
            "extraction_engine": "pymupdf_text_dict",
            "extraction_engine_version": self.extraction_engine_version,
            "extraction_warnings": self.warnings,
            "extraction_quality": {
                "status": "questionable" if needs_review else "acceptable",
                "usable_pages": sum(any(span.eligible for span in page.spans) for page in self.pages),
                "issues": {code: {"category": "observed" if code in _OBSERVED_ISSUES else "heuristic",
                                  "page_count": len(numbers), "sample_pages": numbers[:MAX_ISSUE_PAGE_EXAMPLES]}
                           for code, numbers in sorted(issue_pages.items())},
            },
        }


def clean_page_text(raw_text: str) -> str:
    """Normalize whitespace while retaining paragraph boundaries and Unicode."""
    normalized = unicodedata.normalize("NFC", raw_text).replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: list[str] = []
    current_lines: list[str] = []
    for line in normalized.split("\n"):
        line = re.sub(r"[\t \f\v]+", " ", line).strip()
        if line:
            current_lines.append(line)
        elif current_lines:
            paragraphs.append(_wrap_lines(current_lines))
            current_lines = []
    if current_lines:
        paragraphs.append(_wrap_lines(current_lines))
    return "\n\n".join(paragraphs)


def _wrap_lines(lines):
    parts = [lines[0]]
    for previous, line in zip(lines, lines[1:]):
        # A hyphen at a visual wrap can be lexical, typographical, or a minus sign.
        parts.extend(("\n" if previous.endswith(("-", "‐", "‑", "\u00ad", "−")) else " ", line))
    return "".join(parts)


def _read_regions(page: pymupdf.Page) -> tuple[list[Region], float, float]:
    data = page.get_text("dict", flags=_TEXT_FLAGS, sort=False)
    width, height = data["width"], data["height"]
    regions = []
    for block in data["blocks"]:
        lines = [region for line in block.get("lines", ()) if (region := _read_line(line)) is not None]
        for group in horizontal_groups(lines, width * 0.02):
            group.sort(key=lambda region: (region.center_y, region.bbox[0]))
            raw_text = "\n".join(line.text for line in group)
            text = clean_page_text(raw_text)
            issues = {issue for line in group for issue in line.issues}
            if not unicodedata.is_normalized("NFC", raw_text):
                issues.add("unicode_nfc")
            if re.search(r"\w[-‐‑\u00ad−]\n\w", text):
                issues.add("possible_line_break_hyphenation")
            main = max(group, key=lambda region: len(region.text))
            regions.append(Region(text, enclosing_box([r.bbox for r in group]), main.font_size, main.bold,
                                  len(group), issues=tuple(sorted(issues))))
    return classify_regions(regions), width, height


def _read_line(line) -> Region | None:
    spans = [span for span in line["spans"] if span["text"]]
    if not spans:
        return None
    main = max(spans, key=lambda span: len(span["text"].strip()))
    parts = []
    issues = set()
    for span in spans:
        # A fallback CID or control character does not establish a decoded scientific character.
        value = _INVALID_CHARACTERS.sub("�", span["text"])
        if "�" in value:
            issues.add("unmapped_character")
        if any(unicodedata.category(character) == "Co" for character in value):
            issues.add("private_use_character")
        if span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT:
            rendered = value.translate(_SUPER_DIGITS)
            if rendered != value:
                issues.add("superscript_rendered")
            value = rendered
        elif (span["size"] < main["size"] * 0.85 and span["origin"][1] > main["origin"][1] + 1
              and any(character.isdecimal() for character in value)):
            issues.add("possible_subscript")
        parts.append(value)
    text = "".join(parts).strip()
    if not text:
        return None
    if abs(line.get("dir", (1, 0))[1]) > 0.1:
        issues.add("ambiguous_reading_order")
    return Region(text, tuple(line["bbox"]), main["size"], bool(main["flags"] & pymupdf.TEXT_FONT_BOLD), 1,
                  issues=tuple(sorted(issues)))


def _margin_key(region, height, page_number):
    if region.line_count > 2 or len(region.text) > 150 or region.kind in {"table", "equation"}:
        return None
    if region.bbox[3] <= height * 0.09:
        edge = "top"
    elif region.bbox[1] >= height * 0.91:
        edge = "bottom"
    else:
        return None
    if len(region.text) <= 4 and region.text.isdecimal():
        return edge, "page_number", int(region.text) - page_number
    return edge, "literal", region.text


def _standardize(pages):
    occurrences = defaultdict(set)
    for page_number, regions, _, height, _ in pages:
        for region in regions:
            if key := _margin_key(region, height, page_number):
                occurrences[key].add(page_number)
    text_pages = sum(bool(regions) for _, regions, _, _, _ in pages)
    repeated = {key for key, numbers in occurrences.items() if len(numbers) >= max(2, (text_pages + 1) // 2)}
    result = []
    page_issues = {}
    for number, regions, width, height, has_images in pages:
        if not regions:
            codes = ("no_extractable_text", "image_only_page") if has_images else ("no_extractable_text",)
            page_issues[number] = codes
            continue
        body, margins = [], []
        for region in regions:
            if _margin_key(region, height, number) in repeated:
                margins.append(replace(region, kind="marginalia", issues=(*region.issues, "repeated_marginalia")))
            else:
                body.append(region)
        ordered, ambiguous = order_regions(body, width)
        top = [r for r in margins if r.center_y < height / 2]
        bottom = [r for r in margins if r.center_y >= height / 2]
        parts, spans, offset = [], [], 0
        for region in (*sorted(top, key=lambda r: r.center_y), *ordered, *sorted(bottom, key=lambda r: r.center_y)):
            end = offset + len(region.text)
            parts.append(region.text)
            spans.append(SourceSpan(offset, end, region.bbox, region.kind, region.issues))
            offset = end + 2
        issues = {issue for span in spans for issue in span.issues if issue in _WARNINGS}
        if sum(span.end - span.start for span in spans if span.eligible) < 40:
            issues.add("sparse_page")
        if ambiguous:
            issues.add("ambiguous_reading_order")
        if not any(span.eligible for span in spans):
            issues.add("no_usable_region")
        if issues:
            page_issues[number] = tuple(sorted(issues))
        result.append(ExtractedPage(number, "\n\n".join(parts), tuple(spans)))
    return result, page_issues


def _reliable_metadata(document: pymupdf.Document) -> dict[str, str]:
    metadata = document.metadata or {}
    result: dict[str, str] = {}
    for source_key, target_key in (("title", "title"), ("author", "author")):
        value = (metadata.get(source_key) or "").strip()
        if value and value.lower() not in {"untitled", "unknown"}:
            result[target_key] = value[:500]
    return result


def extract_pdf(path: Path) -> ExtractionResult:
    """Extract readable text, preserving 1-based source PDF page numbers."""
    try:
        document = pymupdf.open(path)
    except (pymupdf.FileDataError, RuntimeError, OSError) as error:
        raise InvalidPdfError("The uploaded file is not a valid, readable PDF.") from error

    try:
        if document.needs_pass:
            raise PasswordProtectedPdfError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise EmptyPdfError("The PDF contains no pages.")

        raw_pages = []
        for index, page in enumerate(document, start=1):
            regions, width, height = _read_regions(page)
            raw_pages.append((index, regions, width, height, bool(not regions and page.get_image_info())))

        pages, issues = _standardize(raw_pages)
        if not pages:
            raise ScannedPdfError("No readable text was found. Scanned or image-only PDFs require OCR, which is not available yet.")
        if not any(span.eligible for page in pages for span in page.spans):
            raise UnusablePdfTextError("No extracted text regions are suitable for automated processing. Review the original PDF.")
        return ExtractionResult(document.page_count, pages, _reliable_metadata(document), issues,
                                LAYOUT_VERSION, pymupdf.VersionBind)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise InvalidPdfError("The PDF is corrupted or cannot be read.") from error
    finally:
        document.close()
