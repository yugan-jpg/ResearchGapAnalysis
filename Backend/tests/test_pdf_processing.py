from pathlib import Path

import pytest
import pymupdf

from app.modules.pdf_processing.chunking import PageAwareChunker
from app.modules.pdf_processing.errors import ChunkingError, InvalidPdfError, ScannedPdfError, UnusablePdfTextError
from app.modules.pdf_processing.extraction import ExtractedPage, clean_page_text, extract_pdf
from app.modules.pdf_processing.text import retrieval_text


def test_extracts_multiple_pages_and_preserves_page_numbers(tmp_path: Path, pdf_factory) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(pdf_factory(["First page methods and values.", "Second page findings."]))

    result = extract_pdf(pdf_path)

    assert result.total_pages == 2
    assert [page.page_number for page in result.pages] == [1, 2]
    assert "methods" in result.pages[0].text
    assert result.pages_with_text == 2


def test_two_columns_are_read_as_columns_and_single_column_stays_ordered(tmp_path: Path) -> None:
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    page.insert_text((40, 40), "FULL WIDTH HEADER")
    page.insert_text((40, 100), "LEFT FIRST paragraph.")
    page.insert_text((40, 160), "LEFT SECOND paragraph.")
    page.insert_text((320, 100), "RIGHT FIRST paragraph.")
    page.insert_text((320, 160), "RIGHT SECOND paragraph.")
    page = document.new_page(width=600, height=800)
    page.insert_text((40, 100), "Single first paragraph.")
    page.insert_text((40, 160), "Single second paragraph.")
    page = document.new_page(width=600, height=800)
    for x, label in ((40, "COLUMN ONE"), (230, "COLUMN TWO"), (420, "COLUMN THREE")):
        page.insert_text((x, 100), label + " FIRST")
        page.insert_text((x, 160), label + " SECOND")
    path = tmp_path / "columns.pdf"
    document.save(path)
    document.close()
    pages = extract_pdf(path).pages
    text = pages[0].text
    assert text.index("LEFT FIRST") < text.index("LEFT SECOND") < text.index("RIGHT FIRST") < text.index("RIGHT SECOND")
    assert pages[1].text.index("Single first") < pages[1].text.index("Single second")
    text = pages[2].text
    assert text.index("COLUMN ONE SECOND") < text.index("COLUMN TWO FIRST") < text.index("COLUMN TWO SECOND") < text.index("COLUMN THREE FIRST")


def test_mekong_page_two_column_reading_order_when_available() -> None:
    path = Path(r"C:\Users\ASUS\Documents\ChatGPT\Bio Malaria papers\Genetic surveillance of Plasmodium falciparum populations following treatment policy revisions in the Greater Mekong Subregion.pdf")
    if not path.exists():
        pytest.skip("Original Mekong PDF is not available on this machine.")
    text = extract_pdf(path).pages[1].text
    assert text.index("molecular markers of resistance") < text.index("Between January 2017") < text.index("Cambodia starting in 2018")
    assert "2017¹⁶–¹⁹" in text


def test_cleaning_preserves_scientific_unicode() -> None:
    assert clean_page_text("α and μ\n\nvalues") == "α and μ\n\nvalues"
    assert clean_page_text("Cafe\u0301; −2 ≤ x; 5 µm") == "Café; −2 ≤ x; 5 µm"


def test_mixed_width_heading_separates_column_bands(tmp_path):
    path = tmp_path / "mixed.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=800)
        # Draw both columns in row order, with a short centered heading between bands.
        for y, left, right in ((80, "Upper left first.", "Upper right first."),
                               (120, "Upper left second.", "Upper right second."),
                               (250, "Lower left first.", "Lower right first."),
                               (290, "Lower left second.", "Lower right second.")):
            page.insert_text((45, y), left)
            page.insert_text((322, y), right)
        page.insert_text((273, 190), "Results", fontsize=16, fontname="hebo")
        document.save(path)
    page = extract_pdf(path).pages[0]
    assert page.text.split("\n\n") == ["Upper left first.", "Upper left second.", "Upper right first.",
                                         "Upper right second.", "Results", "Lower left first.", "Lower left second.",
                                         "Lower right first.", "Lower right second."]
    assert page.spans[4].kind == "heading"
    assert page.spans[4].bbox[0] == pytest.approx(273)


def test_ligature_expansion_maps_to_literal_source_without_changing_science(tmp_path):
    path = tmp_path / "science.pdf"
    source = "The ﬁtting eﬀect was not observed at −2 ≤ x, with μ = 5 µm."
    with pymupdf.open() as document:
        page = document.new_page()
        font = pymupdf.Font("helv")
        page.insert_font(fontname="FixtureFont", fontbuffer=font.buffer)
        page.insert_text((45, 75), source, fontname="FixtureFont")
        page.insert_text((45, 110), "Area was reported in m", fontname="FixtureFont")
        exponent_x = 45 + font.text_length("Area was reported in m", fontsize=11)
        page.insert_text((exponent_x, 106), "2", fontname="FixtureFont", fontsize=7)
        document.save(path)
    result = extract_pdf(path)
    page = result.pages[0]
    chunk = PageAwareChunker().chunk_pages(result.pages)[0]
    row = chunk.storage_fields()
    assert row["text"] == page.text and source in row["text"]
    assert "m²" in row["text"]
    assert "superscript_rendered" in row["source_spans"][1]["issues"]
    normalized = retrieval_text(row["text"], row["retrieval_edits"])
    assert "The fitting effect was not observed at −2 ≤ x, with μ = 5 µm." in normalized
    assert [(normalized[edit["start"]:edit["end"]], row["text"][edit["source_index"]]) for edit in row["retrieval_edits"]] == [
        ("fi", "ﬁ"), ("ff", "ﬀ"),
    ]
    assert "fitting effect" not in row["text"]


def test_wrapped_hyphens_and_equation_tokens_stay_intact(tmp_path):
    path = tmp_path / "formula.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((45, 100), "We observed a well-\ncontrolled response with no negative baseline.")
        page.insert_text((245, 200), "y = -2x + 1", fontname="cour")
        document.save(path)
    result = extract_pdf(path)
    page = result.pages[0]
    assert "well-\ncontrolled" in page.text and "y = -2x + 1" in page.text
    assert {"possible_line_break_hyphenation", "possible_equation"} <= set(result.page_issues[1])
    assert any(span.kind == "equation" for span in page.spans)


def _draw_bad_font(page):
    font = pymupdf.Font("helv")
    xref = page.insert_font(fontname="BadMapping", fontbuffer=font.buffer)
    page.insert_text((45, 160), "XXXX", fontname="BadMapping")
    _, cmap = page.parent.xref_get_key(xref, "ToUnicode")
    stream_id = int(cmap.split()[0])
    original = page.parent.xref_stream(stream_id)
    # Leave the rendered glyph in the font and make its declared text mapping unresolved.
    missing_glyph = font.has_glyph(ord("X"), fallback=False)
    mapping = f"1 beginbfchar\n<{missing_glyph:04x}> <fffd>\nendbfchar\n".encode()
    page.parent.update_stream(stream_id, original.replace(b"endcmap", mapping + b"endcmap"))


@pytest.mark.parametrize("with_body", [True, False])
def test_unmapped_glyph_regions_are_withheld_without_joining_neighboring_prose(tmp_path, with_body):
    path = tmp_path / "missing.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        if with_body:
            page.insert_text((45, 80), "The first independent paragraph can be read.")
            page.insert_text((45, 250), "The second independent paragraph can be read.")
        _draw_bad_font(page)
        document.save(path)
    if not with_body:
        with pytest.raises(UnusablePdfTextError):
            extract_pdf(path)
        return
    result = extract_pdf(path)
    page = result.pages[0]
    assert "����" in page.text
    assert result.storage_metadata()["extraction_quality"]["issues"]["unmapped_character"] == {
        "category": "observed", "page_count": 1, "sample_pages": [1],
    }
    chunks = PageAwareChunker().chunk_pages(result.pages)
    assert [chunk.text for chunk in chunks] == ["The first independent paragraph can be read.",
                                                "The second independent paragraph can be read."]
    for chunk in chunks:
        assert page.text[chunk.page_text_start:chunk.page_text_start + len(chunk.text)] == chunk.text


def test_tables_stay_separate_and_marginalia_and_image_only_pages_are_reported(tmp_path):
    path = tmp_path / "mixed-content.pdf"
    with pymupdf.open() as document:
        for index in range(2):
            page = document.new_page(width=600, height=800)
            page.insert_text((45, 35), "Publisher running header")
            page.insert_text((45, 110), f"Body paragraph number {index + 1} with a traceable scientific statement.")
            page.insert_text((295, 780), str(index + 1))
            if index == 0:
                for y, row in ((210, ("Group", "Count", "Error")), (228, ("North", "21", "2")),
                               (246, ("South", "17", "4"))):
                    for x, value in zip((65, 165, 260), row):
                        page.insert_text((x, y), value)
                page.insert_text((45, 705), "An original footnote was retained.")
        page = document.new_page(width=600, height=800)
        raster = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
        raster.clear_with(180)
        page.insert_image(page.rect, pixmap=raster)
        document.save(path)
    result = extract_pdf(path)
    page = result.pages[0]
    assert "Group\tCount\tError\nNorth\t21\t2\nSouth\t17\t4" in page.text
    assert {"possible_table", "repeated_marginalia"} <= set(result.page_issues[1])
    assert result.page_issues[3] == ("no_extractable_text", "image_only_page")
    chunks = PageAwareChunker().chunk_pages(result.pages)
    assert [chunk.page_number for chunk in chunks] == [1, 1, 2]
    assert chunks[1].text == "An original footnote was retained."
    assert all("Publisher" not in chunk.text and "North" not in chunk.text for chunk in chunks)


def test_chunk_offsets_remain_exact_across_paragraphs_and_overlap(tmp_path):
    path = tmp_path / "long-page.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=800)
        for number in range(12):
            page.insert_text((45, 50 + 40 * number),
                             f"Paragraph {number} reports one complete observation with its context and limitations.")
        document.save(path)
    result = extract_pdf(path)
    page = result.pages[0]
    chunks = PageAwareChunker(chunk_size=240, overlap=100).chunk_pages(result.pages)
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.text == page.text[chunk.page_text_start:chunk.page_text_start + len(chunk.text)]
        for span in chunk.source_spans:
            assert 0 <= span.start < span.end <= len(chunk.text)
            assert chunk.text[span.start:span.end] in page.text
    assert all(page.text[chunk.page_text_start - 1].isspace() for chunk in chunks[1:])


def test_rejects_invalid_pdf(tmp_path: Path) -> None:
    invalid = tmp_path / "not-a-pdf.pdf"
    invalid.write_bytes(b"not a pdf")

    with pytest.raises(InvalidPdfError):
        extract_pdf(invalid)


@pytest.mark.parametrize("with_image", [False, True])
def test_rejects_pdf_without_extractable_text(tmp_path: Path, with_image: bool) -> None:
    scanned = tmp_path / "image-only.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        if with_image:
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
            image.clear_with(128)
            page.insert_image(page.rect, pixmap=image)
        document.save(scanned)

    with pytest.raises(ScannedPdfError):
        extract_pdf(scanned)


def test_chunker_keeps_pages_order_and_overlap() -> None:
    text = " ".join(f"Sentence {number}." for number in range(300))
    chunks = PageAwareChunker(chunk_size=400, overlap=100).chunk_pages([
        ExtractedPage(page_number=3, text=text),
        ExtractedPage(page_number=4, text="Final page text."),
    ])

    assert len(chunks) > 2
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.page_number == 3 for chunk in chunks[:-1])
    assert chunks[-1].page_number == 4
    assert chunks[0].text[-50:] in chunks[1].text


@pytest.mark.parametrize("size,overlap", [(199, 0), (300, -1), (300, 300)])
def test_chunker_rejects_invalid_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ChunkingError):
        PageAwareChunker(size, overlap)
