# PDF ingestion and source evidence

## Extraction design

The upload route checks the PDF signature and size, passes a temporary copy to PyMuPDF, and stores a SHA-256 digest. The application deletes its temporary upload after processing. Keep the original PDF to check evidence against the publication or to recover a layout version later.

The historical coordinate-sorted extractor could alternate between two columns on the same line. The first column-aware version retained paragraph structure but inferred full-width separators from a fixed midpoint and width. Its default PyMuPDF text options could also return raw character IDs when glyphs lacked Unicode mappings. Later claim rejections from interleaved input were observed separately from `provider_unavailable`, which is a provider error classification.

The `layout-v2` parser uses the existing PyMuPDF text dictionary and skips embedded image bytes during text extraction. It groups text lines into horizontal regions, looks for an overlapping column arrangement, and reads those columns within bands delimited by spanning text or likely headings. A short centered heading can divide two such bands. It preserves paragraph breaks and retains a newline after a hyphen at a visual wrap. It leaves the hyphen in place because the PDF alone may not establish whether it belongs to the word or expresses a mathematical sign.

Text-only dictionary extraction preserves source geometry without a second parser or rasterization pass. Disabling fallback character IDs causes undecoded glyphs to appear explicitly as replacement markers. A fallback that silently selects another parser's spelling would weaken quotation provenance. Poppler and `pdfplumber` are appropriate independent inspection tools for specific pages, and `pdfplumber` exposes geometry and table-debugging features. `pypdf` also offers layout text extraction, with limitations on document structure and image-only input. They are not runtime dependencies. OCR remains a targeted future option that would need separately labelled output and a source-image check. [PyMuPDF extraction flags](https://pymupdf.readthedocs.io/en/latest/vars.html#text-extraction-flags), [pdfplumber](https://github.com/jsvine/pdfplumber#extracting-tables), [pypdf extraction limitations](https://pypdf.readthedocs.io/en/stable/user/extract-text.html#why-text-extraction-is-hard)

## Meaning of stored text and offsets

| Data | Use |
| --- | --- |
| `papers.layout_extraction_version`, `extraction_engine`, `extraction_engine_version` | Identify the layout algorithm and installed extractor version. `content_sha256` or `source_content_sha256` identifies the PDF bytes. |
| `paper_chunks.text` | Canonical decoded evidence transcript. It uses NFC, reflows ordinary line breaks, keeps paragraph boundaries, and encodes supported raised digits and operators as superscript characters when MuPDF identifies them. `unicode_nfc` and `superscript_rendered` on source regions record these transformations when present. |
| `page_number`, `page_text_start`, `source_spans` | The one-based PDF page and the chunk's offset within the ordered transcript. A span's `start` and `end` are zero-based half-open character offsets in `text`. Its `bbox` is a region rectangle in unrotated PyMuPDF page coordinates, in points from the top left. Intersect a quotation's offsets with these spans to locate the original regions. Inserted paragraph separators have no physical box. |
| `paper_chunks.retrieval_edits` | Optional sparse edits for the decoded Latin ligatures `ﬀ`, `ﬁ`, `ﬂ`, `ﬃ`, and `ﬄ`. Each entry records the normalized `start` and `end`, canonical `source_index`, and `replacement`. The embedding backfill applies these edits in memory. No second full text copy is stored. |

Claim extraction, verification, and downstream evidence validation continue to match quotations against `paper_chunks.text`. A quote is exact within that transcript and can be located on the PDF page. The transcript's spacing, ligature encoding, and superscript representation can differ from the PDF's internal glyph encoding and visual layout. Claims requiring precise formatting should be checked against the original page. Search responses continue to return the canonical source text. The PDF, embedding model, and evidence validators each retain their existing roles.

Chunking keeps one PDF page per chunk, prefers paragraph and sentence boundaries, and adjusts the leading overlap toward a word boundary where the window allows. A withheld region separates eligible runs, so a chunk cannot imply that prose on its two sides was a continuous quotation.

## Quality and processing behavior

Upload, list, and detail responses report `extraction_quality` for versioned papers. Issues have an `observed` or `heuristic` category, a page count, and up to 12 example page numbers. `pages_with_text` includes any decoded page and `extraction_quality.usable_pages` counts pages with at least one eligible source region. Extraction quality describes document processing alone.

| Issue or outcome | Behavior |
| --- | --- |
| No text or image-only page | Omit the page from chunking. Report image-only pages separately when an image is present. An entirely textless upload returns HTTP 422. |
| Unmapped or replacement character | Mark the affected region and withhold it from chunking. Preserve surrounding eligible regions as separate runs. If no region is eligible, return HTTP 422 without storing a paper. |
| Private-use character, sparse page, possible disorder, possible equation or subscript | Report for review. Ordinary symbols, scientific operators, and unfamiliar alphabets remain eligible. No inferred glyph, operator, subscript, or word is inserted. |
| Compact aligned grid | Withhold a likely table when multiple short aligned columns and numeric rows meet the heuristic. The page preview preserves rows and cells for inspection. |
| Repeated short margin text or consistent page number | Exclude it when repeated on at least half of text-bearing pages and on at least two pages. A possible line-break hyphenation is tracked and retained. |
| `acceptable` or `questionable` | Eligible chunks are stored in both cases. Issues requiring review make the paper `questionable`. Routine margin exclusion and retained wraps alone leave it `acceptable`. |

These checks can miss a bad font mapping to an otherwise valid letter or a completely omitted glyph, such as a dropped `f`. They cannot infer the correct version of `fnal` or decide whether `Ten` should read `Then`. They also do not reconstruct tables with merged cells, unruled two-column tables, arbitrary equations, figure relationships, vertical text, or all publisher-specific flows. Use the PDF for any scientific result that depends on those features. A parser warning and a provider failure should be investigated independently.

## Legacy recovery

Versioned papers show their parser on `GET /api/papers/{paper_id}`. A missing version identifies an unversioned record. It does not establish which historical parser produced the document. Prioritize papers with visually disordered text, unexpected claim rejection patterns, or ingestion dates preceding the column-aware parser.

1. Obtain the original PDF and run the hash-checked dry run from `Backend`. Review the identified pages with and without their withheld regions.

   ```powershell
   .\.venv\Scripts\python.exe scripts\reingest_layout_version.py --paper-id '<old-paper-id>' --pdf 'C:\path\original.pdf' --preview-page 2 --preview-page 3
   ```

2. Compare the preview against the original PDF. Check reading order, numbers, negations, units, qualifiers, and nearby figures and tables. The dry run reports the deterministic replacement paper ID and writes no records. After approval, rerun with `--apply` to create a separate version. The ID includes the parent, source hash, parser and engine versions, and chunk settings. Repeating the same operation reuses its version and verifies the stored chunk source fields.
3. Review provenance for the new version with `scripts/migrate_paper_provenance.py`. It starts as `unknown` and remains outside genuine and synthetic scientific selection until explicitly classified. Same-publication checks follow the version lineage. For the reviewed version, backfill embeddings with its `paper_id`, then sample claim extraction on explicit fresh chunk IDs before expanding processing.
4. Prefer the reviewed layout version for new analysis. Keep historical assessments and old claim and chunk IDs available for audit. Unscoped vector search can still surface both layouts. Select the intended version explicitly where supported, check returned paper IDs during review, and count the layouts as one publication. Global retirement of old search hits requires a separate decision.

## Controlled validation

No additional runtime dependency, configuration setting, index, or data migration is required. The existing upload size, chunk size, and overlap settings still apply. Database writes for newly uploaded or reprocessed papers use the existing paper and chunk collections. The embedding model and dimensions remain unchanged.

The initial live upload produced 55 chunks from 16 usable pages. Quality diagnostics flagged ambiguous reading order on PDF page 3 and reported repeated marginalia, which was excluded. Claim extraction successfully produced source-grounded claims from `layout-v2` chunks. Bulk legacy recovery remains unapproved.

Test the upload and preview in an isolated validation environment first. Check a known mixed-layout paper and a document with weak or missing text. Confirm the quality fields, find a sampled quote on the rendered source page, and confirm that withheld regions never appear in new chunks. Start any live extraction with one manually reviewed chunk. Evaluate a provider failure separately from the extraction findings.

## Offline observations

On PDF page 2 of the locally available review, the legacy coordinate sort joined `cytoad-` to words from the other column before resuming at `herence`. The first column-aware parser already restored the order. `layout-v2` retained that order and represented the source wrap as `cytoad-\nherence`. I compared the source with a Poppler rendering. The panel above the prose illustrates why reading order within figures still needs visual review.

One 12-page paper returned 218 control characters in a SymbolMT font under the old defaults. Disabling character-ID fallback exposed 218 unmapped glyphs on four pages. On page 4, the 102 markers were in regions that appeared around the figure. The body sections checked on the rendered page remained available in eligible chunks. This confirms the detection and isolation of those glyphs. It does not recover the intended characters or explain the separately reported ASCII spelling defects.

In a synthetic page with an interleaved two-column drawing order and a centered section heading, both upper columns preceded the heading and both lower columns followed it. A known numeric grid remained in the inspection transcript and yielded no automated chunks. In a Unicode fixture, `ﬁtting eﬀect` stayed literal in the evidence and became `fitting effect` only at embedding time. The negation, minus sign, inequality, unit, and superscript remained intact.

Four local papers covered 68 pages. The table reports median extraction wall time from three local runs with PyMuPDF 1.28.2. The baseline was the former column-aware parser at `89e09c7`. These measurements cover extraction only.

| Local sample | Pages | Previous | `layout-v2` |
| --- | ---: | ---: | ---: |
| Mozambique study | 14 | 74 ms | 86 ms |
| Mekong study | 12 | 240 ms | 248 ms |
| Review | 31 | 1,914 ms | 264 ms |
| Zambia study | 11 | 55 ms | 61 ms |

The largest observed Python allocation peak was about 2.9 MiB for the new extractor and 2.7 MiB for the previous one, measured with `tracemalloc`. Native PyMuPDF allocations are outside those figures. The new source metadata added about 292 KiB of raw BSON across 509 chunks, averaging about 588 bytes per chunk before storage compression. These samples provide no corpus-wide quality, retrieval, or memory guarantee.

## Implementation files

- Ingestion and storage use `app/modules/pdf_processing/extraction.py`, `layout.py`, `text.py`, `chunking.py`, `errors.py`, and `repository.py`.
- API metadata uses `app/api/routes/papers.py` and `app/schemas/papers.py`.
- Embedding backfill uses `app/modules/embeddings/backfill.py` and `repository.py`. Additive recovery uses `scripts/reingest_layout_version.py`.
- Offline coverage is in `tests/test_pdf_processing.py`, `test_papers_api.py`, `test_layout_migration.py`, and `test_embeddings.py`.
