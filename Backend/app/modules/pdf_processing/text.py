"""Reversible, retrieval-only edits for decoded typographic ligatures."""

from typing import TypedDict

_LIGATURES = dict(zip("ﬀﬁﬂﬃﬄ", ("ff", "fi", "fl", "ffi", "ffl")))


class RetrievalEdit(TypedDict):
    start: int
    end: int
    source_index: int
    replacement: str


def ligature_edits(source: str) -> list[RetrievalEdit]:
    """Each edit records the normalized range, source offset, and replacement."""
    edits = []
    extra = 0
    for index, character in enumerate(source):
        if expansion := _LIGATURES.get(character):
            start = index + extra
            edits.append({"start": start, "end": start + len(expansion), "source_index": index, "replacement": expansion})
            extra += len(expansion) - 1
    return edits


def retrieval_text(source: str, edits: list[RetrievalEdit] | None) -> str:
    if not edits:
        return source
    parts = []
    previous = 0
    for edit in edits:
        index = edit["source_index"]
        parts.extend((source[previous:index], edit["replacement"]))
        previous = index + 1
    parts.append(source[previous:])
    return "".join(parts)
