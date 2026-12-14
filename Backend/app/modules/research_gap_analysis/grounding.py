"""Conservatively screen claims that external performance was never evaluated."""

import re
import unicodedata


_TRANSFER = re.compile(r"\b(?:external|independent (?:test|validation)|out[- ]of[- ](?:domain|sample|distribution)|"
                       r"transferab\w*|generali[sz]\w*|real[- ]world|field (?:conditions|settings|data|images|samples)|"
                       r"different (?:conditions|settings|populations))\b")
_ABSENCE = re.compile(r"\b(?:untested|unvalidated|never (?:tested|evaluated|assessed|validated)|"
                      r"(?:was|were|has been|have been) not (?:tested|evaluated|assessed|validated)|"
                      r"(?:evaluated|tested|validated) only .{0,100}\b(?:same|controlled|internal)|"
                      r"no evidence (?:is|was) (?:provided|reported|available) (?:on|about|for|regarding))\b")
_OUTSIDE_SOURCE = re.compile(r"\b(?:external|independent (?:test|validation|dataset)|unseen (?:data|sites|images)|"
                             r"out[- ]of[- ](?:domain|sample|distribution)|real[- ](?:world|setting)|"
                             r"(?:conditions|settings) different from|outside (?:the |our )?(?:training|dataset)|"
                             r"obtained .{0,35} (?:verified|additional|separate) datasets?|"
                             r"(?:train(?:ed|ing)|test(?:ed|ing)) on .{0,45} and test(?:ed|ing) on)\b")
_OBSERVED = re.compile(r"\b(?:we (?:obtained|achieved|measured|observed|found|report)|"
                       r"(?:accuracy|performance|sensitivity|error|precision|recall|score|agreement) "
                       r"(?:was|were|of|is|dropped|fell|declined|improved|is reduced)|"
                       r"(?:model|method|approach) (?:failed|performed))\b")
_STOP = set("about after although among applied apply based being both case captured collected conditions dataset datasets "
            "does during evidence field from have images into leaving model models only other paper provided reported results "
            "same settings source study test tested testing that their them these this those training under using when where "
            "while with without world would".split())


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _terms(text):
    return set(re.findall(r"\b[^\W\d_]{4,}\b", text)) - _STOP


def external_evaluation_context(database, candidate, paper_ids, mode):
    """Return a few exact passages that warrant withholding a broad absence claim.

    This is a bounded same-paper lookup. A miss cannot establish absence, and a hit
    calls for review rather than proving that two different protocols are equivalent.
    """
    rationale = _normalized(" ".join([candidate["description"], *(row["text"] for row in candidate["assertions"])]))
    scope = _normalized(" ".join([candidate["research_question"], candidate["unresolved_question"], rationale]))
    if not _TRANSFER.search(scope) or not _ABSENCE.search(rationale):
        return []
    terms = _terms(scope)
    admitted = sorted(database.papers.distinct("paper_id", {"paper_id": {"$in": list(paper_ids)}, "provenance": mode}))
    hits = []
    for paper_id in admitted:
        rows = database.paper_chunks.find({"paper_id": paper_id, "text": {"$type": "string"}},
                                          {"_id": 0, "paper_id": 1, "chunk_id": 1, "page_number": 1, "text": 1,
                                           "chunk_index": 1})
        for row in rows.sort("chunk_index", 1).limit(192):
            for paragraph in re.split(r"\n\s*\n", row["text"]):
                passage = _normalized(paragraph)
                if _OUTSIDE_SOURCE.search(passage) and _OBSERVED.search(passage):
                    score = len(terms & _terms(passage))
                    if score >= 2:
                        hits.append((score, {**row, "text": paragraph}))
    hits.sort(key=lambda item: (-item[0], item[1]["page_number"], item[1].get("chunk_index", 0)))
    selected = {}
    for _, row in hits:
        selected.setdefault((row["paper_id"], row["page_number"]), row)
    return list(selected.values())[:3]
