"""Check draft premises against narrowly relevant passages in the supplied papers."""

import re

from app.modules.claim_extraction.quality import normalize_claim

_TRANSFER = re.compile(r"\b(?:external|independent (?:test|validation)|out[- ]of[- ](?:domain|sample|distribution)|"
                       r"transferab\w*|generali[sz]\w*|real[- ]world|non[- ]lab\w*|field (?:conditions|settings|data|images|samples)|"
                       r"different (?:conditions|settings|populations))\b")
_EVALUATION = r"(?:test|evaluat|assess|validat)"
_ABSENCE = re.compile(
    rf"\b(?:untested|unvalidated|never (?:been )?{_EVALUATION}\w*|"
    rf"(?:was|were|has|have|had) not (?:been )?{_EVALUATION}\w*|"
    rf"(?:did|does|do) not {_EVALUATION}\w*|"
    rf"only {_EVALUATION}\w*.{{0,100}}\b(?:same|controlled|internal|held[- ]out)|"
    rf"{_EVALUATION}\w* only .{{0,100}}\b(?:same|controlled|internal|held[- ]out)|"
    r"only reports? results (?:on|from|for) (?:a |the )?(?:controlled|internal|same)\b|"
    rf"no (?:external |independent )?{_EVALUATION}\w* (?:was |were )?(?:performed|conducted|reported)|"
    r"no evidence (?:is|was) (?:provided|reported|available) (?:on|about|for|regarding))\b"
)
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
_DASHES = str.maketrans("‐‑–", "---")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|;|\n\s*\n")
_DATASET = re.compile(r"\bdata[- ]?sets?\b")
_NONRELEASE = re.compile(r"\b(?:not (?:been |made |been made )?(?:public\w*|released|shared|published)|"
                         r"unavailable|without public access|lack of public (?:access|availability))\b")
_PRIOR_WORK = re.compile(r"\b(?:(?:prior|previous|earlier|cited|other|related) (?:stud(?:y|ies)|works?|research)|"
                         r"(?:used|collected) in (?:these|those|the) works|other data[- ]?sets? (?:referenced|cited|reviewed))\b")
_QUESTION_PREMISE = re.compile(r"\b(?:when|given that|because)\s+(.+)")


def _normalized(text):
    return normalize_claim(text).translate(_DASHES).replace("’", "'")


def _terms(text):
    return set(re.findall(r"\b[^\W\d_]{4,}\b", text)) - _STOP


def _draft_statements(candidate):
    fields = [candidate["description"], *candidate.get("scope_limitations", [])]
    if analysis := candidate.get("limitation_analysis"):
        fields.extend(analysis[field] for field in ("affected_inference", "observable_outcome", "why_unresolved"))
    else:
        fields.extend(row["text"] for row in candidate["assertions"])
    return [_normalized(sentence) for text in dict.fromkeys(fields) for sentence in _SENTENCE.split(text)]


def _unreleased_dataset(text):
    return _DATASET.search(text) and _NONRELEASE.search(text)


def prior_dataset_scope_conflict(candidate, evidence):
    """Withhold an unqualified dataset-access premise when its citations describe prior work."""
    statements = _draft_statements(candidate)
    for question in {candidate["research_question"], candidate["unresolved_question"]}:
        if premise := _QUESTION_PREMISE.search(_normalized(question)):
            statements.append(premise[1])
    if not any(_unreleased_dataset(text) and not _PRIOR_WORK.search(text) for text in statements):
        return False
    excerpts = (_normalized(sentence) for row in evidence for sentence in _SENTENCE.split(row["quote"]))
    availability = [text for text in excerpts if _unreleased_dataset(text)]
    return bool(availability) and all(_PRIOR_WORK.search(text) for text in availability)


def external_evaluation_context(database, candidate, paper_ids, mode):
    """Return a few exact passages that warrant withholding a broad absence claim.

    This is a bounded same-paper lookup. A miss cannot establish absence, and a hit
    calls for review rather than proving that two different protocols are equivalent.
    """
    statements = _draft_statements(candidate)
    scope = _normalized(" ".join([candidate["research_question"], candidate["unresolved_question"], *statements]))
    if not _TRANSFER.search(scope) or not any(_ABSENCE.search(text) for text in statements):
        return []
    terms = _terms(_normalized(" ".join([scope, *(row["text"] for row in candidate["assertions"])])))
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
