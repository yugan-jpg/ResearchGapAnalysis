"""Choose a small spread of source chunks for pipeline claim extraction."""

import re
import unicodedata


_HEADINGS = (
    ("references", r"references|bibliography|acknowledg(?:e)?ments|author contributions"),
    ("limitations", r"(?:study )?limitations?(?: and future work)?"),
    ("results", r"(?:experimental )?(?:results|findings)(?: and discussion)?"),
    ("discussion", r"discussion(?: and conclusions?)?|conclusions?(?: and future work)?"),
    ("methods", r"(?:materials and )?methods?|methodology|(?:experimental|study) (?:design|setup|settings?)|"
                r"benchmarking .{1,48}|(?:the )?.{1,45} dataset"),
    ("intro", r"abstract|introduction|related work|background"),
)
_ORDER = ("results", "methods", "discussion", "limitations")
_NUMBER = re.compile(r"^\d+(?:\.\d+)*\.?\s+")
_LIMITATION_LEAD = re.compile(r"^(?:however,\s*)?(?:there (?:are|were)|we acknowledge)\b.{0,50}\blimitations?\b", re.I)


def representative_chunks(rows, limit, retry_failed=False):
    """Prefer distinct substantive sections, then spread across the available body."""
    covered = dict.fromkeys(_ORDER, 0)
    choices = []
    section = "intro"
    for row in rows:
        lines = unicodedata.normalize("NFKC", row["text"]).splitlines()
        found = set()
        for line in lines:
            heading = _NUMBER.sub("", line.strip()).rstrip(".:").casefold()
            for name, pattern in _HEADINGS:
                if re.fullmatch(pattern, heading):
                    # Some journals put the article type above the title.
                    if row["chunk_index"] == 0 and name == "methods":
                        break
                    section = name
                    found.add(name)
                    if heading == "results and discussion":
                        found.add("discussion")
                    break
        groups = (found & covered.keys()) or {section}
        if section != "references" and any(_LIMITATION_LEAD.match(line.strip()) for line in lines):
            groups.add("limitations")
        status = row.get("claim_extraction_status")
        if status == "completed":
            for group in groups & covered.keys():
                covered[group] += 1
        elif status != "failed" or retry_failed:
            prose = sum(len(line) for line in lines if len(line.split()) >= 8 and any(c.isalpha() for c in line))
            choices.append((row, groups, prose, bool(found & covered.keys())))

    selected = []
    while choices and len(selected) < limit:
        for group in sorted(_ORDER, key=covered.get):
            matches = [item for item in choices if group in item[1]]
            if matches:
                pages = {row["page_number"] for row in selected}
                best = max(matches, key=lambda item: (item[0]["page_number"] not in pages, item[2] >= 200,
                                                     item[3], item[2], -item[0]["chunk_index"]))
                selected.append(best[0])
                choices.remove(best)
                for name in best[1] & covered.keys():
                    covered[name] += 1
                break
        else:
            # For PDFs with sparse headings, take a middle/later body sample before the introduction.
            body = [item for item in choices if item[0]["page_number"] > 1 and item[2] >= 200 and "references" not in item[1]]
            if body:
                positions = [0, rows[-1]["chunk_index"], *(row["chunk_index"] for row in selected)]
                best = max(body, key=lambda item: (min(abs(item[0]["chunk_index"] - pos) for pos in positions),
                                                  item[2], -item[0]["chunk_index"]))
            else:
                best = choices[0]
            selected.append(best[0])
            choices.remove(best)
    return [row["chunk_id"] for row in selected]
