"""Conservative, review-only question comparisons for research gaps."""

from collections.abc import Sequence
from math import isfinite
import re
import unicodedata


_WORD = re.compile(r"[^\W_]+(?:[-/][^\W_]+)*")
_GLUE = frozenset("""
    a an are as at be been before between by can could did do does during for from had has
    have how in into is it its may of on or the their to under using was were what when
    where whether which with within would and after across among via affect affects effect
    effects change changes effecting influence influences impact impacts test assess
    evaluate examine estimate estimates estimation compare comparison difference differences
    observed measured measurable research study outcome outcomes applied applying vary varies
    influenced increased increase increases increasing decrease decreases decreased
    decreasing reduce reduces reduced reduction improve improves improved
""".split())
_ROLE_CUES = {
    "outcome": r"outcomes?\s*:|effects?\s+on|impact\s+on|associated\s+with|"
               r"(?:affect|influence|alter|change|increase|decrease|reduce|improve)(?:s|d)?",
    "method": r"method(?:ology)?\s*:|(?:measured|estimated|adjusted|assessed)\s+(?:by|using|via)|"
              r"using|via|by\s+applying",
    "population": r"population\s*:|among|cohort\s+of|sample\s+of|participants?\s+with|patients?\s+with",
    "setting": r"(?:setting|geography|location|region)\s*:|in|at|within|across|under",
    "time": r"(?:time\s+period|period|temporal\s+scope)\s*:|during|before|after",
    "comparator": r"versus|vs\.?|relative\s+to|compared\s+(?:with|to)",
}
_ROLE_PATTERN = re.compile(r"\b(?:" + "|".join(
    f"(?P<{role}>{values})" for role, values in _ROLE_CUES.items()
) + r")(?:\s+|$)", re.I)
_CLAUSE_BREAK = re.compile(r"[,.!?;\n]|\b(?:when|whereas|although|then)\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])(?:[<>]=?|[≤≥≈])?\s*[+−-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
                     r"(?:[eE][+−-]?\d+)?(?![\w.]|\.\d)\s*%?")
_UNIT = re.compile(r"(?<=\d)\s*((?:[mµμnpkM]?M|[mµμnpk]?m|[mµμnk]?g|[mµμ]?L|°\s*[CFK]))\b")
_LABEL = re.compile(r"\b(?i:arm|cohort|dataset|group|sample|site|strain)\s+([A-Z][A-Z0-9/-]*)\b")
_SIGNALS = tuple(re.compile(r"\b(?:" + pattern + r")\b", re.I) for pattern in (
    r"not|no|without|neither|never|unable|absen(?:t|ce)",
    r"increase\w*|improv\w*|rais\w*|higher|greater",
    r"decrease\w*|reduc\w*|lower\w*|declin\w*",
    r"caus\w*|causal|attribut\w*",
    r"associat\w*|correlat\w*",
    r"before|prior\s+to|pre-",
    r"after|following|post-",
))


def normalize_question(text: str) -> str:
    """Normalize presentation without dropping internal signs, digits or punctuation."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).rstrip(" .?!")


def _terms(text: str) -> set[str]:
    terms = set()
    for word in _WORD.findall(normalize_question(text)):
        if len(word) <= 1 or word in _GLUE or not any(letter.isalpha() for letter in word):
            continue
        # Common plural forms can differ in paraphrases. Keep identifiers and
        # scientific suffixes untouched where simple singularization is unsafe.
        if len(word) > 3 and word.isalpha() and word.endswith("s") and not word.endswith(("ss", "us", "is", "ics", "ous")):
            word = word[:-1]
        terms.add(word)
    return terms


def _roles(*texts: str) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = {}
    for text in texts:
        matches = list(_ROLE_PATTERN.finditer(text))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            phrase = _CLAUSE_BREAK.split(text[match.end():end], maxsplit=1)[0]
            if terms := _terms(phrase):
                roles.setdefault(match.lastgroup, set()).update(terms)
    return roles


def _numbers(text: str) -> tuple[str, ...]:
    # Avoid expanding arbitrary exponents. Only compare explicit token forms.
    return tuple(re.sub(r"\s+|,", "", item).replace("−", "-").casefold() for item in _NUMBER.findall(text))


def _different_roles(left: dict[str, set[str]], right: dict[str, set[str]]) -> bool:
    return any(left[role] != right[role] for role in left.keys() & right.keys())


def _different_scope(left_scope: Sequence[str], right_scope: Sequence[str]) -> bool:
    if not left_scope or not right_scope:
        return False
    left, right = " ".join(left_scope), " ".join(right_scope)
    left_terms, right_terms = _terms(left), _terms(right)
    left_numbers, right_numbers = set(_numbers(left)), set(_numbers(right))
    return (_different_roles(_roles(*left_scope), _roles(*right_scope))
            or bool(left_numbers and right_numbers and left_numbers != right_numbers)
            or bool(len(left_terms & right_terms) < 2 and left_terms - right_terms and right_terms - left_terms))


def classify_questions(left: str, right: str, similarity: float, *, related_threshold: float,
                       potential_threshold: float, left_scope: Sequence[str] = (),
                       right_scope: Sequence[str] = ()) -> str:
    """Use text and explicit context cues to screen cosine hits for human review."""
    normalized = normalize_question(left)
    same_question = bool(normalized) and normalized == normalize_question(right)
    labeled_units_differ = (_LABEL.findall(left) != _LABEL.findall(right) or _UNIT.findall(left) != _UNIT.findall(right))
    if same_question:
        return "related" if labeled_units_differ or _different_scope(left_scope, right_scope) else "exact_duplicate"
    if not isfinite(similarity) or similarity < related_threshold:
        return "distinct"
    if similarity < potential_threshold or labeled_units_differ or _different_scope(left_scope, right_scope):
        return "related"

    lterms, rterms = _terms(left), _terms(right)
    shared = lterms & rterms
    if len(shared) < 2 or len(shared) / len(lterms | rterms) < 0.6:
        return "related"
    if (_numbers(left) != _numbers(right)
            or any(bool(signal.search(left)) != bool(signal.search(right)) for signal in _SIGNALS)):
        return "related"

    lroles, rroles = _roles(left), _roles(right)
    if _different_roles(lroles, rroles):
        return "related"
    # Substantial wording overlap is supporting information. Require aligned
    # explicit outcomes or the same substantive vocabulary as well.
    same_outcome = lroles.get("outcome") and lroles["outcome"] == rroles.get("outcome")
    if same_outcome or lterms == rterms:
        return "potential_semantic_duplicate"
    return "related"
