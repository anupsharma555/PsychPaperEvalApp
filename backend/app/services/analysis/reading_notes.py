"""Brief reading aids, separate from the authors' claims and model validation."""
from __future__ import annotations

import re


# Ratios and uncertainty: Cochrane Handbook ch. 6 and CDC Principles of
# Epidemiology lesson 2, section 7. Never infer an absolute risk from an OR.
_MEASURES = (
    (re.compile(r"\b(?i:odds ratios?)\b|\b(?:a?OR)\b(?=\s*[\]=:, ]*\d)"), "Odds ratio (OR)",
     "Odds compare events with non-events. A ratio above 1 means higher odds than in the reference group, "
     "and a ratio below 1 means lower odds."),
    (re.compile(r"\b(?i:confidence intervals?)\b|\bCI\b(?=\s*[\]:, ]*\d)|%\s*CI\b"), "Confidence interval (CI)",
     "The interval shows values compatible with the data under the study’s assumptions. A wider interval means less precision."),
)
_SHORT_FORM = re.compile(r"\(([A-Za-z][A-Za-z0-9-]{1,10})\)")
_WORD = re.compile(r"[A-Za-z]+|\d+")
_STAGE_COUNT = re.compile(
    r"\b(?:among|of)\s+(?:the )?((?:participants|patients|subjects|visitors|those)\s+"
    r"(?:who\s+)?(?:viewed|completed|submitted|responded|entered|engaged|were included|"
    r"(?:were )?randomi[sz]ed|(?:were )?analy[sz]ed)\b[^,;:!?()]{0,78}?)"
    r"\s*\(\s*n\s*=\s*(\d+(?:,\d{3})*)\s*\)", re.I,
)


def add_sample_details(report: dict, sources: list[dict]) -> None:
    """Preserve explicit stage denominators without adding up overlapping groups."""
    methods = next((row for row in report.get("sections", []) if row.get("section") == "methods"), None)
    if not methods or not methods.get("summary"):
        return
    seen = {value.replace(",", "") for value in re.findall(r"\b\d+(?:,\d{3})*\b", methods["summary"])}
    details = []
    for source in sources:
        if source.get("primary_source") != "sample" or source.get("is_untrusted") or not source.get("anchor"):
            continue
        for match in _STAGE_COUNT.finditer(source["statement"]):
            group, count = match.groups()
            numeric = count.replace(",", "")
            if numeric in seen:
                continue
            seen.add(numeric)
            details.append({"group": group[0].upper() + group[1:], "count": count, "anchor": source["anchor"]})
    if details:
        methods["sample_details"] = details[:4]


def _expansions(records: list[dict]) -> dict[str, dict]:
    """Require a literal long form followed by matching initials in main text."""
    found: dict[str, dict] = {}
    ambiguous = set()
    for record in records:
        if (record.get("asset_kind", "main") != "main" or record.get("modality", "text") != "text"
                or record.get("is_untrusted") or not record.get("anchor")):
            continue
        text = " ".join(str(record.get("content") or "").split())
        for match in _SHORT_FORM.finditer(text):
            term = match[1]
            if sum(c.isupper() for c in term) < 2 or term in {"OR", "CI"}:
                continue
            before = text[max(0, match.start() - 100):match.start()].strip()
            tokens = list(_WORD.finditer(before))
            initials = term.replace("-", "").lower()
            if len(tokens) < len(initials):
                continue
            words = tokens[-len(initials):]
            expansion = before[words[0].start():]
            if (not re.fullmatch(r"[A-Za-z0-9 -]{5,85}", expansion)
                    or "".join(word[0][0].lower() for word in words) != initials):
                continue
            if term in found and found[term]["explanation"].casefold() != expansion.casefold():
                ambiguous.add(term)
            found[term] = {"term": term, "explanation": expansion, "anchor": record["anchor"]}
    return {term: row for term, row in found.items() if term not in ambiguous}


def add_reading_notes(report: dict, records: list[dict]) -> None:
    """Explain a term at first use without changing the statistical evidence."""
    expansions = _expansions(records)
    seen = set()
    for row in report.get("sections", []):
        prose = " ".join(str(row.get(field) or "") for field in (
            "summary", "study_purpose", "study_hypothesis", "central_finding"
        ))
        notes = []
        for pattern, term, explanation in _MEASURES:
            if term not in seen and pattern.search(prose):
                notes.append({"term": term, "explanation": explanation})
                seen.add(term)
        for term in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{1,10}\b", prose):
            if term in seen or term not in expansions:
                continue
            seen.add(term)
            note = expansions[term]
            if note["explanation"].casefold() not in prose.casefold() and len(notes) < 3:
                notes.append(note)
        if notes:
            row["key_terms"] = notes
