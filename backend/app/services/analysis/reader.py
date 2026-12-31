"""Reader-facing selections. Keep underlying packets and source images intact."""
from __future__ import annotations

import re


_EXTRACTION_DEBRIS = re.compile(
    r"^(?:index\s+terms|key\s*words)\b|(?:^|:\s*)table row reports\b"
    r"|(?:^|\s)extracted table\b.{0,70}\bcontent reports\b"
    r"|\b(?:columns|rows)\s*:.{1,120};.{1,120};|(?:^|\s)[A-Z]\s+PPENDIX\b"
    r"|\b(?:Fig(?:ure)?\.?\s*)?\d+\s+shows an overview\b"
    r"|\b(?:is defined by|we maximi[sz]e|we minimi[sz]e|maps the nodes)\b.{0,180}[=∈Σ∑→]"
    r"|(?:[Σ∑∈→∆].{0,90}){2}|[^\s]{1,25}[.]{3,}$"
    r"|^(?-i:[A-Z\d][A-Z\d \-–&/]{6,})\s+\d+\)\s+[A-Z]",
    re.I,
)
_NOT_AN_OUTCOME = re.compile(
    r"\b(?:higher (?:\w+[- ])?level representations?|is defined (?:as|by)|"
    r"series (?:of|associated with) .{0,60}time points?|sampling (?:interval|frequency))\b",
    re.I,
)


def reader_artifact(value: str, section: str = "") -> bool:
    text = " ".join(str(value or "").split())
    return bool(_EXTRACTION_DEBRIS.search(text) or (section == "results" and _NOT_AN_OUTCOME.search(text)))


def key_findings(report: dict) -> list[str]:
    """Prefer the accepted Results paragraph to the first few extraction records.

    Keep comparisons, attribution and their caveats together. Do not graft
    references from other evidence rows onto a synthesized statement.
    """
    executive = report.get("executive_report")
    if isinstance(executive, dict) and isinstance(executive.get("sections"), list):
        for row in executive["sections"]:
            if not isinstance(row, dict) or row.get("section") != "results":
                continue
            for field in ("summary", "central_finding"):
                value = row.get(field)
                if isinstance(value, str) and value.strip() and not reader_artifact(value, "results"):
                    return [value.strip()]
    existing = report.get("key_findings")
    if not isinstance(existing, list):
        return []
    return [line for line in existing if isinstance(line, str) and line.strip() and not reader_artifact(line)]
