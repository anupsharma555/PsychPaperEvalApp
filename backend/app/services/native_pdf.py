"""Read embedded PDF text with Poppler, recovering interleaved columns where possible."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess


_SECTIONS = {
    "introduction": ("introduction", "background", "objective", "objectives", "purpose", "aims", "related work"),
    "methods": ("method", "methods", "material and methods", "materials and methods", "participants", "patients", "subjects", "design",
                "study design", "sample", "data collection", "data source", "statistical analysis",
                "experimental setup", "experiments"),
    "results": ("result", "results", "overall results", "findings", "results and discussion", "results & discussion",
                "sample characteristics"),
    "discussion": ("discussion", "interpretation", "limitations", "implications", "strengths and limitations", "future directions"),
    "conclusion": ("conclusion", "conclusions", "conclusions and relevance", "conclusion and future work"),
}
# Small-cap headings often emerge as "I. I NTRODUCTION".
_HEADINGS = {
    title.replace(" ", ""): (title.capitalize(), role)
    for role, titles in _SECTIONS.items() for title in titles
}
_END = {"references", "bibliography", "acknowledgments", "acknowledgements", "authorandarticleinformation",
        "citationdiversitystatement"}
_NUMBER = re.compile(r"^(?:[IVX]+[.]|[A-Z][.]|[0-9]+(?:[.][0-9]+)*[.]?)\s+(?:\|\s*)?")
_ABSTRACT = re.compile(r"^a\s*b\s*s\s*t\s*r\s*a\s*c\s*t(?:\s*[:.—–-]\s*|\s*$)", re.I)
_LABEL = re.compile(
    r"^(background|objectives?|aims?|purpose|methods?|design|participants|results?|findings|"
    r"discussion|limitations?|conclusions?|interpretation)\s*:\s*", re.I
)
_FOOTER = re.compile(
    r"^(?:arxiv:|doi:|.{0,60}\b(?:19|20)[0-9]{2};\s*\d+:e?\d+|.{0,60}\d+:\d+,\s+[A-Za-z]+ \d{4}$|"
    r".*\| vol\. \d+ .*?\| p\. \d+$|\(page number not for citation purposes\)$|XSL•\s*FO$|RenderX$)", re.I
)
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})


def _interleaved(page: str) -> bool:
    # Alternating single lines, author details inside the abstract, or a conclusion
    # ending mid-sentence at the back matter indicate a broken column transition.
    if len(re.findall(r"(?m)^.{40,}\n\n(?=.{40,}$)", page)) >= 8:
        return True
    # A rotated table alongside prose can insert columns of values between
    # sentences. A single table sandwiched between paragraphs is normal.
    cells = prose = switches = 0
    for line in page.splitlines():
        if re.fullmatch(r"[+−-]?\d*\.?\d+%?(?:\s*\([\d.%–−-]+\))?", line.strip()):
            cells = 1 if prose else cells + 1
            prose = 0
        elif cells and len(re.findall(r"[A-Za-z]{2,}", line)) >= 5:
            prose += 1
            if prose == 2 and cells >= 2:
                cells = 0
                switches += 1
                if switches >= 4:
                    return True
    if re.search(r"(?ims)^abstract[ \t]*\n.{0,1600}^(?:correspondence|e-?mail:|funding information)", page):
        return True
    if re.search(r"(?ims)^results[ \t]*\n.{0,2000}^ethical considerations\s*$", page):
        return True
    end = re.search(r"(?ims)^conclusions?[ \t]*\n(.{1,450}?)\n(?:acknowledgements?|acknowledgments?|references)\s*$", page)
    return bool(end and not end[1].rstrip().endswith((".", "?", "!")))


def _restore_order(page: str, raw: str) -> str:
    if not raw.strip() or _interleaved(raw):
        return page
    # Content-stream order can lose spaces. Recover them only on exact character matches.
    spaced = {"".join(line.split()): line for line in page.splitlines() if " " in line}
    ordered = "\n".join(spaced.get("".join(line.split()), line) for line in raw.splitlines())
    return re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", ordered)


def _pages(text: str) -> list[list[str]]:
    pages = [[" ".join(line.split()) for line in raw.strip().splitlines()]
             for raw in text.translate(_LIGATURES).split("\f")]
    # Poppler may put a running header between columns. Identify repeated lines
    # at page edges first, then remove those exact lines wherever they landed.
    edges = Counter(line for page in pages for line in set(page[:4] + page[-9:]) if line)
    byline = re.compile(r"(?:[A-Z &-]{8,} )?[\w'’-]+ et al\.?")
    repeated = {
        line for line, count in edges.items() if count >= 2 and (
            byline.fullmatch(line) or re.fullmatch(r"https?://\S+", line) or
            (re.fullmatch(r"[A-Z &-]{13,}", line) and line.replace(" ", "").lower() not in _HEADINGS.keys() | _END)
        )
    }
    for page in pages:
        for i, line in enumerate(page):
            edge = i < 4 or i >= len(page) - 4
            if line in repeated or (edge and (byline.fullmatch(line) or
                    re.fullmatch(r"\|?\s*\d+ of \d+(?:\s*\|)?(?: .*et al\.?)?", line, re.I))):
                page[i] = ""
    return pages


def _article_title(page: list[str]) -> str | None:
    """Require a clear boundary before a list of authors with affiliation numbers."""
    lines = [line for line in page[:24] if line]
    markers = {"originalpaper", "originalarticle", "researcharticle", "reviewarticle", "originalresearch"}
    start = next((i + 1 for i, line in enumerate(lines[:8]) if line.lower().replace(" ", "") in markers), 0)
    for i in range(start + 1, min(start + 7, len(lines))):
        if not re.match(r"^[A-Z][^\d,;|]{1,45}\d+(?:[,;|]|$)", lines[i]):
            continue
        if not (re.search(r"[,;|].* [A-Z][\w'’-]*\d", lines[i]) or
                (i + 1 < len(lines) and lines[i + 1].startswith("| "))):
            continue
        title = " ".join(lines[start:i])
        if 20 <= len(title) <= 400 and not re.search(r"(?i)https?://|doi:|arxiv:|@|\babstract\b|\|", title):
            return title
    return None


def _blocks(text: str) -> list[dict]:
    rows = []
    title, role = "body", "unknown"
    abstract = False
    lines = []
    size = 0
    first_page = 1

    def flush():
        nonlocal size
        if not lines:
            return
        index = len(rows)
        section = "abstract" if abstract else title
        anchor = "abstract" if abstract and index == 0 else (
            f"abstract:{index}" if abstract else f"section:{title}:{index}"
        )
        rows.append({
            "anchor": anchor, "text": " ".join(lines),
            "meta": json.dumps({
                "section": section, "section_raw_title": title, "section_norm": role,
                "section_path": f"{section}/{index}", "paragraph_index": index,
                "source": "pdftotext", "page": first_page,
            }),
        })
        lines.clear()
        size = 0

    in_back_matter = False
    pages = _pages(text)
    paper_title = _article_title(pages[0])
    for page, page_lines in enumerate(pages, 1):
        if in_back_matter:
            if not re.match(r"^(?:Appendix\b|[A-Z]\s*\n\s*\n[A-Z][a-z])", "\n".join(page_lines).strip()):
                continue
            title, role, abstract = "Appendix", "unknown", False
            in_back_matter = False
        # Skip author/affiliation front matter only when an abstract start is explicit.
        if page == 1 or (page == 2 and role == "unknown" and not abstract):
            for i, line in enumerate(page_lines[:120]):
                if _ABSTRACT.match(line) or re.match(r"^(?:objectives?|background|purpose|aims?):", line, re.I):
                    # Some repositories attach a separate permissions cover sheet.
                    rows.clear()
                    lines.clear()
                    size = 0
                    page_lines = page_lines[i:]
                    break
        for i, line in enumerate(page_lines):
            if not line:
                # Multi-column abstracts may have article prose between labelled blocks.
                if abstract and title != "abstract" and lines and lines[-1].endswith("."):
                    flush()
                    title, role, abstract = "Introduction", "introduction", False
                elif size >= 600 and not abstract and lines[-1].endswith((".", "?", "!")):
                    flush()
                continue
            if abstract and line.startswith("©"):
                flush()
                title, role, abstract = "Introduction", "introduction", False
                continue
            if _FOOTER.match(line) or (i == 0 and re.fullmatch(r"\d+|.+ ET AL[.]", line)):
                continue
            if line.isdigit() and i + 2 < len(page_lines) and not page_lines[i+1]:
                if page_lines[i + 2].lower().replace(" ", "") in _HEADINGS:
                    continue
            heading = _NUMBER.sub("", line).lower().replace(" ", "").rstrip(":")
            if heading in _END:
                flush()
                in_back_matter = True
                break
            start = _ABSTRACT.match(line)
            label = _LABEL.match(line) if page <= 2 and len(rows) < 7 else None
            if start:
                flush()
                title, role, abstract = "abstract", "introduction", True
                line = line[start.end():]
                if not line:
                    continue
            elif label:
                flush()
                title = label[1]
                role = _HEADINGS.get(title.lower(), ("", "methods"))[1]
                abstract = True
            elif heading in _HEADINGS:
                flush()
                title, role = _HEADINGS[heading]
                abstract = False
                continue
            elif re.match(r"^(?:trial registration|international registered report identifier\b.*?):", line, re.I):
                flush()
                title, role, abstract = "Registration", "unknown", False
            elif heading == "keywords" or re.match(r"^(?:keywords?|index terms)\s*[:—–-]", line, re.I):
                flush()
                title, role, abstract = "Keywords", "introduction", False
            elif box := re.match(r"^(Box \d+) [A-Z]", line):
                flush()
                title, role, abstract = box[1], "unknown", False
            elif re.fullmatch(r"\d{1,2}(?:\.\d+)*(?:\.|\s+\|) [A-Z][^.:;]{3,80}", line) and (
                " | " in line or (i + 1 < len(page_lines) and re.match("[A-Z]", page_lines[i + 1]))
            ):
                flush()
                title, abstract = _NUMBER.sub("", line), False
                if not re.match(r"\d+\.\d", line):
                    role = "unknown"
                # Preserve the line in case this is a numbered aim or a wrapping subtitle.
            elif re.match(r"^(?:[A-Z]|[IVX]+)[.] [A-Z][a-zA-Z -]{1,74}$", line):
                flush()
                title, abstract = _NUMBER.sub("", line), False
                if re.search(r"\b(?:dataset|participants|subjects|methods)\b", title, re.I):
                    role = "methods"
            elif abstract and not lines and (line.isalpha() or line.isdigit()):
                continue
            if (size >= 2000 and lines[-1].endswith((".", "?", "!"))) or size + len(line) > 3000:
                flush()
            if not lines:
                first_page = page
            lines.append(line)
            size += len(line) + 1
    flush()
    if rows and paper_title:
        rows[0]["meta"] = json.dumps({**json.loads(rows[0]["meta"]), "paper_title": paper_title})
    return rows


def native_text_blocks(path: Path) -> list[dict]:
    executable = shutil.which("pdftotext") or shutil.which("pdftotext", path="/opt/homebrew/bin:/usr/local/bin")
    if not executable:
        raise RuntimeError("PDF text extraction requires pdftotext. Install Poppler and try again.")
    try:
        def extract(*options: str):
            result = subprocess.run(
                [executable, "-enc", "UTF-8", *options, str(path.resolve()), "-"],
                capture_output=True, check=True, timeout=60,
            )
            return result.stdout.decode("utf-8").split("\f")

        pages = extract()
        affected = [i for i, page in enumerate(pages) if _interleaved(page)]
        if affected:
            raw = extract("-raw")
            if len(raw) == len(pages):
                for i in affected:
                    pages[i] = _restore_order(pages[i], raw[i])
        return _blocks("\f".join(pages))
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise RuntimeError("pdftotext could not read this PDF. Check for encryption or damage.") from exc
