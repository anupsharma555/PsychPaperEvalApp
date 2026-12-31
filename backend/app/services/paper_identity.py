"""Best-effort bibliographic fields from local PDF front matter and metadata."""
from __future__ import annotations

from datetime import date
from html import unescape
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from app.services.author_utils import sanitize_author_list


_DOI = r"10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+"
_ARXIV = re.compile(r"(?im)^arxiv:[ \t]*(\d{4}\.\d{4,5}(?:v\d+)?)[ \t]*(?:\[[^]\n]+\])?[ \t]*([^\n]*)")
_RXIV = re.compile(r"(?im)^(bioRxiv|medRxiv)\s+preprint\b([^\n]*)")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_AFFILIATION = re.compile(
    r"\b(?:department|university|hospital|institute|school|college|research|laboratory|center|"
    r"centre|society|association|corporation|alliance|press|publisher|publications|editorial|office|"
    r"administrator|anonymous|user|author|team|group|correspondence|email)\b", re.I
)
_DEGREE = re.compile(r"(?i),\s*(?:Ph\.?D|M\.?D|[BM]\.?(?:A|S|Sc|S\.?E|SW)|MPH|DPhil)\.?(?=\s*[,;]|$)")
_SYMBOLS = "*†‡♠♣♥♦∗✩?"


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", unescape(text)).split())


def _read(path: Path, program: str, *options: str) -> str:
    executable = shutil.which(program) or shutil.which(program, path="/opt/homebrew/bin:/usr/local/bin")
    if not executable:
        return ""
    try:
        result = subprocess.run(
            [executable, *options, str(path.resolve()), *(["-"] if program == "pdftotext" else [])],
            capture_output=True, check=True, timeout=5,
        )
        return result.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""


def _metadata(info: str, xmp: str) -> dict[str, list[str]]:
    fields = {k.lower(): [_clean(v)] for k, v in re.findall(r"(?m)^(Title|Author):[ \t]*(.+)$", info)}
    if not xmp or len(xmp) > 1_000_000 or "<!DOCTYPE" in xmp or "<!ENTITY" in xmp:
        return fields
    try:
        root = ET.fromstring(xmp)
    except (ET.ParseError, ValueError):
        return fields
    for node in root.iter():
        ns, _, key = node.tag.rpartition("}")
        if ns == "{http://purl.org/dc/elements/1.1/" and key in {"title", "creator", "date", "identifier"}:
            key = "author" if key == "creator" else key
        elif "prismstandard.org" not in ns or key not in {"publicationName", "doi", "publicationDate"}:
            continue
        values = [_clean(text) for text in node.itertext() if text.strip()]
        if values:
            fields[key] = values
    return fields


def _date(text: str) -> str:
    numeric = re.match(r"((?:19|20)\d\d)(?:-(\d\d)-(\d\d))?", text)
    if numeric and not numeric[2]:
        return numeric[1]
    if numeric:
        year, month, day = map(int, numeric.groups())
    else:
        match = re.search(r"\b(?:(\d{1,2}) ([A-Za-z]+)|([A-Za-z]+) (\d{1,2})),? ((?:19|20)\d\d)\b", text)
        if not match:
            return ""
        month_name = (match[2] or match[3])[:3].lower()
        if month_name not in _MONTHS:
            return ""
        year, month, day = int(match[5]), _MONTHS.index(month_name) + 1, int(match[1] or match[4])
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return ""


def _authors(text: str) -> list[str]:
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    text = re.sub(r" [a-z](?=,\d|,[∗*])", "", text)
    text = re.sub(r"\d+(?:,\d+)*", "", text)
    text = _DEGREE.sub("", text)
    parts = re.split(r"[,;|]|\band\b", text)
    names = []
    for part in parts:
        name = part.strip(" " + _SYMBOLS)
        if not name or _AFFILIATION.search(name) or not name[0].isupper():
            continue
        if any(word.islower() and word not in {"de", "da", "del", "du", "van", "von", "der", "la", "di"}
               for word in name.split()):
            continue
        if all(c.isalpha() or c in " .-’'" for c in name):
            names.append(name)
    return sanitize_author_list(names)[0]


def _byline(front: str) -> tuple[str, list[str]]:
    lines = [_clean(line) for line in front.splitlines()[:36]]
    start = next((i + 1 for i, line in enumerate(lines[:12]) if "journal homepage:" in line or
                  re.search(r"www\.\S+/locate/", line)), 0)
    for i, line in enumerate(lines):
        if i < start:
            continue
        if re.match(r"(?i)^(?:abstract\b|objectives?:|introduction\b)", line):
            break
        if not line or i == start or not _authors(line):
            continue
        symbol = line.endswith(tuple(_SYMBOLS))
        solo = i + 1 < len(lines) and _AFFILIATION.search(lines[i + 1])
        if not symbol and not solo and not re.search(r"[,;|]", line):
            continue
        names = [line]
        for more in lines[i + 1:i + 12]:
            if not more or more.isdigit() or "@" in more or _ARXIV.match(more):
                break
            if _AFFILIATION.search(more):
                # A consortium may wrap onto a second line. Do not treat its
                # leading words as a person's name.
                if " and " in names[-1] and re.search(r"(?i)\b(?:alliance|consortium|group|team)$", more):
                    names[-1] = names[-1].rsplit(" and ", 1)[0]
                break
            if not (names[-1].endswith((",", ";", " and")) or ";" in names[-1] or
                    (symbol and more.endswith(tuple(_SYMBOLS)))):
                break
            names.append(more)
        authors = _authors((", " if symbol else " ").join(names))
        if len(authors) < 2 and not solo:
            continue
        title = []
        for prior in reversed(lines[start:i]):
            if not prior and title:
                break
            if not prior or _ARXIV.match(prior) or prior.startswith("WARNING:"):
                continue
            if (re.match(r"(?i)^(?:doi:|published:|https?://|received:|arxiv:|(?:bio|med)rxiv preprint)", prior) or
                    prior.isdigit() or (prior.isupper() and len(prior) > 5) or
                    prior.lower() in {"original paper", "original article", "research article", "open access"}):
                break
            title.insert(0, prior)
        if title:
            return " ".join(title).rstrip(" " + _SYMBOLS.removesuffix("?")), authors
    return "", []


def _identity(text: str, fields: dict[str, list[str]]) -> dict:
    def field(key: str) -> str:
        return fields.get(key, [""])[0]

    pages = text.split("\f")
    front = pages[0]
    if re.search(r"(?i)hereby grants permission", front) and len(pages) > 1:
        front = pages[1]
    front = re.split(r"(?im)^(?:references|bibliography)\s*$", front, maxsplit=1)[0]
    title, authors = _byline(front)
    embedded = field("title")
    # PDF properties frequently name the word processor user or the template.
    if len(embedded.split()) >= 4 and (not title or embedded[:20].casefold() == title[:20].casefold()):
        title = embedded
    if not 15 <= len(title) <= 500 or re.search(
        r"(?i)https?://|www\.|@|\.docx?$|\.pdf$|doi:|[\ue000-\uf8ff]|^(?:microsoft word|untitled|template)\b", title
    ):
        title = ""
    creators = _authors("; ".join(fields.get("author", [])))
    if len(creators) > len(authors) and (len(creators) > 1 or (creators and creators[0] in _clean(front))):
        authors = creators
    out = {"title": title, "authors": authors, "journal": field("publicationName"),
           "date": _date(field("publicationDate") or field("date"))}
    arxiv = _ARXIV.search(front[:1800])
    rxiv = _RXIV.search(front[:1800])
    if arxiv:
        out.update(preprint_server="arXiv", arxiv_id=arxiv[1], date=_date(arxiv[2]) or out["date"])
    elif rxiv:
        out.update(preprint_server="medRxiv" if rxiv[1].lower() == "medrxiv" else "bioRxiv",
                   date=_date(rxiv[2]) or out["date"])
    else:
        journal = re.search(
            r"(?m)^(?:[\w-]+ et al\., )?\(?([A-Z][A-Za-z .&-]{2,74}?) ((?:19|20)\d{2})\s*(?:;\s*\d+|\| vol\. \d+|Vol\. \d+)", front
        )
        if not journal:
            journal = re.search(r"(?m)^(?:[\w-]+ et al\. )?([A-Z][A-Za-z ,.&-]{2,74}?)(?: \d+)?\s+\((20\d\d)\) \d+", front[:220])
        if journal:
            out["journal"] = out["journal"] or journal[1].rstrip(".")
            out["date"] = out["date"] or journal[2]
        published = re.search(r"(?im)^published(?: online)?:?\s+([^\n]+)", front)
        if published:
            out["date"] = _date(published[1]) or out["date"]
            footer = re.search(r"(?m)^([A-Z][A-Za-z &.-]+) \| www\.", front)
            if footer:
                out["journal"] = out["journal"] or footer[1]

    doi = re.fullmatch(rf"(?i)(?:https?://doi.org/|doi:\s*)?({_DOI})", field("doi") or field("identifier"))
    if not doi:
        # Journal citations may follow a structured abstract spilling onto page two.
        citation = front
        if out["journal"] and len(pages) > 1:
            citation += "\n" + "\n".join(line for line in pages[1][:3500].splitlines() if out["journal"] in line)
        doi = re.search(
            rf"(?im)^(?:[^\n]{{0,95}}(?:\d{{4}};|preprint)[^\n]{{0,70}})?"
            rf"(?:doi:\s*|https?://doi.org/)(?:https?://doi.org/)?({_DOI})", citation
        )
    if doi:
        value = doi[1].rstrip(".,;")
        out["doi"] = value.removesuffix(")") if value.count(")") > value.count("(") else value
    out = {key: value for key, value in out.items() if value}
    if out:
        out["metadata_source"] = "native_pdf"
    return out


def extract_paper_identity(pdf_path: Path) -> dict:
    """Return locally supported citation fields, omitting unknowns and PDF creation dates."""
    if not pdf_path.is_file():
        return {}
    text = _read(pdf_path, "pdftotext", "-f", "1", "-l", "2", "-enc", "UTF-8")
    return _identity(text, _metadata(_read(pdf_path, "pdfinfo"), _read(pdf_path, "pdfinfo", "-meta")))
