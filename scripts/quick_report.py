"""Submit one paper to the local PaperEval app and open its progress view."""
from __future__ import annotations

import argparse
import ipaddress
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import unquote, urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
WEB_INDEX = ROOT / "desktop_ui/dist/index.html"
BASE = "http://127.0.0.1:8000"
DOI = re.compile(r"10\.[0-9]{4,9}/[^\s?#]+")
ARXIV = re.compile(r"(?:[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{4,5}|[a-z][a-z.-]*/[0-9]{7})(?:v[1-9][0-9]*)?", re.I)
USAGE = "Provide one article URL, DOI, arXiv ID or local PDF."
UNCERTAIN = "Submission unconfirmed. Check Active Work before retrying."


class QuickError(Exception):
    """Safe for an Alfred notification."""


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise QuickError(USAGE)


def parse_source(value: str) -> Path | dict:
    value = value.strip()
    if not value or re.search(r"[\x00-\x1f\x7f]", value):
        raise QuickError(USAGE)
    doi = re.sub(r"^doi:\s*", "", value, flags=re.I)
    arxiv = re.sub(r"^arxiv:\s*", "", value, flags=re.I)
    if DOI.fullmatch(doi):
        return {"url": f"https://doi.org/{doi}", "doi": doi}
    if ARXIV.fullmatch(arxiv):
        return {"url": f"https://arxiv.org/pdf/{arxiv}", "doi": None}

    url = urlsplit(value)
    if url.scheme in {"http", "https"}:
        host = (url.hostname or "").rstrip(".")
        if (url.username is not None or not host or url.port == 0 or "\\" in value
                or re.search(r"\s", value) or host == "localhost" or host.endswith(".localhost")):
            raise QuickError(USAGE)
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if not re.fullmatch(r"(?:[a-z0-9][a-z0-9-]*\.)+[a-z][a-z0-9-]*", host.encode("idna").decode()):
                raise QuickError(USAGE)
        else:
            if not address.is_global:
                raise QuickError(USAGE)
        if host in {"doi.org", "dx.doi.org"}:
            doi = unquote(url.path.lstrip("/"))
            if not DOI.fullmatch(doi):
                raise QuickError(USAGE)
            return {"url": f"https://doi.org/{doi}", "doi": doi}
        if host in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            match = re.fullmatch(r"/(?:abs|pdf|html)/(.+?)(?:\.pdf)?/?", url.path)
            if not match or not ARXIV.fullmatch(match[1]):
                raise QuickError(USAGE)
            value = f"https://arxiv.org/pdf/{match[1]}"
        if not url.path.strip("/") and not url.query:
            raise QuickError(USAGE)
        return {"url": value, "doi": None}

    if url.scheme == "file" and url.netloc.lower() in {"", "localhost"} and not url.query and not url.fragment:
        value = unquote(url.path)
        if not value.startswith("/"):
            raise QuickError(USAGE)
    elif url.scheme:
        raise QuickError(USAGE)
    path = Path(value).expanduser()
    if path.suffix.lower() != ".pdf" or not path.is_file():
        raise QuickError(USAGE)
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise QuickError("Choose a readable PDF file.")
    return path


def open_mac(*args: str) -> bool:
    try:
        return subprocess.run(
            ["/usr/bin/open", *args], timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def start_backend(*, allow_openai: bool) -> None:
    """Launch the ordinary API supervisor, independent of Alfred and the desktop."""
    if not WEB_INDEX.is_file():
        raise QuickError("Build the PaperEval web interface before submitting.")
    # Keep spending limits and the shared ledger, never inherited credentials
    # or a custom endpoint. The supervisor chooses the provider explicitly.
    env = {
        k: v for k, v in os.environ.items()
        if "OPENAI" not in k.upper()
        or k.upper().startswith(("OPENAI_MAX_", "OPENAI_COST_FALLBACK_"))
        or k.upper() in {"OPENAI_USAGE_LOG_PATH", "OPENAI_ESTIMATED_IMAGE_INPUT_TOKENS"}
    }
    env.update(PARSER_ENGINE="native", PAPER_EVAL_MANAGE_GROBID="false",
               REPORT_RETENTION_ENABLED="false")
    env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + env.get("PATH", os.defpath)
    log = ROOT / ".run/alfred.log"
    log.parent.mkdir(exist_ok=True)
    try:
        subprocess.Popen(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/run_app.py"),
             "--api-only", "--backend-port", "8000", "--llm-provider", "auto" if allow_openai else "local",
             "--log-file", str(log)],
            cwd=ROOT, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        raise QuickError("Could not start the PaperEval background service.") from None


def ready_provider(client: httpx.Client, *, allow_openai: bool) -> str:
    deadline = time.monotonic() + 180
    started = False
    while time.monotonic() < deadline:
        try:
            response = client.get("/api/status", timeout=5)
        except httpx.TransportError:
            response = None
        if response is not None and response.status_code != 503:
            try:
                status = response.json() if response.status_code == 200 else None
            except ValueError:
                status = None
            build = status.get("runtime_build") if isinstance(status, dict) else None
            if not isinstance(build, dict) or build.get("source_root") != str(ROOT):
                raise QuickError("Cannot verify the local PaperEval service on port 8000.")
            if status.get("backend_ready") is True:
                provider = status.get("provider")
                processing = status.get("processing")
                if provider not in ("local", "openai") or status.get("provider_ready") is not True:
                    raise QuickError("The analysis provider is unavailable. Check PaperEval.")
                if provider == "openai" and not allow_openai:
                    raise QuickError("PaperEval uses OpenAI. Start local mode or opt in with --allow-openai.")
                if (not isinstance(processing, dict) or processing.get("running") is not True
                        or processing.get("paused") is not False):
                    raise QuickError("Processing is stopped or paused. Resume it in PaperEval.")
                return provider
        if not started and response is None:
            start_backend(allow_openai=allow_openai)
            started = True
        time.sleep(0.5)
    raise QuickError("PaperEval did not become ready. Check .run/alfred.log.")


def submit(client: httpx.Client, source: Path | dict, provider: str) -> int:
    headers = {"X-PaperEval-Provider": "openai"} if provider == "openai" else {}
    # A timeout does not prove the job was rejected. Never replay a POST.
    if isinstance(source, Path):
        with source.open("rb") as stream:
            # The file can change while the app starts.
            if stream.read(5) != b"%PDF-":
                raise QuickError("Choose a readable PDF file.")
            stream.seek(0)
            response = client.post(
                "/api/documents/upload", headers=headers,
                files={"main_file": (source.name, stream, "application/pdf")},
            )
    else:
        response = client.post(
            "/api/documents/from-url", headers=headers, json={**source, "fetch_supplements": True},
        )
    if response.status_code == 409:
        raise QuickError("Provider changed. Verify the active provider in PaperEval.")
    if response.is_client_error:
        raise QuickError("PaperEval rejected the source. Check the input or submit a PDF.")
    if not response.is_success:
        raise QuickError(UNCERTAIN)
    try:
        result = response.json()
    except ValueError:
        raise QuickError(UNCERTAIN) from None
    job_id = result.get("job_id") if isinstance(result, dict) else None
    if type(job_id) is not int or job_id < 1:
        raise QuickError(UNCERTAIN)
    return job_id


def main(argv: list[str] | None = None) -> int:
    parser = Parser(description="Submit one paper for local analysis by default.",
                    allow_abbrev=False)
    parser.add_argument("--allow-openai", action="store_true",
                        help="Allow sharing excerpts and images with OpenAI for paid analysis when configured.")
    parser.add_argument("--dry-run", action="store_true", help="Validate input without launching or submitting.")
    parser.add_argument("source")
    try:
        args = parser.parse_args(argv)
        source = parse_source(args.source)
        if args.dry_run:
            print("Valid PDF input." if isinstance(source, Path) else "Valid article input.")
            return 0
        with httpx.Client(base_url=BASE, trust_env=False, follow_redirects=False, timeout=180) as client:
            provider = ready_provider(client, allow_openai=args.allow_openai)
            job_id = submit(client, source, provider)
    except QuickError as exc:
        print(str(exc))
        return 1
    except httpx.HTTPError:
        print(UNCERTAIN)
        return 1
    except (OSError, ValueError, RuntimeError):
        print(USAGE)
        return 1
    label = "OpenAI" if provider == "openai" else "local"
    opened = open_mac(f"{BASE}/web/?job_id={job_id}&view=detail")
    print(f"Job {job_id} submitted ({label})." + ("" if opened else " Open Active Work in PaperEval."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
