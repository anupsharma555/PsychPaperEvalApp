from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import plistlib
import shlex
from types import SimpleNamespace

import httpx
import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("quick_report", ROOT / "scripts" / "quick_report.py")
assert spec and spec.loader
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
builder_spec = importlib.util.spec_from_file_location("alfred", ROOT / "scripts" / "build_alfred_workflow.py")
assert builder_spec and builder_spec.loader
builder = importlib.util.module_from_spec(builder_spec)
builder_spec.loader.exec_module(builder)


@pytest.fixture
def app(monkeypatch):
    state = SimpleNamespace(
        requests=[], launches=[], offline=False, response={"job_id": 7}, code=200,
        status={"runtime_build": {"source_root": str(ROOT)}, "backend_ready": True,
                "provider": "openai", "provider_ready": True,
                "processing": {"running": True, "paused": False}},
    )

    def handle(request):
        state.requests.append(request)
        assert request.url.host == "127.0.0.1" and request.url.port == 8000
        assert "Authorization" not in request.headers
        if request.method == "GET":
            assert request.url.path == "/api/status"
            if state.offline:
                state.offline = False
                raise httpx.ConnectError("unavailable")
            return httpx.Response(200, json=state.status)
        if state.response is None:
            raise httpx.ReadTimeout("do not expose this")
        return httpx.Response(state.code, json=state.response, headers={"Location": "https://example.invalid/"})

    client = httpx.Client

    def mock_client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return client(**kwargs, transport=httpx.MockTransport(handle))

    def mock_open(args, **kwargs):
        if "--api-only" in args:
            state.backend_env = kwargs["env"]
            assert kwargs["start_new_session"] is True
            assert kwargs["env"]["PAPER_EVAL_MANAGE_GROBID"] == "false"
            assert kwargs["env"]["PARSER_ENGINE"] == "native"
            assert kwargs["env"]["REPORT_RETENTION_ENABLED"] == "false"
        state.launches.append(args)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.httpx, "Client", mock_client)
    monkeypatch.setattr(cli.subprocess, "run", mock_open)
    monkeypatch.setattr(cli.subprocess, "Popen", mock_open)
    monkeypatch.setattr(cli, "WEB_INDEX", Path(__file__))
    clock = iter(range(0, 1000, 30))
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    return state


@pytest.mark.parametrize(("value", "url"), [
    ("doi:10.1234/example", "https://doi.org/10.1234/example"),
    ("https://doi.org/10.1234/example", "https://doi.org/10.1234/example"),
    ("https://example.invalid/paper?x=1", "https://example.invalid/paper?x=1"),
    ("arXiv:2401.00012v2", "https://arxiv.org/pdf/2401.00012v2"),
    ("https://arxiv.org/abs/2401.00012", "https://arxiv.org/pdf/2401.00012"),
    ("https://arxiv.org/pdf/hep-th/9901001.pdf", "https://arxiv.org/pdf/hep-th/9901001"),
])
def test_hosted_url_submission(app, capsys, value, url):
    assert cli.main(["--allow-openai", "--", value]) == 0
    status, post = app.requests
    assert status.method == "GET" and post.method == "POST"
    assert post.url.path == "/api/documents/from-url"
    assert post.headers["X-PaperEval-Provider"] == "openai"
    assert json.loads(post.content) == {
        "url": url, "doi": "10.1234/example" if "doi.org" in url else None, "fetch_supplements": True,
    }
    assert app.launches == [["/usr/bin/open", "http://127.0.0.1:8000/web/?job_id=7&view=detail"]]
    assert capsys.readouterr().out.strip() == "Job 7 submitted (OpenAI)."


@pytest.mark.parametrize("as_uri", [True, False])
def test_upload_starts_app_once_then_uses_local_provider(app, tmp_path, as_uri):
    path = tmp_path / "With spaces & symbols.PDF"
    path.write_bytes(b"%PDF-1.5\nsynthetic")
    source = path.as_uri() if as_uri else str(path)
    assert cli.main(["--dry-run", source]) == 0
    assert not app.launches and not app.requests
    app.offline = True
    app.status["provider"] = "local"
    assert cli.main([source]) == 0
    assert app.launches[0][:3] == [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/run_app.py"), "--api-only"]
    assert app.launches[0][app.launches[0].index("--llm-provider") + 1] == "local"
    assert len(app.launches) == 2
    assert [r.method for r in app.requests] == ["GET", "GET", "POST"]
    post = app.requests[-1]
    assert post.url.path == "/api/documents/upload"
    assert "X-PaperEval-Provider" not in post.headers
    assert b'name="main_file"' in post.content and path.read_bytes() in post.content


@pytest.mark.parametrize("upload", [True, False])
def test_no_implicit_hosted_consent_for_existing_service(app, capsys, tmp_path, upload):
    path = tmp_path / "example.pdf"
    path.write_bytes(b"%PDF-1.5\nsynthetic")
    assert cli.main(["--", str(path) if upload else "10.1234/example"]) == 1
    assert [request.method for request in app.requests] == ["GET"]
    assert not app.launches
    assert "--allow-openai" in capsys.readouterr().out


@pytest.mark.parametrize("provider", ["local", "openai"])
def test_opt_in_preserves_limits_without_forwarding_secrets_or_endpoints(app, monkeypatch, provider):
    limits = {
        "OPENAI_MAX_COST_PER_MONTH_USD": "1.50", "OPENAI_MAX_CALLS_PER_RUN": "3",
        "OPENAI_USAGE_LOG_PATH": "shared.jsonl", "OPENAI_ESTIMATED_IMAGE_INPUT_TOKENS": "4000",
    }
    blocked = {
        "OPENAI_BASE_URL": "https://example.invalid", "OPENAI_API_KEY": "mock",
        "PSYCHPAPER_OPENAI_API_KEY": "mock", "OPENAI_USAGE_GUARDRAILS_ENABLED": "false",
    }
    for key, value in {**limits, **blocked}.items():
        monkeypatch.setenv(key, value)
    app.offline = True
    app.status["provider"] = provider
    assert cli.main(["--allow-openai", "10.1234/example"]) == 0
    launch = app.launches[0]
    assert launch[launch.index("--llm-provider") + 1] == "auto"
    assert all(app.backend_env.get(k) == v for k, v in limits.items())
    assert not blocked.keys() & app.backend_env.keys()
    assert app.requests[-1].headers.get("X-PaperEval-Provider", "local") == provider


@pytest.mark.parametrize("opt_in", [False, True])
def test_alfred_consent_is_visible_and_bound_to_generated_command(tmp_path, opt_in):
    root = tmp_path / "a path with spaces"
    workflow = builder.workflow(root, allow_openai=True) if opt_in else builder.workflow(root)
    workflow = plistlib.loads(plistlib.dumps(workflow))
    nodes = {node["type"].split(".")[-1]: node["config"] for node in workflow["objects"]}
    label = "OpenAI" if opt_in else "local only"
    assert all(label in value for value in (workflow["name"], nodes["keyword"]["text"], nodes["action"]["name"]))
    assert ("shares excerpts and images with openai" in nodes["keyword"]["subtext"].lower()) == opt_in
    directory, command = nodes["script"]["script"].splitlines()
    assert shlex.split(directory)[1] == str(root)
    assert shlex.split(command)[3:] == (["--allow-openai"] if opt_in else []) + ["--", "$1"]


@pytest.mark.parametrize("args", [
    [], ["a", "b"], ["--unknown"], [""], ["10.12/invalid"], ["doi:bad"], ["arxiv:2413.12345"],
    ["https://arxiv.org/abs/invalid"], ["file://example.invalid/test.pdf"], ["https://localhost/a"],
    ["http://127.0.0.1/a"], ["https://example.invalid:bad/a"], ["https://user:password@example.invalid/a"],
    ["https://example.invalid/paper\nhidden"], ["https://example.invalid/"], ["javascript:invalid"],
])
def test_invalid_input_has_no_side_effects(app, capsys, args):
    assert cli.main(args) == 1
    assert not app.requests and not app.launches
    assert capsys.readouterr().out.strip() == cli.USAGE


def test_bad_pdf_and_dry_run_never_contact_server(app, tmp_path):
    path = tmp_path / "not.pdf"
    path.write_text("Not a PDF")
    assert cli.main([str(path)]) == 1
    assert cli.main(["--dry-run", "10.1234/example"]) == 0
    assert not app.requests and not app.launches


@pytest.mark.parametrize("changes", [
    {"provider": "unknown"}, {"provider_ready": False}, {"runtime_build": {}},
    {"processing": {"running": True, "paused": True}}, {"processing": {"running": False}},
])
def test_unavailable_or_unverified_service_blocks_submit(app, changes):
    app.status.update(changes)
    assert cli.main(["--allow-openai", "10.1234/example"]) == 1
    assert [r.method for r in app.requests] == ["GET"] and not app.launches


def test_startup_deadline_avoids_repeated_launch_or_submission(app):
    app.status["backend_ready"] = False
    assert cli.main(["10.1234/example"]) == 1
    assert not app.launches and len(app.requests) > 1
    assert all(r.method == "GET" for r in app.requests)


def test_browser_failure_does_not_disguise_success(app, monkeypatch, capsys):
    monkeypatch.setattr(cli, "open_mac", lambda *_: False)
    assert cli.main(["--allow-openai", "10.1234/example"]) == 0
    assert "Job 7 submitted (OpenAI). Open Active Work" in capsys.readouterr().out
    assert [r.method for r in app.requests] == ["GET", "POST"]


@pytest.mark.parametrize(("code", "result"), [
    (409, {}), (307, {}), (503, {}), (200, {"job_id": True}), (200, {"job_id": "bad"}), (200, None),
])
def test_no_replay_or_data_echo_after_uncertain_submission(app, capsys, code, result):
    app.code, app.response = code, result
    assert cli.main(["--allow-openai", "10.1234/example"]) == 1
    assert [r.method for r in app.requests] == ["GET", "POST"] and not app.launches
    output = capsys.readouterr().out
    assert "example" not in output and "expose" not in output
