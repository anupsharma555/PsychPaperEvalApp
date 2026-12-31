"""Run the Web wrapper with stub browser, alert, HTTP client and supervisor."""
from pathlib import Path
import subprocess
import sys

import pytest


SOURCE = Path(__file__).resolve().parents[2] / "scripts/papereval_web_app_launcher.sh"


def _launch(root: Path, scenario: str) -> tuple[int, list[str]]:
    scripts = root / "scripts"
    scripts.mkdir()
    chrome = scripts / "browser"
    launcher = scripts / SOURCE.name
    launcher.write_text(SOURCE.read_text().replace("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", str(chrome)))
    for name in ("browser", "open", "osascript", "curl"):
        stub = scripts / name
        body = 'echo "$0" >> "$TRACE"\n'
        if name == "curl":
            body = r'''
echo "$*" >> "$TRACE"
case "$SCENARIO" in
  owned|race)
    [[ -f started ]] || exit 7
    if [[ "$SCENARIO" == race && ! -e waiting ]]; then
      touch waiting
      printf '{}\n503'
      exit 0
    fi ;;
  foreign) printf '{}\n200'; exit 0 ;;
  other-root) ROOT="$PWD/unrelated" ;;
esac
printf '{"backend_ready":true,"provider":"local","processing":{},"runtime_build":{"source_root":"%s"}}\n200' "$ROOT"
'''
        stub.write_text("#!/bin/bash\n" + body)
        stub.chmod(0o755)
    (scripts / "run_app.py").write_text("""
import os, signal, sys, time
from pathlib import Path
def close(*_):
    with open(os.environ["TRACE"], "a") as output:
        print("terminated", file=output)
    sys.exit(0)
signal.signal(signal.SIGTERM, close)
Path("started").touch()
if os.environ["SCENARIO"] == "owned":
    time.sleep(6)
""")
    trace = root / "trace"
    result = subprocess.run(
        ["/bin/bash", str(launcher)], cwd=root, timeout=9, capture_output=True,
        env={"PATH": f"{scripts}:/bin:/usr/bin", "PAPEREVAL_PYTHON": sys.executable,
             "ROOT": str(root.resolve()), "TRACE": str(trace), "SCENARIO": scenario},
    )
    calls = trace.read_text().splitlines()
    assert not any("/stop" in line or "POST" in line for line in calls)
    return result.returncode, calls


@pytest.mark.parametrize("scenario", ["attached", "owned", "race"])
def test_only_signals_its_own_running_launcher(tmp_path, scenario):
    code, calls = _launch(tmp_path, scenario)
    assert code == 0 and any(line.endswith("/browser") for line in calls)
    assert (tmp_path / "started").exists() == (scenario != "attached")
    assert calls.count("terminated") == int(scenario == "owned")
    if scenario == "race":
        assert (tmp_path / "waiting").exists()


@pytest.mark.parametrize("scenario", ["foreign", "other-root"])
def test_refuses_to_open_a_different_server(tmp_path, scenario):
    code, calls = _launch(tmp_path, scenario)
    assert code != 0 and calls[-1].endswith("/osascript")
    assert not (tmp_path / "started").exists()
    assert not any(line.endswith("/browser") for line in calls)
