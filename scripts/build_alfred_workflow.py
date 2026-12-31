"""Build a local Alfred 5 workflow bound to this PaperEval checkout."""
import argparse
from pathlib import Path
import plistlib
import shlex
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = "app.papereval.quick-report"


def workflow(root: Path, *, allow_openai: bool = False) -> dict:
    def uid(key):
        return str(uuid5(NAMESPACE_URL, f"{BUNDLE}/{key}")).upper()

    def node(key, kind, **config):
        return {"uid": uid(key), "type": "alfred.workflow." + kind,
                "version": 2 if key == "run" else 1, "config": config}

    option = " --allow-openai" if allow_openai else ""
    provider = "OpenAI allowed" if allow_openai else "local only"
    notice = ("Shares excerpts and images with OpenAI for paid analysis when configured."
              if allow_openai else "Uses only local models.")
    command = (
        f"cd {shlex.quote(str(root))} || exit 1\n"
        f'exec .venv/bin/python scripts/quick_report.py{option} -- "$1"'
    )
    return {
        "bundleid": BUNDLE, "name": f"PaperEval Quick Report ({provider})", "version": "1.1",
        "description": notice,
        "disabled": False,
        "objects": [
            node("input", "input.keyword", argumenttype=0, keyword="ppe", withspace=True,
                 text=f"PaperEval · Analyze article or PDF ({provider})",
                 subtext=f"URL, DOI, arXiv ID or PDF path. {notice}"),
            node("file", "trigger.action", acceptsmulti=0, filetypes=["com.adobe.pdf"],
                 name=f"PaperEval · Analyze PDF ({provider})"),
            node("run", "action.script", concurrently=False, escaping=68,
                 script=command, scriptargtype=1, scriptfile="", type=0),
            node("result", "output.notification", title="PaperEval", text="{query}",
                 lastpathcomponent=False, onlyshowifquerypopulated=True, removeextension=False),
        ],
        "connections": {
            uid(start): [{"destinationuid": uid(end), "modifiers": 0, "modifiersubtext": ""}]
            for start, end in (("input", "run"), ("file", "run"), ("run", "result"))
        },
        "uidata": {uid(k): {"xpos": x, "ypos": y} for k, x, y in (
            ("input", 40, 40), ("file", 40, 190), ("run", 320, 110), ("result", 570, 110))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-openai", action="store_true",
                        help="Allow this workflow to share excerpts and images with OpenAI for paid analysis.")
    args = parser.parse_args()
    path = ROOT / "output" / "PaperEval.alfredworkflow"
    path.parent.mkdir(exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("info.plist", plistlib.dumps(workflow(ROOT, allow_openai=args.allow_openai)))
        bundle.write(ROOT / "desktop_ui/public/PaperEval-icon.png", "icon.png")
    print(path)
