# PsychPaperEvalApp

Desktop + backend pipeline for evaluating psychiatric research papers from URL/DOI or manual PDF upload.

The app parses paper assets, runs section-grounded multimodal analysis, and writes a structured report with diagnostics for model usage, source coverage, and extraction quality.

## Provider Policy

Desktop and managed web launches prefer the configured OpenAI project. Check the active provider before submitting. CI, Slack and routine benchmarks stay [local](LOCAL_MODEL_ONLY.md).

Automatic report cleanup defaults to off. Keep `REPORT_RETENTION_ENABLED=false` for work with live history. Enabling it removes older jobs, source assets and analysis folders at startup and after runs, with a maximum of ten live reports. Saved exports survive separately. Use an isolated data directory and database for unattended benchmarks.

## UI Snapshot

### Main Dashboard

![PaperEval Desktop Main Dashboard](docs/images/papereval-desktop-main-dashboard.png)

### Detailed Analysis Modal

![PaperEval Desktop Detailed Analysis](docs/images/papereval-desktop-detailed-analysis.png)

## Repo Scope

This repository tracks source code, tests, and configuration templates.

It intentionally does **not** track:
- local model weights (`models/*.gguf`, `mmproj`, etc.)
- runtime/job data (`data/`)
- local DB files (`*.db`)
- local env secrets (`backend/.env`)
- build artifacts (`desktop_ui/dist`, `desktop_shell/src-tauri/target`, packaged `.app`)

## Quick Setup

1. Create Python env and install backend deps:
```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
```
2. Create local env config:
```bash
cp backend/.env.example backend/.env
```
3. Add model files under `models/` for local use. For hosted analysis, follow [Models and Providers](#models-and-providers).
4. Start the backend directly when you do not need the desktop shell:
```bash
./run_app.sh
```

## Running PaperEval

The desktop shell starts the backend in automatic provider mode and supervises shutdown. When a matching service is already running, the desktop can share it. Check the provider and parser in the status bar.

### Quick reports with Alfred

Build the web UI with `npm --prefix desktop_ui run build`. Run `.venv/bin/python scripts/build_alfred_workflow.py` for local processing. To allow paid analysis of shareable material with the configured OpenAI project, add `--allow-openai` when building the workflow. Import `output/PaperEval.alfredworkflow` into Alfred 5 with Powerpack. Rebuild and import it again if you move the checkout or change this permission.

Enter `ppe` followed by a space and a public article link, direct PDF URL, DOI, arXiv ID or absolute PDF path. Press Return once. A PDF file action is also included. Use only shareable sources. In OpenAI mode the job can send excerpts and images to OpenAI. The workflow opens the local progress page and the reader opens when a valid report is available. A publisher may require manual PDF upload. If submission is uncertain, check Active Work before trying again.

With no existing service, Alfred starts the API supervisor on loopback port 8000 without a desktop window or Docker. This path uses Poppler's `pdftotext`, the configured Java PDFFigures2 tool, and the existing local OCR and table models. Section and metadata extraction can differ from GROBID. A running server keeps its own parser and provider. Closing the browser leaves the background service available. Check for unfinished work before stopping an Alfred-started service with `curl -fsS -X POST http://127.0.0.1:8000/api/stop`. See `.run/alfred.log` for startup issues.

Use the backend-served browser UI for standard web review:

```bash
make web-app
```

The canonical browser URL is:

```text
http://127.0.0.1:8000/web/
```

Use this URL for report review, deep links, and app QA that should match the packaged UI. Avoid run-specific query strings as the project standard.

Use the Vite dev server only while editing frontend code:

```bash
make web-dev
```

The dev URL is `http://127.0.0.1:5184/`. After frontend edits, rebuild and verify the same behavior on `http://127.0.0.1:8000/web/`.

## Reading a report

The Mac and web apps load the selected job's report automatically when processing finishes. The header shows the job and document IDs. You can switch to a different job while one runs. A late response leaves the selected report in place. Use **Refresh Report** to reload it, or **Load Latest Report** to retry a failed request.

The executive summary shows the title, byline and journal or preprint details when available. Expand a long byline to see additional authors. Older reports can recover missing details from a local PDF without repeating analysis. Previously saved files stay unchanged. Check the original pages for ambiguous metadata, evidence excerpts and extracted tables.

## Models and Providers

Desktop and managed web launchers use `--llm-provider auto` for a new backend. They reuse a healthy server from this checkout with its existing provider. The CLI defaults to `local` for unattended use. Explicit `openai` requires the private project key. Auto selects local Qwen if the key is absent. Restart the backend after rotating the key or changing modes.

Keep general settings in `backend/.env`. Put only `PSYCHPAPER_OPENAI_API_KEY` in an ignored, owner-only `secrets/openai.env` file. Run from the project root to edit it without putting the value into shell history.

```sh
mkdir -p secrets && (umask 077 && touch secrets/openai.env) && chmod 600 secrets/openai.env && nano secrets/openai.env
```

OpenAI submissions transmit excerpts, images and selected OCR crops. Use shareable material only. Browser and desktop submissions declare the active provider. API clients must explicitly set `X-PaperEval-Provider: openai` for hosted uploads and URL requests. Inspect `/api/status` first. A configured key does not prove a successful request.

The defaults use GPT-6 Luna for text and reconciliation, GPT-6.1 Terra for vision and numeric OCR review, and GPT-6.2 Sol for one executive synthesis. Responses requests use `store=false`. The app estimates cost from token counts and reserves space in `data/openai_usage_ledger.jsonl`. Defaults are $0.30 per job, $2 per UTC day, $14.50 per UTC month and two optional numeric reviews per job. Keep the provider limit in place. Local estimates exclude outside usage and can differ from billing.

## OCR review

Keep native text when available. English raster OCR uses Tesseract when available, with the existing docTR or EasyOCR fallback in auto mode. `OCR_ENGINE=doctr` selects the older path. Review signed quantities, small decimals, column order and captions visually. Reading axis labels alone cannot establish a trend.

For an offline comparison run `.venv/bin/python scripts/compare_ocr_layouts.py`. For an article-level audit run `.venv/bin/python scripts/check_pdf_corpus.py 'test/*.pdf' --all-pages --workers 3` with Poppler and Tesseract on PATH. Add other PDF paths as needed. Use `--paper SHA_PREFIX --page N` in place of `--all-pages` to recheck a page from the review queue. Scores compare to embedded text, which can omit rasterized tables. Verify against the rendered PDF before treating any discrepancy as an OCR error. Keep local transcripts out of version control.

## GROBID and Docker

`scripts/run_app.py` manages GROBID by default. It starts or reuses a container on `localhost:8070`. The launcher stops containers it starts and adopts an existing `papereval-grobid` by default. A pre-existing shared `grobid` is left running. Export `PAPER_EVAL_ADOPT_RUNNING_GROBID_ON_EXIT=false` to leave all previously running containers alone. Native parsing can run without Docker.

If Docker Engine is already running, Docker Desktop does not need to stay open. If the engine is off on macOS, the launcher can start Docker Desktop hidden in the background, wait for Docker, and then start GROBID.

`PaperEval.app` and the managed `PaperEval Web.app` wrapper both use that lifecycle path. A normal browser tab opened outside those wrappers is treated as an attached client and does not stop the backend or GROBID on tab close.

## Diagnostics

Each run writes parse, source, timing, coverage, model-usage, and error diagnostics under the generated document artifact directory. Runtime data is intentionally ignored by git.

The UI surfaces backend readiness, GROBID status, local model/provider status, source coverage, timing, media coverage, and report validity. Invalid or fallback-heavy reports are flagged instead of being presented as verified output.

## App Evaluation Benchmark

Use the benchmark assets when judging parser changes, prompt changes, local model changes, UI report rendering, or release readiness.

- Human-readable standard: `docs/app-evaluation-benchmark.md`
- Machine-readable scorecard: `benchmarks/app_evaluation_standard.json`
- Multi-paper manifest and runner: `benchmarks/multi_paper_benchmark.json`, `scripts/run_multi_paper_benchmark.py`
- Final-report gold standards: `benchmarks/gold_standards/*.json`
- Repo-local benchmark skill: `.codex/skills/papereval-benchmark/SKILL.md`

The benchmark focuses on source integrity, evidence retention, section fidelity, multimodal coverage, operational reliability, runtime visibility, and app usability.

## Pipeline Notes

- Parser and ingestion write source manifests and richer asset diagnostics.
- Text, table, figure, supplement, reconcile, and synthesis stages write timestamped diagnostics.
- Local GPU is preferred; CPU fallback is guarded and reported.
- Reconcile and synthesis wait for upstream modality work before producing the final report.
- Synthesis produces sectioned Introduction, Methods, Results, Discussion, and Conclusion summaries with evidence and warning metadata.
- Report UI review should use the canonical backend-served web app unless testing desktop/Tauri behavior or frontend hot reload.

## Git Version Check

Compare the local checkout with GitHub:

```bash
python3 scripts/git_version_report.py --fetch
```

Add `--show-files` only when you want the changed-file list in the output.
