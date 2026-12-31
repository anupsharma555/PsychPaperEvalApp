<p align="center">
  <img src="assets/icons/PaperEval-icon.png" width="82" height="82" alt="">
</p>

<h1 align="center">PaperEval</h1>

<p align="center">
  <strong>Review a scientific paper alongside its methods, figures and tables.</strong>
</p>

<p align="center">
  <a href="VERSION"><img alt="Version 1.1" src="https://img.shields.io/badge/version-1.1-12665b?labelColor=163d39"></a>
  <a href="#running-papereval"><img alt="macOS and web" src="https://img.shields.io/badge/macOS_%2B_web-12665b?logo=apple&logoColor=white"></a>
  <a href="#quick-setup"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-33678c?logo=python&logoColor=white"></a>
  <a href=".github/workflows/ci.yml"><img alt="CI checks on Linux and macOS" src="https://img.shields.io/badge/CI-Linux_%2B_macOS-33678c?logo=githubactions&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-a84d17"></a>
</p>

<p align="center">
  <a href="#learning-goals">Learning goals</a> ·
  <a href="#quick-setup">Get started</a> ·
  <a href="#quick-reports-with-alfred">Alfred</a> ·
  <a href="#models-and-providers">Models and privacy</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

PaperEval is an AI-assisted reader for psychiatry and related research. Start with an article link, DOI or PDF. The Mac app and browser share a workspace where you can read a structured summary, inspect the evidence behind a finding and compare it with the original paper.

![PaperEval dashboard with a selected paper, its citation and the completed report](docs/images/papereval-desktop-main-dashboard.png)

<details>
<summary><strong>View the detailed reader at 130% text size</strong></summary>

![Detailed analysis showing the question, methods, results and limits of the example study](docs/images/papereval-desktop-detailed-analysis.png)

</details>

*Both views use a fictional study and sample job history.*

## Learning goals

A useful exercise is to pick one result and explain it in your own words before reading the authors’ interpretation. In the example above, students who took a break recalled an average of 15 word pairs the next day, compared with 12 in the other group.

| Question | Where to look |
| --- | --- |
| **What was actually measured?** | Check the outcome definition and timing in Methods. The test measured recall the next day. A claim about memory a month later would need more data. |
| **How large was the difference?** | Compare the group means with the original table or figure. Three more pairs out of 20 is a difference of 15 percentage points. Check how much individual scores varied. |
| **What else could explain it?** | Look at group assignment and the study schedule. Both groups studied for 30 minutes, but the group that took a break spent five more minutes in the room. |

For your own paper, try starting with a figure. Read the axes, units and legend, then find the analysis that produced it. Define an unfamiliar term in the context of that study. Write down what the evidence supports and one question you would still ask the authors.

## Quick setup

Run the commands from the repository root. The [build checks](.github/workflows/ci.yml) use Python 3.11 and Node.js 20. The Mac build also needs Rust, Cargo and the macOS developer tools.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
npm ci --prefix desktop_ui
test -f backend/.env || cp backend/.env.example backend/.env
```

Before the first analysis, check the [configuration template](backend/.env.example) and edit your local `backend/.env`.

| Component | What to configure |
| --- | --- |
| PDF text and metadata | Install Poppler for `pdftotext` and `pdfinfo`. Native parsing can run without Docker. The default validated parser also uses GROBID. |
| Figures and tables | Install Java and set `PDFFIGURES2_CMD` or `PDFFIGURES2_JAR` in `backend/.env`. Both parsers use PDFFigures2. |
| Text in images | Install Tesseract for English OCR (optical character recognition). The automatic mode can also use the local OCR models. |
| Analysis | Configure the [project key](#models-and-providers) for OpenAI or place the local Qwen weights and projection files in [`models/`](models/README.md). Check the configured paths before submitting. |

## Running PaperEval

If a server is already running, open [the local workspace](http://127.0.0.1:8000/web/). Check **Models** and **PDF parser** in the status bar. An attached app uses the running server’s settings.

| Start here | From the repository root |
| --- | --- |
| Mac app | Run `make desktop-build`, then `open ./PaperEval.app`. Rebuild after changes to the packaged interface. |
| Browser | Run `make web-app` to build the same interface and open it on port 8000. |
| Browser without Docker | Run the two commands below with port 8000 free. |
| Alfred | [Install the workflow](#quick-reports-with-alfred) once, then type `ppe` followed by a source. The Mac window can stay closed. |

```sh
npm --prefix desktop_ui run build
PARSER_ENGINE=native PAPER_EVAL_MANAGE_GROBID=false ./run_app.sh --api-only --backend-port 8000 --llm-provider auto --open-browser
```

For local inference only, replace `auto` with `local`. See [local-only mode](LOCAL_MODEL_ONLY.md) for the additional steps needed to work offline.

### Quick reports with Alfred

1. Build the web interface with `npm --prefix desktop_ui run build`.
2. Run `.venv/bin/python scripts/build_alfred_workflow.py` for local models. To allow paid OpenAI analysis of shareable material, add `--allow-openai` to that command.
3. Import `output/PaperEval.alfredworkflow` into Alfred 5 with Powerpack. Rebuild and reimport if you move the checkout or change this permission.
4. Type `ppe`, a space and an article URL, direct PDF link, DOI, arXiv ID or absolute PDF path. Press **Return**. You can also select a PDF with Alfred’s file action.

Alfred opens a browser page for that job. The detailed reader opens when a valid report is ready. If a publisher blocks access, upload a PDF you can use. If submission is uncertain, check **Active Work** before trying again.

<details>
<summary><strong>Background service and Docker</strong></summary>

When port 8000 is free, Alfred starts a background server using the native parser without Docker. It checks that an existing service belongs to this checkout. A local-only workflow declines to submit to an OpenAI server. Closing the browser leaves the service running.

Check `.run/alfred.log` for startup errors. Once all jobs have finished, you can stop an Alfred-started service with `curl -fsS -X POST http://127.0.0.1:8000/api/stop`.

The standard launcher manages GROBID on port 8070 and can start Docker Desktop in the background. It stops containers it starts and normally adopts a running `papereval-grobid` container. A shared `grobid` container is left running. Set `PAPER_EVAL_ADOPT_RUNNING_GROBID_ON_EXIT=false` in the launch environment to leave previously running containers alone. Native parsing can identify sections and metadata differently from GROBID.

</details>

## Reading a report

1. **Choose a source.** Enter a URL or DOI, or upload the main PDF and any supplements. Select **Validate**, check the active provider, then select **Submit Analysis**.
2. **Follow the selected job.** The report loads automatically when processing ends. Switching jobs keeps the reader on your selection even if an earlier request finishes later. The header shows both job and document IDs.
3. **Check the citation.** The executive summary shows the title, authors and available journal or preprint details. Expand a long byline to see more authors. Older reports can recover missing details from a local PDF without repeating analysis.
4. **Inspect the evidence.** Open **Detailed Analysis** to enlarge the text, examine the available figures and tables, and check discrepancies against the source. Confirm sample sizes, effect directions and limitations before relying on the summary.
5. **Keep a copy.** Use **Save Report** for a local copy or **Export Report JSON** for structured data. Previously saved files stay unchanged.

A completed job can still have a failed report. Check **Diagnostics** for the reason. **Refresh Report** reloads a ready report. **Load Latest Report** retries retrieval without submitting another analysis.

<details>
<summary><strong>How the report is assembled</strong></summary>

PaperEval records which sources it could retrieve, extracts available text and images, and analyzes text, tables, figures and supplements in parallel. It reconciles the results before preparing the executive summary. Each run records timing, source coverage, model use and extraction errors in the document’s artifacts directory.

If a finding is missing, check the original page first, then the extracted evidence and finally the summary. This helps distinguish a misread table from a result that was available but omitted during synthesis.

</details>

## Models and Providers

**Hosted analysis sends paper excerpts, images and selected OCR crops to OpenAI.** Only submit material you have permission to share. Routine benchmarks, Slack and continuous integration use local mode.

| Launch mode | Behavior on a new server |
| --- | --- |
| `auto` | Mac and managed browser default. Uses the configured project key when present and local Qwen when absent. |
| `local` | Command-line and standard Alfred default. Uses local models even when the project key exists. |
| `openai` | Requires the project key. Startup fails if the key is missing. |

Keep general settings in `backend/.env`. Put only the assignment `PSYCHPAPER_OPENAI_API_KEY=YOUR_PROJECT_KEY` in the ignored file `secrets/openai.env`, replacing the placeholder in the editor. This command preserves an existing file and limits access to its owner.

```sh
mkdir -p secrets && (umask 077 && touch secrets/openai.env) && chmod 600 secrets/openai.env && nano secrets/openai.env
```

Restart an idle server after changing providers or rotating the key. The launcher ignores shell-wide OpenAI keys. API clients should check `/api/status` and include `X-PaperEval-Provider: openai` for hosted submissions.

<details>
<summary><strong>Model roles and estimated spending limits</strong></summary>

| Task | Configured hosted default |
| --- | --- |
| Text analysis and reconciliation | `gpt-6-luna` |
| Figure analysis and numeric OCR checks | `gpt-6.1-terra` |
| Executive summary | `gpt-6.2-sol` |

The hosted pipeline prepares the evidence for one synthesis request and sets `store=false` on requests to the Responses API. Check model availability for your project before relying on these settings.

The local ledger at `data/openai_usage_ledger.jsonl` estimates charges from token counts and reserves expected usage. Default limits are $0.30 per job, $2 per UTC day, $14.50 per UTC month and two optional numeric reviews per job. Keep provider-side limits in place. The ledger excludes other applications and can differ from billing.

</details>

## Evaluation

Use the [evaluation guide](docs/app-evaluation-benchmark.md) and [scorecard](benchmarks/app_evaluation_standard.json) for scoring, the [case list](benchmarks/multi_paper_benchmark.json) to choose papers and the [reference files](benchmarks/gold_standards/) to check expected findings. A reference marked as awaiting review still needs human verification.

| Check | Command |
| --- | --- |
| Backend tests | `make backend-test` |
| Tracked references without source PDFs | `.venv/bin/python scripts/run_multi_paper_benchmark.py --tier release --include-unscored --validate-only --fixtures-only` |
| Local PDF availability | Run the same validation without `--fixtures-only`. |
| Whole pages compared with separate text and figure regions | `.venv/bin/python scripts/compare_ocr_layouts.py` with the two source PDFs available |
| Local OCR across papers | `.venv/bin/python scripts/check_pdf_corpus.py 'test/*.pdf' --all-pages --workers 3` |

The OCR checks run without synthesis. To review a flagged page, replace `--all-pages` with `--paper SHA_PREFIX --page N`. Compare signs, decimals, column order, captions and axis labels with the rendered page. Embedded text can omit parts of a scanned table. A matching label alone cannot establish a trend.

### Development and project skills

Use `make web-dev` for live frontend edits on port 5184. Rebuild and check the [backend-served interface](http://127.0.0.1:8000/web/) before evaluating a change. The [screenshot script](desktop_ui/tests/readme-screenshots.js) renders the fictional example offline. Run `.venv/bin/python scripts/git_version_report.py --fetch` to compare the checkout with GitHub.

The repository includes guides for [one live run](.codex/skills/papereval-run-qa/SKILL.md), [reviewing a paper against its source](.codex/skills/papereval-single-paper-review/SKILL.md), [benchmarking](.codex/skills/papereval-benchmark/SKILL.md), [interface testing](.codex/skills/papereval-ui-qa/SKILL.md) and [Slack integration](.codex/skills/papereval-slack-integration-qa/SKILL.md).

### Local data and history

The default `data/` directory holds job history, source assets and diagnostics. [Saved reports](#reading-a-report) go in `data/saved_reports/`. Keep runtime data, credentials, model weights, downloaded papers and builds out of version control. Use an isolated data directory and database for unattended tests.

Automatic pruning is off by default. Keep `REPORT_RETENTION_ENABLED=false` to preserve history. Enabling it can remove older jobs, source files and analyses at startup and after runs, leaving up to ten live reports. Saved exports are kept separately.

[MIT license](LICENSE)
