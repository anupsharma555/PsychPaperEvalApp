// From the repo root with desktop_ui/dist up to date, open a blank CLI session,
// then run playwright-cli run-code --filename=desktop_ui/tests/report-selection.js
async page => {
  page.setDefaultTimeout(5000);
  const models = { provider: "openai", provider_ready: true };
  const status = { backend_ready: true, processing: { running: true } };
  const jobs = [1, 2, 3].map(job_id => ({
    job_id, document_id: 10 + job_id, status: "completed", source_kind: "upload", progress: 1,
  }));
  const ready = { report_status: "ready", export_url: "/example", discrepancy_count: 0 };
  const table = {
    anchor: "T1", page: 3, pages: [3, 4, 5], image_url: "/web/PaperEval-icon.png", asset_url: "/example.pdf",
    table_preview: { columns: ["Group", "Count"], rows: [["A", "12"]], total_rows: 21, total_cols: 2 },
  };
  const failed = {
    report_status: "failed", rerun_recommended: true, executive_summary: "Local model text analysis did not run.",
  };
  const responses = {
    "/api/desktop/bootstrap": { ...status, models, latest_jobs: jobs },
    "/api/status": { ...status, ...models },
    "/api/jobs": { items: jobs },
    "/api/jobs/5": { id: 5, document_id: 15, status: "completed", progress: 1 },
    "/api/runtime/events": { events: [] },
    "/api/documents/11/report/summary": failed,
    "/api/documents/11/report": { analysis_diagnostics: { diagnostics: { provider: "local" } } },
    "/api/documents/12/report/summary": ready,
    "/api/documents/12/report": {
      summary_json: { paper_meta: { title: "Synthetic trial", authors: ["Alex Example", "Sam Example"],
        journal: "Example Journal", date: "2025" }, executive_summary: "Synthetic trial results." },
      analysis_diagnostics: { diagnostics: { provider: "openai", model_usage: { text_calls: 17 } } },
    },
    "/api/documents/12/report/save": { saved: true },
    "/api/documents/13/report/summary": { ...failed, executive_summary: "Insufficient evidence." },
    "/api/documents/13/report": {},
    "/api/documents/14/report/summary": ready,
    "/api/documents/14/report": {
      summary_json: { executive_summary: "A new result.", paper_meta: { title: "A different paper" } },
    },
    "/api/documents/15/report/summary": ready,
    "/api/documents/15/report": { summary_json: {
      paper_meta: { title: "Study before publication", authors: ["Jordan Example"],
        preprint_server: "arXiv", arxiv_id: "2501.00000v2", date: "2025-01-05" },
      key_findings: ["Prior work found higher values in a different population."],
      executive_report: { sections: [
      { section: "introduction", summary: "Compare groups." },
      { section: "methods", summary: "The study assessed 80 participants; after exclusions, 60 adults (75%) remained.",
        bullets: [
          { text: "They enrolled 80 participants.", anchors: ["section:Methods:1"] },
          { text: "The second cohort included 1,245 subjects.", anchors: ["section:Dataset:2"] },
          { text: "Another description of 1245 participants.", anchors: ["section:Dataset:3"] },
          { text: "This study included 999 participants.", anchors: [] },
        ] },
      { section: "results", summary: "Group A increased by 1%.",
        key_terms: [{term: "Study measure", explanation: "Change from baseline."}] },
    ] } } },
  };
  const held = new Map();
  const failOnce = new Set();
  const requests = new Map();
  const count = path => requests.get(path) || 0;
  await page.route("**/*", async route => {
    const path = route.request().url().split("?")[0].replace("https://example.invalid", "");
    if (path === "/web/") return route.fulfill({ path: "desktop_ui/dist/index.html" });
    if (/^\/web\/(assets\/[\w.-]+|PaperEval-icon.png|site.webmanifest)$/.test(path)) {
      return route.fulfill({ path: "desktop_ui/dist" + path.slice(4) });
    }
    requests.set(path, count(path) + 1);
    if (held.has(path)) await held.get(path);
    if (failOnce.delete(path)) return route.fulfill({ status: 503, json: { detail: "Try again" } });
    if (path === "/api/jobs/6") return route.fulfill({ status: 404, json: { detail: "Job not found" } });
    if (path === "/api/documents/from-url") {
      const job = { job_id: 4, document_id: 14, source_kind: "url", status: "queued", progress: 0 };
      jobs.unshift(job);
      return route.fulfill({ json: job });
    }
    if (path.endsWith("/media")) return route.fulfill({ json: { figures: [], tables: [
      table, table, { ...table, anchor: "T2", image_url: null },
    ] } });
    if (path.endsWith("/report/save-status")) return route.fulfill({ json: { saved: false } });
    return responses[path] ? route.fulfill({ json: responses[path] }) : route.abort();
  });
  const button = name => page.getByRole("button", { name, exact: true });
  const select = id => button("Select job " + id + ", document " + (10 + id)).click();
  const report = page.locator(".report-panel");
  const check = (ok, explanation) => { if (!ok) throw new Error(explanation); };
  const loaded = async (job, expected) => {
    await report.locator(".report-status").filter({ hasText: "Report: " + expected }).waitFor();
    check((await report.locator("h2").innerText()).includes("Report · Job #" + job), "Wrong report header");
    check((await report.locator("h2").innerText()).includes("Document " + (job + 10)), "Wrong document");
  };
  const defer = async (path, action) => {
    let resume;
    held.set(path, new Promise(resolve => { resume = resolve; }));
    await Promise.all([page.waitForRequest("**" + path), action()]);
    return async () => {
      const finished = page.waitForResponse("**" + path);
      held.delete(path);
      resume();
      await (await finished).finished();
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    };
  };
  await page.goto("https://example.invalid/web/");
  await loaded(1, "Failed");
  check(!(await page.locator(".health-bar").innerText()).includes("GROBID"), "Guessed parser before health check");
  check(await page.locator(".job-row.selected .job-status-pill.failed").innerText() === "Report failed",
    "Completed analysis hid its rejected report");
  check((await report.textContent()).includes("Review local model"), "Historical local failure lacked local guidance");
  const finishLoad = await defer("/api/documents/12/report", () => select(2));
  check(await report.locator(".failure-inline").count() === 0, "Old failure survived job selection");
  await select(3);
  await loaded(3, "Failed");
  await finishLoad();
  check((await report.locator(".failure-inline").allTextContents()).join(" ").includes("Insufficient evidence."), "Late report overwrote newer selection");
  check(!(await report.locator(".failure-inline").allTextContents()).join(" ").includes("OpenAI"), "Guessed provider");
  await select(2);
  await loaded(2, "Ready");
  const citation = await report.locator(".paper-heading").innerText();
  check(citation.includes("Synthetic trial") && citation.includes("Alex Example, Sam Example")
    && citation.includes("Example Journal · 2025") && !citation.includes("preprint"), "Incomplete journal header");
  check(await page.locator(".job-row.selected .job-status-pill").innerText() === "Ready", "Ready report looked rejected");
  const finishSave = await defer("/api/documents/12/report/save", () => button("Save Report").click());
  await select(1);
  await select(2);
  await loaded(2, "Ready");
  await finishSave();
  check(await button("Save Report").isEnabled(), "Late save marked a subsequent selection as saved");
  await page.getByPlaceholder("https://doi.org/...").fill("https://example.invalid/study.pdf");
  await button("Validate").click();
  await button("Submit Analysis").click();
  await button("Select job 4, document 14").waitFor();
  check((await report.locator(".report-status").textContent()).includes("Not Ready"), "Queued report is stale");
  check(!(await report.textContent()).includes("Text model calls: 17"), "Previous diagnostics survived submission");
  await loaded(4, "Not Ready");
  check(await report.locator(".paper-heading").count() === 0, "Stale citation");
  for (const name of ["Load Latest Report", "Save Report", "Export Report JSON", "Open Detailed Analysis"]) {
    check(await button(name).isDisabled(), "Stale report action remained enabled: " + name);
  }
  jobs[0].status = "running";
  await page.locator(".job-row.selected .job-status-pill").filter({ hasText: "Running" }).waitFor();
  check(count("/api/documents/14/report") === 0, "Loaded before completion");
  jobs[0].status = "completed";
  await loaded(4, "Ready");
  check((await report.locator(".paper-heading").innerText()) === "A different paper", "Wrong automatic citation");
  check(await page.getByRole("dialog").count() === 0, "Panel load forced reader open");
  await page.waitForResponse("**/api/jobs?*");
  check(count("/api/documents/14/report") === 1, "Polling reloaded a ready report");
  await button("Refresh Report").click();
  await loaded(4, "Ready");
  check(count("/api/documents/14/report") === 2, "Explicit refresh missed");
  failOnce.add("/api/documents/12/report/summary");
  await select(2);
  await loaded(2, "Unable to load");
  check(await report.locator(".paper-heading").count() === 0, "Failed request left a stale citation");
  await button("Load Latest Report").click();
  await loaded(2, "Ready");
  check((await report.locator(".paper-heading").innerText()).includes("Synthetic trial"), "Retry missed citation");
  jobs[0].status = "running";
  await page.locator(".job-row").filter({ hasText: "Running" }).first().waitFor();
  jobs[0].status = "completed";
  await page.waitForResponse("**/api/jobs?*");
  await loaded(2, "Ready");
  check(count("/api/documents/14/report") === 2, "Completion of an unselected job replaced the reader's report");
  const beforeDeepLink = count("/api/documents/14/report");
  await page.goto("https://example.invalid/web/?job_id=5&view=detail");
  const reader = page.getByRole("dialog", { name: "Detailed Analysis" });
  await reader.waitFor();
  check((await reader.locator(".detail-modal-title").innerText()).includes("Job #5"), "Linked reader header");
  check(count("/api/documents/15/report") === 1 && count("/api/documents/14/report") === beforeDeepLink,
    "Link loaded unrelated or duplicate report");
  const preprint = await reader.locator(".paper-heading").innerText();
  check(preprint.includes("Study before publication") && preprint.includes("Jordan Example")
    && preprint.includes("arXiv preprint · 2025-01-05 · 2501.00000v2"), "Missing preprint citation");
  await reader.getByText("Pages 3–5", { exact: true }).first().waitFor();
  await reader.locator(".executive-section p").filter({ hasText: "after exclusions, 60 adults (75%) remained." }).waitFor();
  const focus = reader.locator(".executive-section-focus dd");
  check((await reader.locator(".reading-notes").innerText()).includes("Change from baseline."), "Term missing");
  check(await focus.count() === 1 && (await focus.innerText()).includes("1,245 subjects"), "Missing cohort or repeated evidence");
  check(await reader.locator(".detail-asset-card").count() === 2, "Incorrect number of tables from shared source");
  await reader.getByText("Extracted table · verify against image", { exact: true }).waitFor();
  await reader.getByText("Quick table preview", { exact: true }).waitFor();
  await reader.getByRole("button", { name: "Open table view" }).first().click();
  const viewer = page.getByRole("dialog", { name: "Asset viewer" });
  await viewer.getByText("Extracted table · verify against image (21 rows, 2 columns)").waitFor();
  await viewer.getByRole("button", { name: "Close" }).click();
  await page.waitForResponse("**/api/jobs/5");
  await button("Close").click();
  check(await button("Select job 5, document 15").getAttribute("aria-pressed") === "true", "Lost older linked job");
  check((await report.locator(".report-status").textContent()).includes("Ready"), "Lost linked report");
  await page.goto("https://example.invalid/web/?job_id=6");
  await page.locator(".empty").filter({ hasText: "Job 6 is unavailable" }).waitFor();
  await page.waitForResponse("**/api/jobs?*");
  check(await page.locator('.job-select[aria-pressed="true"]').count() === 0, "Unrelated job selected after 404");
  return "Completion, automatic loading, job ID, citations, reader, refresh, stale responses, failures and direct links passed";
}
