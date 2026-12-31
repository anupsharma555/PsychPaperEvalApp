// Run from the project root with desktop_ui/dist built and a fresh session.
// playwright-cli --session=readme open about:blank
// playwright-cli --session=readme run-code --filename=desktop_ui/tests/readme-screenshots.js
// playwright-cli --session=readme close
// Review the two files under output/readme before replacing the images in docs/images.
async page => {
  const origin = "https://example.invalid";
  const title = "Study breaks and next-day recall";
  const authors = ["Alex Example", "Sam Demo"];
  const paper_meta = { title, authors, journal: "Example Journal", date: "2025" };
  const models = { provider: "openai", provider_ready: true };
  const health = {
    backend_ready: true,
    processing: { running: true, worker_capacity: 1, inflight: 0, paused: false },
    grobid: { parser: "native", ready: true },
    runtime_build: { app_version: "1.1-demo", build_timestamp: "2025-09-10T13:00:00Z" },
  };
  const jobs = [
    "2025-09-12T19:41:00Z", "2025-09-12T18:13:00Z", "2025-09-11T16:24:00Z",
    "2025-09-11T15:47:00Z", "2025-09-10T16:20:00Z", "2025-09-10T14:07:00Z",
  ].map((updated_at, i) => ({
    job_id: 14 - i, document_id: 14 - i, status: "completed", source_kind: i % 2 ? "url" : "upload",
    updated_at, progress: 1, message: "Analysis complete.",
  }));
  const executive_report = { sections: [
    { section: "introduction", summary: "Does a five-minute break help students remember vocabulary the next day?" },
    { section: "methods", summary: "Researchers randomly assigned 80 students to two groups. Both studied 20 word pairs for 30 minutes. One group took a five-minute break after 15 minutes." },
    { section: "results", summary: "Students who took a break recalled 15 of 20 pairs on average. Those who studied continuously recalled 12." },
    { section: "discussion", summary: "Both groups spent the same amount of time studying. The break group spent five extra minutes in the room." },
    { section: "conclusion", summary: "The break group recalled three more pairs the next day. The study did not test whether that difference lasted a week." },
  ] };
  const responses = {
    "/api/desktop/bootstrap": { ...health, models, latest_jobs: jobs },
    "/api/status": { ...health, ...models },
    "/api/jobs": { items: jobs },
    "/api/runtime/events": { events: [] },
    "/api/documents/14/report/summary": { report_status: "ready", export_url: "/example", discrepancy_count: 0 },
    "/api/documents/14/report": {
      summary_json: { paper_meta, executive_report,
        key_findings: ["Mean scores were 75% with a break and 60% without one, a difference of 15 percentage points."] },
      document: { title }, analysis_diagnostics: { diagnostics: { provider: "openai" } },
    },
    "/api/documents/14/media": { figures: [], tables: [] },
    "/api/documents/14/report/save-status": { saved: false },
  };

  page.setDefaultTimeout(5000);
  await page.clock.setFixedTime("2025-09-12T19:43:00Z");
  // Route every request locally so a capture cannot include a real paper or job.
  await page.context().setOffline(true);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => {
    const req = route.request();
    const path = req.url().split("?")[0].slice(origin.length);
    if (req.url().startsWith(origin + "/") && req.method() === "GET") {
      if (path === "/web/") return route.fulfill({ path: "desktop_ui/dist/index.html" });
      if (/^\/web\/(assets\/[\w.-]+|PaperEval-icon.png|site.webmanifest)$/.test(path)) {
        return route.fulfill({ path: "desktop_ui/dist" + path.slice(4) });
      }
      if (responses[path]) return route.fulfill({ json: responses[path] });
    }
    errors.push("Unrecognized request");
    return route.abort();
  });
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  async function validate(area) {
    const citation = await area.locator(".paper-heading").innerText();
    for (const field of [title, authors.join(", "), "Example Journal · 2025"]) {
      check(citation.includes(field), "Missing citation field " + field);
    }
    const text = await area.innerText();
    check(text.includes("80 students") && text.includes("15 of 20"), "Missing methods or results");
    check(await page.locator(".failure-inline,.failure-callout,.warning-inline,.event-bar.error").count() === 0, "Unexpected alert");
    check(await page.evaluate(() => document.body.scrollWidth <= window.innerWidth), "Page overflow");
    check(!errors.length, errors.join(", "));
  }

  await page.setViewportSize({ width: 1400, height: 1096 });
  await page.goto(origin + "/web/");
  await validate(page.locator(".report-panel"));
  check(await page.locator(".job-row").count() === jobs.length, "Unexpected history");
  await page.screenshot({ path: "output/readme/dashboard.png", animations: "disabled" });
  await page.getByRole("button", { name: "Open Detailed Analysis", exact: true }).click();
  const reader = page.getByRole("dialog", { name: "Detailed Analysis" });
  for (let i = 0; i < 3; i++) await reader.getByText("A+", { exact: true }).click();
  await page.mouse.move(12, 12);
  await validate(reader);
  check((await reader.innerText()).includes("130%"), "Unexpected text size");
  await reader.screenshot({ path: "output/readme/detail.png", animations: "disabled" });
  await page.setViewportSize({ width: 740, height: 900 });
  await validate(reader);
  check(await reader.evaluate(el => el.scrollWidth <= el.clientWidth), "Narrow reader overflow");
}
