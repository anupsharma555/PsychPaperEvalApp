import { useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  API_BASE,
  DesktopApiError,
  cleanOrphans,
  exportDiagnosticsBundle,
  fetchBootstrap,
  fetchDocumentMedia,
  fetchJob,
  fetchJobs,
  fetchReport,
  fetchReportSaveStatus,
  fetchReportSummary,
  fetchRuntimeEvents,
  fetchStatus,
  getDesktopRuntimeInfo,
  openLogsFolder,
  pauseProcessing,
  recoverProcessing,
  restartBackend,
  resumeProcessing,
  saveReport,
  submitFromUpload,
  submitFromUrl,
} from "./api";

function readReportDeepLinkParams() {
  const params = new URLSearchParams(window.location.search || "");
  const jobId = Number(params.get("job_id") || params.get("jobId") || 0);
  const documentId = Number(params.get("document_id") || params.get("documentId") || 0);
  const view = String(params.get("view") || params.get("open") || "").toLowerCase();
  const detail = String(params.get("detail") || "").toLowerCase();
  return {
    jobId: Number.isFinite(jobId) && jobId > 0 ? jobId : null,
    documentId: Number.isFinite(documentId) && documentId > 0 ? documentId : null,
    openDetail: view === "detailed_analysis" || view === "detail" || detail === "1" || detail === "true",
  };
}

const WORKFLOW_STEPS = [
  { id: "select_source", label: "Select Source" },
  { id: "validate", label: "Validate Input" },
  { id: "submitted", label: "Submit Job" },
  { id: "monitoring", label: "Monitor" },
  { id: "review", label: "Review Report" },
];

const SUPPLEMENT_EXTS = [
  ".zip",
  ".csv",
  ".tsv",
  ".xlsx",
  ".xls",
  ".pdf",
  ".png",
  ".jpg",
  ".jpeg",
  ".tif",
  ".tiff",
  ".txt",
];

const EASTERN_TZ = "America/New_York";
const ET_DATE_TIME_FORMATTER = new Intl.DateTimeFormat("en-US", {
  timeZone: EASTERN_TZ,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
  hour12: true,
  timeZoneName: "short",
});

const SUPPLEMENT_MARKER_RE =
  /\b(supplement(?:ary|al)?|suppl|appendix|extended data|supporting (?:information|info|data)|figure\s*s\d+|fig(?:ure)?\s*s\d+|table\s*s\d+|s\d+\s*(?:fig(?:ure)?|table))\b/i;
const DETAIL_TEXT_ZOOM_MIN = 0.7;
const DETAIL_TEXT_ZOOM_MAX = 2;
const DETAIL_TEXT_ZOOM_STEP = 0.1;
const DETAIL_MODAL_SIZE_MIN = 0.75;
const DETAIL_MODAL_SIZE_MAX = 1.7;
const DETAIL_MODAL_SIZE_STEP = 0.05;

function nowLabel() {
  return ET_DATE_TIME_FORMATTER.format(new Date());
}

function shortToken(value, maxLength = 8) {
  const token = String(value || "").trim();
  if (!token) return "unknown";
  return token.length <= maxLength ? token : token.slice(0, maxLength);
}

function shortPathName(value) {
  const parts = String(value || "")
    .split(/[\\/]/)
    .filter(Boolean);
  if (parts.length === 0) return "unknown-root";
  return parts[parts.length - 1];
}

function normalizeDoi(input) {
  const match = String(input || "").trim().match(/10\.\d{4,9}\/\S+/i);
  return match ? match[0] : "";
}

function resolveUrlAndDoiInputs(urlInput, doiInput) {
  const rawUrl = String(urlInput || "").trim();
  const normalizedDoi = normalizeDoi(doiInput) || normalizeDoi(rawUrl);
  let resolvedUrl = rawUrl;
  if (!resolvedUrl && normalizedDoi) {
    resolvedUrl = `https://doi.org/${normalizedDoi}`;
  }
  if (resolvedUrl && !/^https?:\/\//i.test(resolvedUrl)) {
    const doiCandidate = normalizeDoi(resolvedUrl);
    if (doiCandidate) {
      resolvedUrl = `https://doi.org/${doiCandidate}`;
    }
  }
  return { resolvedUrl, normalizedDoi };
}

function normalizeErrorSentence(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function composeUiErrorMessage(message, nextAction) {
  const base = String(message || "").trim();
  const action = String(nextAction || "").trim();
  if (!base) return action;
  if (!action) return base;
  const baseNorm = normalizeErrorSentence(base);
  const actionNorm = normalizeErrorSentence(action);
  if (!baseNorm || !actionNorm) return `${base} ${action}`.trim();
  if (baseNorm.includes(actionNorm) || actionNorm.includes(baseNorm)) {
    return base.length >= action.length ? base : action;
  }
  return `${base} ${action}`.trim();
}

function toUiErrorMessage(error) {
  if (error instanceof DesktopApiError) {
    return composeUiErrorMessage(error.message, error.nextAction);
  }
  return String(error?.message || error || "Unknown error");
}

function sourceKindLabel(kind) {
  if (kind === "url") return "URL / DOI";
  if (kind === "upload") return "Upload";
  return String(kind || "unknown");
}

function formatEtDateTime(value) {
  if (!value) return "-";
  const date = value instanceof Date ? value : parseBackendDate(value);
  if (Number.isNaN(date.getTime())) {
    return String(value);
  }
  return ET_DATE_TIME_FORMATTER.format(date);
}

function parseBackendDate(value) {
  const raw = String(value || "").trim();
  if (!raw) return new Date(NaN);
  if (/^\d{10,13}$/.test(raw)) {
    const numeric = Number(raw);
    if (!Number.isNaN(numeric)) {
      const millis = raw.length >= 13 ? numeric : numeric * 1000;
      const epochDate = new Date(millis);
      if (!Number.isNaN(epochDate.getTime())) {
        return epochDate;
      }
    }
  }
  const date = new Date(raw);
  if (!Number.isNaN(date.getTime())) return date;
  const normalized = raw.replace(" ", "T");
  if (!/[zZ]|[+-]\d{2}:\d{2}$/.test(normalized)) {
    const utcDate = new Date(`${normalized}Z`);
    if (!Number.isNaN(utcDate.getTime())) return utcDate;
  }
  return new Date(normalized);
}

function formatEvent(event) {
  return event?.message || event?.kind || "event";
}

function asArray(value) {
  if (Array.isArray(value)) return value;
  if (value === null || value === undefined) return [];
  return [value];
}

function asObject(value) {
  return value && typeof value === "object" && !Array.isArray(value) ? value : null;
}

function formatCount(value) {
  return Number(value || 0).toLocaleString();
}

function formatPercent(value) {
  const numeric = Number(value || 0);
  if (!Number.isFinite(numeric)) return "0%";
  return `${Math.round(numeric * 100)}%`;
}

function formatDurationSeconds(value) {
  const numeric = Number(value || 0);
  if (!Number.isFinite(numeric) || numeric <= 0) return "0s";
  if (numeric < 60) return `${Math.round(numeric)}s`;
  const minutes = Math.floor(numeric / 60);
  const seconds = Math.round(numeric % 60);
  if (minutes < 60) return seconds > 0 ? `${minutes}m ${seconds}s` : `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  const remainingMinutes = minutes % 60;
  return remainingMinutes > 0 ? `${hours}h ${remainingMinutes}m` : `${hours}h`;
}

function normalizeJobStatus(status) {
  return String(status || "unknown").trim().toLowerCase() || "unknown";
}

function jobStatusClass(status) {
  return normalizeJobStatus(status).replace(/[^a-z0-9_-]+/g, "-");
}

function jobStatusLabel(status) {
  const normalized = normalizeJobStatus(status);
  if (normalized === "queued") return "Queued";
  if (normalized === "running") return "Running";
  if (normalized === "completed") return "Processed";
  if (normalized === "failed") return "Failed";
  return "Unknown";
}

function JobStatusPill({ job, reportStatus }) {
  const processed = job.status === "completed";
  const failed = processed && reportStatus === "failed";
  const ready = processed && reportStatus === "ready";
  const state = failed ? "failed" : processed && !ready ? "processed" : jobStatusClass(job.status);
  return (
    <span className={`job-status-pill ${state}`}>
      {failed ? "Report failed" : ready ? "Ready" : jobStatusLabel(job.status)}
    </span>
  );
}

function formatJobProgress(job) {
  const percent = formatPercent(job?.progress);
  const status = normalizeJobStatus(job?.status);
  if (status === "failed") return `Failed at ${percent}`;
  if (status === "completed") return "Complete";
  if (status === "queued") return `Queued (${percent})`;
  if (status === "running") return `Running (${percent})`;
  return percent;
}

function jobRowClassName(job, selectedJobId) {
  const classes = ["job-row", `job-row-${jobStatusClass(job?.status)}`];
  if (selectedJobId === job?.job_id) {
    classes.push("selected");
  }
  return classes.join(" ");
}

function countEntries(value, maxItems = 6) {
  const source = asObject(value);
  if (!source) return [];
  return Object.entries(source)
    .map(([key, rawCount]) => ({
      key: String(key || "").trim(),
      count: Number(rawCount || 0),
    }))
    .filter((item) => item.key && Number.isFinite(item.count) && item.count > 0)
    .sort((left, right) => {
      if (right.count !== left.count) return right.count - left.count;
      return left.key.localeCompare(right.key);
    })
    .slice(0, maxItems);
}

function normalizeFocusSlots(value) {
  return asArray(value)
    .map((slot) => asObject(slot))
    .filter(Boolean)
    .map((slot, index) => {
      const refs = normalizeEvidenceRefs(slot).slice(0, 3);
      return {
        id: String(slot.slot_key || slot.label || index),
        label: String(slot.label || humanizeKey(slot.slot_key) || `Focus Slot ${index + 1}`),
        status: String(slot.status || "unknown").toLowerCase(),
        source: String(slot.source || "").trim(),
        statement: String(slot.statement || "").trim(),
        reason: String(slot.reason || "").trim(),
        sourceModality: String(slot.source_modality || "").trim(),
        sectionLabel: String(slot.section_label || "").trim(),
        detailTypes: asArray(slot.detail_types).map((item) => String(item || "").trim()).filter(Boolean).slice(0, 3),
        refs,
      };
    });
}

function normalizeEvidenceRefs(item) {
  const refs = [];
  const seen = new Set();
  const pushRef = (value) => {
    const ref = String(value || "").trim();
    if (!ref) return;
    if (ref.toLowerCase() === "unknown") return;
    const key = ref.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    refs.push(ref);
  };
  if (item && typeof item === "object") {
    pushRef(item.anchor);
    asArray(item.evidence_refs || item.evidence || item.refs).forEach((value) => pushRef(value));
  }
  return refs;
}

function formatEvidenceRef(ref) {
  const value = String(ref || "").trim();
  if (!value) return "";
  const lower = value.toLowerCase();
  const figureTokenMatch = value.match(/(?:^|[^a-z0-9])(?:fig(?:ure)?|f)\s*[_:-]?\s*(\d+[a-z]?)/i);
  const tableTokenMatch = value.match(/(?:^|[^a-z0-9])table\s*[_:-]?\s*(\d+[a-z]?)/i);
  const suppFigureTokenMatch = value.match(/supp(?:lement(?:ary)?)?[^a-z0-9]{0,6}(?:fig(?:ure)?|f)\s*[_:-]?\s*(\d+[a-z]?)/i);
  const suppTableTokenMatch = value.match(/supp(?:lement(?:ary)?)?[^a-z0-9]{0,6}table\s*[_:-]?\s*(\d+[a-z]?)/i);
  if (suppFigureTokenMatch) return `Supplement Figure ${suppFigureTokenMatch[1].toUpperCase()}`;
  if (suppTableTokenMatch) return `Supplement Table ${suppTableTokenMatch[1].toUpperCase()}`;
  if (figureTokenMatch) return `Figure ${figureTokenMatch[1].toUpperCase()}`;
  if (tableTokenMatch) return `Table ${tableTokenMatch[1].toUpperCase()}`;
  const plainFigure = value.match(/^(?:fig(?:ure)?[_:\s-]*)?f?(\d+[a-z]?)$/i);
  if (plainFigure && /^f/i.test(value)) {
    return `Figure ${plainFigure[1].toUpperCase()}`;
  }
  const plainTable = value.match(/^(?:table[_:\s-]*)?t?(\d+[a-z]?)$/i);
  if (plainTable && /^t/i.test(value)) {
    return `Table ${plainTable[1].toUpperCase()}`;
  }
  const suppFigure = value.match(/^s(?:upp(?:lement)?)?[_:\s-]*f(?:ig(?:ure)?)?[_:\s-]*(\d+[a-z]?)$/i);
  if (suppFigure) {
    return `Supplement Figure ${suppFigure[1].toUpperCase()}`;
  }
  const suppTable = value.match(/^s(?:upp(?:lement)?)?[_:\s-]*t(?:able)?[_:\s-]*(\d+[a-z]?)$/i);
  if (suppTable) {
    return `Supplement Table ${suppTable[1].toUpperCase()}`;
  }
  if (lower.startsWith("figure:")) {
    const token = value.split(":").slice(1).join(":");
    const pageMatch = token.match(/^page[_\s-]*(\d+)/i);
    if (pageMatch) return `Figure (page ${pageMatch[1]})`;
    const suppMatch = token.match(/supp(?:lement(?:ary)?)?[^a-z0-9]{0,6}(?:fig(?:ure)?|f)\s*[_:-]?\s*(\d+[a-z]?)/i);
    if (suppMatch) return `Supplement Figure ${suppMatch[1].toUpperCase()}`;
    const figMatch = token.match(/(?:fig(?:ure)?|f)\s*[_:-]?\s*(\d+[a-z]?)/i);
    if (figMatch) return `Figure ${figMatch[1].toUpperCase()}`;
    return "Figure";
  }
  if (lower.startsWith("table:")) {
    const token = value.split(":").slice(1).join(":");
    const pageMatch = token.match(/^page[_\s-]*(\d+)/i);
    if (pageMatch) return `Table (page ${pageMatch[1]})`;
    const suppMatch = token.match(/supp(?:lement(?:ary)?)?[^a-z0-9]{0,6}table\s*[_:-]?\s*(\d+[a-z]?)/i);
    if (suppMatch) return `Supplement Table ${suppMatch[1].toUpperCase()}`;
    const tableMatch = token.match(/table\s*[_:-]?\s*(\d+[a-z]?)/i);
    if (tableMatch) return `Table ${tableMatch[1].toUpperCase()}`;
    return "Table";
  }
  if (lower.startsWith("section:")) {
    const parts = value.split(":").slice(1).filter(Boolean);
    return parts.length > 0 ? `Section ${parts.join(" > ")}` : value;
  }
  if (lower.startsWith("supp")) {
    return `Supplement ${value.replace(/^supp(?:lement)?[:_\s-]*/i, "").trim() || value}`;
  }
  return value;
}

function formatEvidenceNoteLabel(ref) {
  const value = String(ref || "").trim();
  if (!value) return "";
  if (value.toLowerCase().startsWith("section:")) {
    const parts = value.split(":").slice(1).filter(Boolean);
    const maybeIndex = parts.length > 1 ? parts[parts.length - 1] : "";
    const sectionTitle = (parts.length > 1 ? parts.slice(0, -1) : parts).join(":").trim() || "body";
    if (/^\d+$/.test(maybeIndex)) {
      return `${sectionTitle} ¶${Number(maybeIndex) + 1}`;
    }
    return sectionTitle;
  }
  if (value.toLowerCase() === "abstract") return "Abstract";
  return formatEvidenceRef(value) || value;
}

function evidenceContextFromItem(item) {
  const refs = normalizeEvidenceRefs(item);
  const primaryRef = refs[0] || "";
  const primaryLabel = formatEvidenceRef(primaryRef);
  const secondaryLabels = refs
    .slice(1, 4)
    .map((ref) => formatEvidenceRef(ref))
    .filter((label) => label && label !== primaryLabel);
  const findingId = String(item?.finding_id || item?.id || "").trim();
  return { primaryRef, primaryLabel, secondaryLabels, findingId };
}

function contextualizeStatement(statement, primaryLabel) {
  const text = String(statement || "").trim();
  const label = String(primaryLabel || "").trim();
  if (!text || !label) return text;
  const lower = label.toLowerCase();
  let out = text;
  if (lower.startsWith("figure")) {
    out = out.replace(/^figure\s+[a-z0-9._-]+(?:\s+[a-z0-9._-]+){0,5}\s+shows\s+/i, "shows ");
    out = out.replace(/^figure\s+[a-z0-9._-]+(?:\s+[a-z0-9._-]+){0,5}\s+/i, "");
    out = out.replace(/\b[Tt]he figure\b/g, label);
    out = out.replace(/\b[Ff]igure\b(?!\s*[a-z]?\d)/g, label);
    if (!out.toLowerCase().startsWith(label.toLowerCase())) {
      out = `${label}: ${out}`;
    }
  } else if (lower.startsWith("table")) {
    out = out.replace(/^table\s+[a-z0-9._-]+(?:\s+[a-z0-9._-]+){0,5}\s+shows\s+/i, "shows ");
    out = out.replace(/^table\s+[a-z0-9._-]+(?:\s+[a-z0-9._-]+){0,5}\s+/i, "");
    out = out.replace(/\b[Tt]he table\b/g, label);
    out = out.replace(/\b[Tt]able\b(?!\s*[a-z]?\d)/g, label);
    if (!out.toLowerCase().startsWith(label.toLowerCase())) {
      out = `${label}: ${out}`;
    }
  } else if (lower.startsWith("supplement")) {
    out = out.replace(/\b[Tt]he supplementary (?:figure|table|material)\b/g, label);
    out = out.replace(/\b[Tt]he supplement(?:ary)?\b/g, label);
  }
  return out;
}

function normalizeInlineRefLabels(text) {
  let out = String(text || "");
  out = out.replace(/\bsource:\s*([A-Za-z0-9:_-]+)/gi, (_, token) => {
    const label = formatEvidenceRef(token);
    return `source: ${label || token}`;
  });
  out = out.replace(/\brefs:\s*([A-Za-z0-9:,_\-\s]+)/gi, (_, rawRefs) => {
    const tokens = String(rawRefs || "")
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    if (tokens.length === 0) return "refs:";
    const labels = tokens.map((token) => formatEvidenceRef(token) || token);
    return `refs: ${labels.join(", ")}`;
  });
  return out;
}

function toDisplayLine(item) {
  if (item === null || item === undefined) return "";
  if (typeof item === "string" || typeof item === "number" || typeof item === "boolean") {
    const raw = stripConfidenceTag(String(item));
    const matches = [...raw.matchAll(/\[([^\]]+)\]/g)];
    if (matches.length === 0) return normalizeInlineRefLabels(raw);
    const ref = String(matches[matches.length - 1][1] || "").trim();
    const label = formatEvidenceRef(ref);
    return normalizeInlineRefLabels(contextualizeStatement(raw, label));
  }
  if (typeof item === "object") {
    const statement = stripConfidenceTag(
      item.statement ||
        item.summary ||
        item.claim ||
        item.finding ||
        item.result ||
        item.text ||
        item.title
    );
    const { primaryRef, primaryLabel } = evidenceContextFromItem(item);
    const contextualStatement = contextualizeStatement(statement, primaryLabel);
    if (statement) {
      return `${contextualStatement}${primaryRef ? ` [${primaryRef}]` : ""}`;
    }
    try {
      return JSON.stringify(item);
    } catch {
      return String(item);
    }
  }
  return String(item);
}

function assetLabel(item, fallback) {
  const figureId = String(item?.figure_id || "").trim();
  const anchor = String(item?.anchor || "").trim();
  const figureLikeLabel = formatEvidenceRef(figureId) || formatEvidenceRef(anchor);
  if (figureLikeLabel) return figureLikeLabel;
  const base = String(item?.caption || anchor || fallback || "").trim() || String(fallback || "");
  if (base.length <= 120) return base;
  return `${base.slice(0, 117)}...`;
}

function assetLegend(item) {
  const value = String(item?.legend || "").replace(/\s+/g, " ").trim();
  if (!value) return "";
  if (looksLikeStructuredTableJson(value)) return "";
  const caption = String(item?.caption || "").replace(/\s+/g, " ").trim().toLowerCase();
  const legendLower = value.toLowerCase();
  if (caption) {
    if (legendLower === caption || legendLower.includes(caption) || caption.includes(legendLower)) return "";
  }
  const maxChars = 6000;
  if (value.length <= maxChars) return value;
  return `${value.slice(0, maxChars - 3)}...`;
}

function looksLikeStructuredTableJson(value) {
  const text = String(value || "").trim();
  if (!text.startsWith("{") || !text.includes('"columns"') || !text.includes('"data"')) return false;
  try {
    const parsed = JSON.parse(text);
    return Array.isArray(parsed?.columns) && Array.isArray(parsed?.data);
  } catch {
    return false;
  }
}

function displayAssetLegend(item, maxChars = 220) {
  const legend = assetLegend(item);
  if (!legend) return "";
  if (legend.length <= maxChars) return legend;
  const clipped = legend.slice(0, maxChars);
  const sentenceBreaks = [...clipped.matchAll(/[.!?]\s+/g)].map((match) => match.index + 1);
  const usableBreak = sentenceBreaks.reverse().find((idx) => idx >= 90);
  if (usableBreak) return `${clipped.slice(0, usableBreak).trim()}...`;
  const wordClipped = clipped.replace(/\s+\S*$/, "").trim();
  return `${wordClipped || clipped.trim()}...`;
}

function mediaAssetHref(item) {
  // Keep original remote URL precedence for classification/deduping.
  const value = String(item?.asset_url || item?.source_proxy_url || item?.image_url || "").trim();
  return value;
}

function isTableLikeMediaItem(item) {
  const anchor = String(item?.anchor || "").trim().toLowerCase();
  const caption = String(item?.caption || "").trim().toLowerCase();
  const figureId = String(item?.figure_id || "").trim().toLowerCase();
  if (/^(t\d+[a-z]?)$/.test(anchor)) return true;
  if (/^table[:_\s-]*\d+/i.test(anchor)) return true;
  if (/^table\s+\d+/i.test(caption)) return true;
  if (/^table\b/i.test(caption)) return true;
  if (/^t\d+[a-z]?$/i.test(figureId)) return true;
  return false;
}

function isSupplementMediaItem(item) {
  const kind = String(item?.asset_kind || "").toLowerCase();
  if (kind === "supp") return true;
  const href = mediaAssetHref(item).toLowerCase();
  const rawAssetHref = String(item?.asset_url || "").toLowerCase();
  const proxyHref = String(item?.source_proxy_url || "").toLowerCase();
  const caption = String(item?.caption || "").toLowerCase();
  const anchor = String(item?.anchor || "").toLowerCase();
  const figureId = String(item?.figure_id || "").toLowerCase();
  const tableId = String(item?.table_id || "").toLowerCase();
  const markerBlob = `${caption} ${anchor} ${figureId} ${tableId} ${href} ${rawAssetHref} ${proxyHref}`;
  if (markerBlob.includes("/doi/suppl/") || markerBlob.includes("suppl_file")) return true;
  if (caption.includes("supplement") || anchor.includes("supplement") || anchor.includes("suppl")) return true;
  if (SUPPLEMENT_MARKER_RE.test(markerBlob)) return true;
  return false;
}

function isImageHref(value) {
  const href = String(value || "").trim().toLowerCase().split("?", 1)[0];
  if (/\/api\/documents\/\d+\/media\/\d+\/image$/i.test(href)) return true;
  return href.endsWith(".png") || href.endsWith(".jpg") || href.endsWith(".jpeg") || href.endsWith(".gif") || href.endsWith(".webp") || href.endsWith(".svg") || href.endsWith(".tif") || href.endsWith(".tiff");
}

function isPdfHref(value) {
  const href = String(value || "").trim().toLowerCase();
  return href.endsWith(".pdf") || href.includes(".pdf?");
}

function mediaViewerKind(value) {
  if (isImageHref(value)) return "image";
  if (isPdfHref(value)) return "document";
  return "document";
}

function dedupeMediaItems(items) {
  const out = [];
  const seen = new Set();
  for (const item of asArray(items)) {
    if (!item || typeof item !== "object") continue;
    // Multiple tables may share a source PDF. Only collapse identical display data.
    const key = JSON.stringify([
      mediaAssetHref(item), item.image_url, item.anchor, item.page, item.caption, item.legend, item.table_preview,
    ]);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out;
}

function stripMethodsLabel(value) {
  return String(value || "").replace(/^\s*\[[a-z0-9_\- ]+\]\s*/i, "").trim();
}

const CONFIDENCE_MARKER_RE =
  /\s*(?:\((?:model\s+)?confidence[:\s]*\d{1,3}(?:\.\d+)?%?\)|(?:model\s+)?confidence[:\s]+\d{1,3}(?:\.\d+)?%)\s*/gi;
const CANONICAL_STATEMENT_TOKEN_RE = /[a-z0-9]+(?:\.[0-9]+)?/g;

function stripConfidenceTag(value) {
  return String(value || "")
    .replace(CONFIDENCE_MARKER_RE, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function sectionSourceQuality(fallbackUsed, fallbackReason, evidenceLabels) {
  const used = Boolean(fallbackUsed);
  if (used) {
    return {
      className: "supplemented",
      label: "Evidence-Supplemented",
      title: String(
        fallbackReason ||
          "Section points were supplemented from high-confidence evidence because explicit section anchors were sparse."
      ).trim(),
    };
  }
  if (!evidenceLabels.length) {
    return {
      className: "unverified",
      label: "No section references",
      title: "This section does not include source references.",
    };
  }
  return {
    className: "anchored",
    label: "Section-Anchored",
    title: "Section points were built from explicit section-anchored evidence.",
  };
}

function formatCompactMethodLine(slot) {
  if (!slot || typeof slot !== "object") return "";
  const label = String(slot.label || slot.slot_key || "").trim();
  const statement = stripConfidenceTag(slot.statement || "");
  if (!label || !statement) return "";
  const refs = asArray(slot.evidence_refs).map((item) => String(item || "").trim()).filter(Boolean);
  return `${label}: ${statement}${refs.length > 0 ? ` [${refs.slice(0, 5).join(", ")}]` : ""}`;
}

function formatCompactSectionLine(slot) {
  if (!slot || typeof slot !== "object") return "";
  const label = String(slot.label || slot.slot_key || "").trim();
  const statement = stripConfidenceTag(slot.statement || "");
  if (!label || !statement) return "";
  const refs = asArray(slot.evidence_refs).map((item) => String(item || "").trim()).filter(Boolean);
  return `${label}: ${statement}${refs.length > 0 ? ` [${refs.slice(0, 5).join(", ")}]` : ""}`;
}

function isEvidenceRefToken(value) {
  const token = String(value || "").trim().toLowerCase();
  if (!token) return false;
  if (token.startsWith("id:")) return true;
  if (token.startsWith("section:")) return true;
  if (token.startsWith("figure:") || token.startsWith("table:")) return true;
  if (/^[ft]\d+[a-z]?$/i.test(token)) return true;
  if (/^supp(?:lement)?[:_\s-]*/i.test(token)) return true;
  return false;
}

function cleanSectionLine(line) {
  return String(line || "")
    .replace(/\[([^\]]+)\]/g, (full, token) => (isEvidenceRefToken(token) ? " " : full))
    .replace(/\s*\((?:source|id|also|refs):[^)]*\)\s*/gi, " ")
    .replace(CONFIDENCE_MARKER_RE, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractLineEvidenceRefs(line) {
  const refs = [];
  const seen = new Set();
  const matches = String(line || "").matchAll(/\[([^\]]+)\]/g);
  for (const match of matches) {
    const ref = String(match?.[1] || "").trim();
    if (!isEvidenceRefToken(ref)) continue;
    if (!ref) continue;
    const key = ref.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    refs.push(ref);
  }
  return refs;
}

function sectionEvidenceNotes(lines, maxItems = 12) {
  const byLabel = new Map();
  asArray(lines).forEach((line, idx) => {
    for (const ref of extractLineEvidenceRefs(line)) {
      const label = formatEvidenceNoteLabel(ref);
      if (!label) continue;
      const key = label.toLowerCase();
      if (!byLabel.has(key)) {
        byLabel.set(key, { label, itemNumbers: [] });
      }
      const note = byLabel.get(key);
      const itemNumber = idx + 1;
      if (!note.itemNumbers.includes(itemNumber)) {
        note.itemNumbers.push(itemNumber);
      }
    }
  });
  return Array.from(byLabel.values()).slice(0, maxItems);
}

function itemRangeLabel(values) {
  const numbers = asArray(values).filter((value) => Number.isFinite(value));
  if (numbers.length === 0) return "";
  if (numbers.length === 1) return `Item ${numbers[0]}`;
  return `Items ${numbers.slice(0, 4).join(", ")}${numbers.length > 4 ? `, +${numbers.length - 4}` : ""}`;
}

function SectionEvidenceNotes({ lines }) {
  const notes = sectionEvidenceNotes(lines, 8);
  if (notes.length === 0) return null;
  return (
    <details className="detail-section-notes">
      <summary>Evidence sources ({notes.length})</summary>
      <ul>
        {notes.map((note) => (
          <li key={`${note.label}-${note.itemNumbers.join("-")}`}>
            <span>{itemRangeLabel(note.itemNumbers)}:</span> {note.label}
          </li>
        ))}
      </ul>
    </details>
  );
}

function SectionAnchorNotes({ notes }) {
  const normalized = asArray(notes)
    .map((note) => ({
      label: formatEvidenceNoteLabel(note?.ref || note),
      itemNumbers: asArray(note?.itemNumbers),
    }))
    .filter((note) => note.label);
  if (normalized.length === 0) return null;
  return (
    <details className="detail-section-notes">
      <summary>Evidence sources ({normalized.length})</summary>
      <ul>
        {normalized.map((note) => (
          <li key={`${note.label}-${note.itemNumbers.join("-")}`}>
            {note.itemNumbers.length > 0 ? <><span>{itemRangeLabel(note.itemNumbers)}:</span> </> : null}
            {note.label}
          </li>
        ))}
      </ul>
    </details>
  );
}

function notesFromExecutiveBullets(bullets, maxItems = 8) {
  const byRef = new Map();
  asArray(bullets).forEach((bullet, idx) => {
    asArray(bullet?.anchors).forEach((anchor) => {
      const ref = String(anchor || "").trim();
      if (!ref) return;
      const key = ref.toLowerCase();
      if (!byRef.has(key)) byRef.set(key, { ref, itemNumbers: [] });
      byRef.get(key).itemNumbers.push(idx + 1);
    });
  });
  return Array.from(byRef.values()).slice(0, maxItems);
}

function lineSourceSummary(line, maxItems = 2) {
  const labels = [];
  const seen = new Set();
  for (const ref of extractLineEvidenceRefs(line)) {
    const label = formatEvidenceRef(ref) || ref;
    const key = String(label || "").toLowerCase().trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    labels.push(label);
    if (labels.length >= maxItems) break;
  }
  if (labels.length === 0) return "";
  return labels.join(", ");
}

function sectionEvidenceLabels(lines, maxItems = 24) {
  const labels = [];
  const seen = new Set();
  for (const line of asArray(lines)) {
    for (const ref of extractLineEvidenceRefs(line)) {
      const label = formatEvidenceRef(ref) || ref;
      const key = label.toLowerCase();
      if (!key || seen.has(key)) continue;
      seen.add(key);
      labels.push(label);
      if (labels.length >= maxItems) return labels;
    }
  }
  return labels;
}

function mergeUniqueLabels(primary, secondary, maxItems = 24) {
  const merged = [];
  const seen = new Set();
  for (const value of asArray(primary).concat(asArray(secondary))) {
    const label = String(value || "").trim();
    if (!label) continue;
    const key = label.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push(label);
    if (merged.length >= maxItems) break;
  }
  return merged;
}

function sectionBlockItems(block) {
  if (!block || typeof block !== "object") return [];
  return asArray(block.items).filter((item) => item && typeof item === "object");
}

function sectionBlockNarrativeItems(block) {
  if (!block || typeof block !== "object") return [];
  return asArray(block.narrative_items).filter((item) => item && typeof item === "object");
}

function sectionBlockDisplayLines(block, { maxItems = 20, resultsMode = false } = {}) {
  const narrativeLines = sectionBlockNarrativeItems(block).map((item) => toDisplayLine(item)).filter(Boolean);
  const items = sectionBlockItems(block).slice();
  if (resultsMode) {
    items.sort((left, right) => {
      const leftType = String(left?.result_evidence_type || "");
      const rightType = String(right?.result_evidence_type || "");
      if (leftType === rightType) return 0;
      if (leftType === "text_primary") return -1;
      if (rightType === "text_primary") return 1;
      return 0;
    });
  }
  const detailLines = items.map((item) => toDisplayLine(item)).filter(Boolean);
  const orderedDetailLines = orderLinesForFlow(
    keepUniqueByCanonical(detailLines, Math.max(maxItems * 2, maxItems)),
    Math.max(maxItems * 2, maxItems)
  );
  return keepUniqueByCanonical(narrativeLines.concat(orderedDetailLines), maxItems);
}

function mergeCompactWithDetailLines(
  compactLines,
  detailLines,
  { maxItems = 12, extraLimit = 6 } = {}
) {
  const compact = orderLinesForFlow(keepUniqueByCanonical(asArray(compactLines).filter(Boolean), maxItems), maxItems);
  const compactCanon = new Set(compact.map((line) => canonicalText(linePlainText(line))));
  const extras = [];
  for (const line of orderLinesForFlow(keepUniqueByCanonical(asArray(detailLines).filter(Boolean), maxItems * 2), maxItems * 2)) {
    const plain = linePlainText(line);
    if (!plain || /^n\/a\s*-/i.test(plain)) continue;
    const canon = canonicalText(plain);
    if (!canon || compactCanon.has(canon)) continue;
    compactCanon.add(canon);
    extras.push(line);
    if (extras.length >= extraLimit) break;
  }
  return compact.concat(extras).slice(0, maxItems);
}

function sectionBlockEvidenceLabels(block, maxItems = 24) {
  if (!block || typeof block !== "object") return [];
  const labels = [];
  const seen = new Set();
  const pushLabel = (ref) => {
    const raw = String(ref || "").trim();
    if (!raw) return;
    const label = formatEvidenceRef(raw) || raw;
    const key = label.toLowerCase();
    if (!key || seen.has(key)) return;
    seen.add(key);
    labels.push(label);
  };
  asArray(block.evidence_refs).forEach((ref) => pushLabel(ref));
  for (const item of sectionBlockItems(block)) {
    normalizeEvidenceRefs(item).forEach((ref) => pushLabel(ref));
    if (labels.length >= maxItems) break;
  }
  return labels.slice(0, maxItems);
}

function linePlainText(line) {
  return cleanSectionLine(line)
    .replace(CONFIDENCE_MARKER_RE, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function isMethodLikeLine(line) {
  const text = linePlainText(line).toLowerCase();
  if (!text) return false;
  return /\b(participants?|scanner|acquisition|processing|covariates?|post hoc|seed-based analyses? were conducted|network construction|community detection|was used to test|model(?:ing)?|protocol|procedure|inclusion|exclusion|measured using|analysis was conducted)\b/.test(
    text
  );
}

function isResultLikeLine(line) {
  const text = linePlainText(line).toLowerCase();
  if (!text) return false;
  return /\b(found|showed|demonstrated|revealed|associated|correlated|related to|increased|decreased|higher|lower|difference|effect|significant|dysconnectivity|hyperconnectivity|identified multiple|pattern of connectivity)\b/.test(
    text
  );
}

function hasConcreteOutcomeDetail(line) {
  const text = linePlainText(line).toLowerCase();
  if (!text) return false;
  if (/\bp\s*[<=>]\s*0?\.\d+/.test(text)) return true;
  if (/\b\d+(\.\d+)?\s*(%|ms|mm|sd|ci|or|hr)\b/.test(text)) return true;
  if (/\b(increased|decreased|higher|lower|hyperconnectivity|hypoconnectivity|dysconnectivity|associated with|correlated with|significant)\b/.test(text)) return true;
  return false;
}

function isGenericVisualNarration(line) {
  const text = linePlainText(line).toLowerCase();
  if (!text) return false;
  const looksVisual = /^(figure|table|supplement(?:ary)?\s+figure|supplement(?:ary)?\s+table)\b/.test(text);
  const genericVerb = /\b(shows?|displays?|illustrates?|depicts?|presents?)\b/.test(text);
  if (!looksVisual || !genericVerb) return false;
  return !hasConcreteOutcomeDetail(text);
}

function isIntroLikeLine(line) {
  const text = linePlainText(line).toLowerCase();
  if (!text) return false;
  return /\b(background|objective|aim|rationale|hypothesis|transdiagnostic|reward responsivity|across mood and psychotic disorders)\b/.test(
    text
  );
}

function isConclusionLikeLine(line) {
  const text = linePlainText(line).toLowerCase();
  if (!text) return false;
  return /\b(in conclusion|overall|these findings|this study suggests|supports|implication|conclude|conclusion)\b/.test(
    text
  );
}

function keepUniqueByCanonical(lines, maxItems = 20) {
  const out = [];
  const seen = new Set();
  for (const line of asArray(lines)) {
    const text = String(line || "").trim();
    if (!text) continue;
    const key = canonicalText(linePlainText(text));
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(text);
    if (out.length >= maxItems) break;
  }
  return out;
}

function summarizeAuthorsForDisplay(value) {
  const rawNames = asArray(value)
    .map((item) => String(item || "").trim())
    .filter(Boolean);
  const names = [];
  const seen = new Set();
  for (const name of rawNames) {
    const canonical = name.replace(/\s+/g, " ").trim().toLowerCase();
    if (!canonical) continue;
    if (seen.has(canonical)) continue;
    seen.add(canonical);
    names.push(name);
    if (names.length >= 24) break;
  }
  return {
    names,
    preview: names.join(", "),
    shownCount: names.length,
    rawCount: rawNames.length,
    hadTruncation: names.length < rawNames.length,
  };
}

function PaperHeading({ meta, paper, authors }) {
  const title = String(meta?.title || paper?.title || "").trim();
  const arxiv = /^https?:\/\/(?:www\.)?arxiv\.org\/(?:abs|pdf)\/(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?(?:[?#].*)?$/i.exec(paper?.source_url || "");
  const identifier = meta?.arxiv_id || arxiv?.[1];
  const server = meta?.preprint_server || (identifier ? "arXiv" : "");
  const venue = server ? server + " preprint" : meta?.journal;
  const doi = meta?.doi || paper?.doi;
  const publication = [venue, meta?.date || meta?.year, identifier || (doi && "DOI " + doi)].filter(Boolean);
  if (!title && !authors.preview && !publication.length) return null;
  const more = authors.names.length > 8;
  const truncated = Number(meta?.authors_extracted_count) > authors.shownCount;
  return (
    <header className="paper-heading" aria-label="Paper citation">
      {title && <h4>{title}</h4>}
      {authors.preview && (more ? (
        <details>
          <summary><span className="author-preview">{authors.names.slice(0, 3).join(", ")} et al. · Show </span>
            <span className="author-expanded">Hide </span>{authors.shownCount} authors</summary>
          <p>{authors.preview}{truncated && " et al."}</p>
        </details>
      ) : <p>{authors.preview}{truncated && " et al."}</p>)}
      {publication.length > 0 && <p className="paper-publication">{publication.join(" · ")}</p>}
    </header>
  );
}

function mediaPageLabel(item) {
  const pages = asArray(item.pages);
  if (pages.length < 2) return item.page ? "Page " + item.page : "";
  const contiguous = pages.every((page, i) => page === pages[0] + i);
  return "Pages " + (contiguous ? pages[0] + "–" + pages[pages.length - 1] : pages.join(", "));
}

function discrepancyReasonText(reasonCode) {
  const key = String(reasonCode || "").toLowerCase().trim();
  if (key === "missing_modality") return "evidence from one or more modalities is missing for this claim";
  if (key === "unsupported") return "the extracted evidence does not sufficiently support this claim";
  if (key === "contradicted" || key === "contradiction") return "evidence packets appear to conflict across modalities";
  if (key === "magnitude_mismatch") return "numerical values appear inconsistent across modalities";
  if (!key) return "cross-modal consistency checks flagged this claim";
  return `reason code: ${key}`;
}

function isEvidenceBackedDiscrepancy(item) {
  if (!item || typeof item !== "object") return false;
  const evidenceCount = Array.isArray(item.evidence) ? item.evidence.length : 0;
  const linkedCount = Array.isArray(item.linked_packet_ids) ? item.linked_packet_ids.length : 0;
  return evidenceCount > 0 || linkedCount > 0;
}

function formatDiscrepancyLine(item) {
  if (!item || typeof item !== "object") return toDisplayLine(item);
  const claim =
    item.claim ||
    item.summary ||
    item.statement ||
    item.finding ||
    item.result ||
    "Potential discrepancy flagged for manual review.";
  const severity = String(item.severity || "medium").toLowerCase();
  const reason = discrepancyReasonText(item.reason);
  const evidenceCount = Array.isArray(item.evidence) ? item.evidence.length : 0;
  const evidenceLabels = asArray(item.evidence).map((value) => formatEvidenceRef(value)).filter(Boolean);
  const linkedCount = Array.isArray(item.linked_packet_ids) ? item.linked_packet_ids.length : 0;
  const evidenceSummary = evidenceLabels.length > 0 ? evidenceLabels.join(", ") : `${evidenceCount} extracted refs`;
  return `Potential discrepancy (manual verification required) [${severity}] ${claim} | Why flagged: ${reason} | Evidence refs: ${evidenceSummary}; linked packets: ${linkedCount}.`;
}

function clarifyUncertaintyLine(line) {
  const text = String(line || "").trim();
  if (!text) return "";
  if (/^unsupported\s*:/i.test(text)) {
    return text.replace(
      /^unsupported\s*:\s*/i,
      "Manual verification required: extracted evidence may not fully support this claim: "
    );
  }
  if (/^missing_modality\s*:/i.test(text)) {
    return text.replace(
      /^missing_modality\s*:\s*/i,
      "Manual verification required: claim lacks cross-modality corroboration: "
    );
  }
  if (/^contradicted\s*:/i.test(text)) {
    return text.replace(
      /^contradicted\s*:\s*/i,
      "Manual verification required: potential cross-modality conflict: "
    );
  }
  if (/^magnitude_mismatch\s*:/i.test(text)) {
    return text.replace(
      /^magnitude_mismatch\s*:\s*/i,
      "Manual verification required: potential numeric mismatch across modalities: "
    );
  }
  return text;
}

function listLines(value) {
  return asArray(value)
    .map((item) => toDisplayLine(item).trim())
    .filter(Boolean);
}

function splitParagraphs(text) {
  return String(text || "")
    .split(/\n{2,}/)
    .map((item) => item.trim())
    .filter(Boolean);
}

const EXECUTIVE_SECTION_ORDER = ["introduction", "methods", "results", "discussion", "conclusion"];
const EXECUTIVE_SECTION_LABELS = {
  introduction: "Introduction",
  methods: "Methods",
  results: "Results",
  discussion: "Discussion",
  conclusion: "Conclusion",
};

function normalizeExecutiveSectionKey(value) {
  const key = String(value || "").trim().toLowerCase();
  if (key.startsWith("intro")) return "introduction";
  if (key.startsWith("method")) return "methods";
  if (key.startsWith("result")) return "results";
  if (key.startsWith("discuss")) return "discussion";
  if (key.startsWith("conclu") || key.startsWith("summary")) return "conclusion";
  return "";
}

function cleanExecutiveText(value) {
  return stripConfidenceTag(value)
    .replace(/\s+/g, " ")
    .replace(/\s+([,.;:])/g, "$1")
    .trim()
    .replace(/[.;:\s]+$/, "");
}

function splitExecutiveClauses(value, maxItems = 3) {
  const clauses = String(value || "")
    .split(/\s*;\s*/)
    .map((item) => cleanExecutiveText(item))
    .filter(Boolean)
    .filter((item) => !/^(n\/a|not available|not extracted)$/i.test(item));
  return keepUniqueByNearDuplicate(clauses, maxItems);
}

// Preserve complete sentences. Methods and results can contain several
// linked clauses, including the denominator after exclusions.
function executiveProse(value) {
  const text = stripConfidenceTag(value).replace(/\s+([,.;:])/g, "$1").trim();
  if (!text || /^(n\/a|not available|not extracted)\.?$/i.test(text)) return "";
  return /[.!?]$/.test(text) ? text : text + ".";
}

function parseSectionedExecutiveSummary(value) {
  const text = cleanExecutiveText(value);
  if (!text) return [];
  const pattern = /\b(Introduction|Methods?|Results?|Discussion|Conclusion|Summary)\s*:/gi;
  const matches = [...text.matchAll(pattern)];
  if (matches.length === 0) {
    return [{ section: "overview", label: "Overview", summary: text, bullets: [] }];
  }
  const rows = [];
  for (let idx = 0; idx < matches.length; idx += 1) {
    const match = matches[idx];
    const next = matches[idx + 1];
    const key = normalizeExecutiveSectionKey(match[1]);
    if (!key) continue;
    const start = Number(match.index || 0) + match[0].length;
    const end = next ? Number(next.index || text.length) : text.length;
    const summary = executiveProse(text.slice(start, end));
    if (!summary) continue;
    rows.push({
      section: key,
      label: EXECUTIVE_SECTION_LABELS[key] || humanizeKey(key),
      summary,
      bullets: splitExecutiveClauses(summary, 3).map((item) => ({ text: item, anchors: [] })),
    });
  }
  return rows;
}

function executiveSectionsFromSummary(summaryJson, fallbackSummary) {
  const executiveReport =
    summaryJson?.executive_report && typeof summaryJson.executive_report === "object"
      ? summaryJson.executive_report
      : null;
  const reportSections = asArray(executiveReport?.sections)
    .filter((item) => item && typeof item === "object")
    .map((item) => {
      const key = normalizeExecutiveSectionKey(item.section);
      const summary = executiveProse(item.summary || "");
      const bullets = asArray(item.bullets)
        .map((bullet) => {
          if (bullet && typeof bullet === "object") {
            return {
              text: cleanExecutiveText(bullet.text || bullet.summary || bullet.statement || ""),
              anchors: asArray(bullet.anchors).map((anchor) => String(anchor || "").trim()).filter(Boolean),
            };
          }
          return { text: cleanExecutiveText(bullet), anchors: [] };
        })
        .filter((bullet) => bullet.text);
      return {
        section: key,
        label: EXECUTIVE_SECTION_LABELS[key] || humanizeKey(item.section || "Section"),
        summary: summary || bullets.map((bullet) => bullet.text).join("; "),
        bullets,
        terms: asArray(item.key_terms).filter((entry) => entry?.term && entry?.explanation),
        sampleDetails: asArray(item.sample_details).filter((entry) => entry?.anchor && entry?.group && entry?.count),
        fromSource: Array.isArray(executiveReport.synthesized_sections)
          && !executiveReport.synthesized_sections.includes(key) && Boolean(summary),
        studyPurpose: cleanExecutiveText(item.study_purpose || ""),
        studyHypothesis: cleanExecutiveText(item.study_hypothesis || ""),
        centralFinding: cleanExecutiveText(item.central_finding || ""),
      };
    })
    .filter((item) => item.section && (item.summary || item.bullets.length > 0));

  const ordered = [];
  for (const sectionKey of EXECUTIVE_SECTION_ORDER) {
    const found = reportSections.find((item) => item.section === sectionKey);
    if (found) ordered.push(found);
  }
  for (const item of reportSections) {
    if (!ordered.some((existing) => existing.section === item.section)) ordered.push(item);
  }
  if (ordered.length > 0) return ordered;
  return parseSectionedExecutiveSummary(fallbackSummary);
}

function distinctOverviewRows(rows, summary = "") {
  // Exact comparisons retain differences in numbers, signs, and units.
  const seen = new Set([cleanExecutiveText(summary)]);
  return rows.filter((row) => {
    const text = cleanExecutiveText(row.text);
    if (!text || seen.has(text) || /^no (?:explicit study (?:purpose|hypothesis)|central finding) was extracted$/i.test(text)) return false;
    seen.add(text);
    return true;
  });
}

function missingSampleDetails(card) {
  // Keep the anchored evidence in context if the paragraph omits a cohort.
  // Never infer a total from subgroups or add overlapping cohorts together.
  const normalize = (text) => text.replace(/(\d),(?=\d{3}\b)/g, "$1");
  const counts = new Set(Array.from(
    normalize(card.summary || "").matchAll(/(?:^|[^\w.])(\d+)\b(?!%|\.\d)/g), (match) => match[1]
  ));
  for (const item of asArray(card.sampleDetails)) counts.add(normalize(String(item.count)));
  const details = [];
  for (const bullet of asArray(card.bullets)) {
    if (!bullet.anchors?.length || !bullet.text) continue;
    const samples = Array.from(
      normalize(bullet.text).matchAll(/(?:^|[^\w.])(\d+)\s+(?:participants|subjects|patients|adults|individuals)\b/gi),
      (match) => match[1]
    );
    if (!samples.some((count) => !counts.has(count))) continue;
    details.push(bullet.text);
    samples.forEach((count) => counts.add(count));
  }
  return details;
}

function ExecutiveSectionSummary({ card }) {
  if (!card) return null;
  const focusRows = [];
  if (card.section === "methods") {
    for (const item of asArray(card.sampleDetails)) {
      focusRows.push({ label: item.group, text: String(item.count) });
    }
    for (const text of missingSampleDetails(card)) focusRows.push({ label: "Sample detail", text });
  }
  if (card.section === "introduction") {
    if (card.studyPurpose) focusRows.push({ label: "Purpose", text: card.studyPurpose, muted: false });
    if (card.studyHypothesis) focusRows.push({ label: "Hypothesis", text: card.studyHypothesis, muted: Boolean(card.studyHypothesisMuted) });
  }
  if (card.section === "results" && card.centralFinding) {
    focusRows.push({ label: "Central finding", text: card.centralFinding, muted: false });
  }
  const visibleFocusRows = distinctOverviewRows(focusRows, card.summary);
  return (
    <article className="executive-section">
      <h4>{card.label}{card.fromSource && <span className="source-note">Evidence excerpt</span>}</h4>
      {card.summary && <p>{card.summary}</p>}
      {asArray(card.terms).length > 0 && (
        <dl className="reading-notes">
          {card.terms.map(({ term, explanation }) => (
            <div key={term}><dt>{term}</dt>{" "}<dd>{explanation}</dd></div>
          ))}
        </dl>
      )}
      {visibleFocusRows.length > 0 && (
        <dl className="executive-section-focus">
          {visibleFocusRows.map((row) => (
            <div key={row.text} className={row.muted ? "muted" : ""}>
              <dt>{row.label}</dt>
              <dd>{row.text}</dd>
            </div>
          ))}
        </dl>
      )}
    </article>
  );
}

// Preserve explicitly supplied fields from legacy reports. A general finding
// can describe prior work, so it must never supply a study's primary result.
function buildExecutiveBriefRows(report) {
  const first = (...values) => values.map((value) => cleanSectionLine(value)).find(Boolean);
  return distinctOverviewRows([
    { label: "Study Purpose", text: first(report?.study_purpose, report?.purpose, report?.objective,
      report?.research_question, report?.aim) },
    { label: "Study Hypothesis", text: first(report?.study_hypothesis, report?.hypothesis, report?.central_hypothesis) },
    { label: "Central Finding", text: first(report?.central_finding, report?.main_finding, report?.primary_finding) },
  ]);
}

function executiveBriefRowMap(rows) {
  const out = new Map();
  asArray(rows).forEach((row) => {
    const key = String(row?.label || "").trim().toLowerCase();
    const text = cleanExecutiveText(row?.text || "");
    if (!key || !text) return;
    out.set(key, { text, muted: Boolean(row?.muted) });
  });
  return out;
}

function addFocusRowsToExecutiveCards(cards, briefRows) {
  if (!Array.isArray(cards) || cards.length === 0) return [];
  const focus = executiveBriefRowMap(briefRows);
  const purpose = focus.get("study purpose");
  const hypothesis = focus.get("study hypothesis");
  const centralFinding = focus.get("central finding");
  return cards.map((card) => {
    if (!card || typeof card !== "object") return card;
    if (card.section === "introduction") {
      return {
        ...card,
        studyPurpose: card.studyPurpose || purpose?.text || "",
        studyHypothesis: card.studyHypothesis || hypothesis?.text || "",
        studyHypothesisMuted: !card.studyHypothesis && Boolean(hypothesis?.muted),
      };
    }
    if (card.section === "results") {
      return {
        ...card,
        centralFinding: card.centralFinding || centralFinding?.text || "",
      };
    }
    return card;
  });
}

function sourceBadgeLabels(anchors, maxItems = 2) {
  return asArray(anchors)
    .map((anchor) => formatEvidenceRef(anchor) || String(anchor || "").trim())
    .filter(Boolean)
    .slice(0, maxItems);
}

function groupPrefixedSectionLines(lines) {
  const groups = new Map();
  for (const rawLine of asArray(lines)) {
    const line = cleanSectionLine(rawLine);
    if (!line) continue;
    const match = line.match(/^\s*(Introduction|Methods?|Results?|Discussion|Conclusion|Summary)\s*:\s*(.+)$/i);
    const key = normalizeExecutiveSectionKey(match?.[1] || "overview") || "overview";
    const label = EXECUTIVE_SECTION_LABELS[key] || "Overview";
    const text = cleanExecutiveText(match?.[2] || line);
    if (!text) continue;
    if (!groups.has(key)) groups.set(key, { section: key, label, lines: [] });
    groups.get(key).lines.push(text);
  }
  const ordered = EXECUTIVE_SECTION_ORDER
    .map((key) => groups.get(key))
    .filter(Boolean);
  for (const [key, group] of groups.entries()) {
    if (!EXECUTIVE_SECTION_ORDER.includes(key)) ordered.push(group);
  }
  return ordered.map((group) => ({
    ...group,
    lines: keepUniqueByNearDuplicate(group.lines, 5),
  }));
}

function humanizeKey(key) {
  return String(key || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function formatQualityFlag(flag) {
  return humanizeKey(String(flag || ""));
}

function canonicalText(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();
}

function canonicalStatementKey(value) {
  const cleaned = cleanSectionLine(String(value || ""))
    .toLowerCase()
    .replace(/\.\.\./g, " ");
  const tokens = cleaned.match(CANONICAL_STATEMENT_TOKEN_RE) || [];
  return tokens.join(" ").trim();
}

function areNearDuplicateLines(left, right) {
  const a = canonicalStatementKey(left);
  const b = canonicalStatementKey(right);
  if (!a || !b) return false;
  if (a.includes(b) || b.includes(a)) return true;

  const aTokens = a.split(" ").filter(Boolean);
  const bTokens = b.split(" ").filter(Boolean);
  if (aTokens.length === 0 || bTokens.length === 0) return false;

  const minLen = Math.min(aTokens.length, bTokens.length);
  if (minLen >= 10) {
    let prefixMatches = 0;
    for (let i = 0; i < minLen; i += 1) {
      if (aTokens[i] !== bTokens[i]) break;
      prefixMatches += 1;
    }
    if (prefixMatches / minLen >= 0.86) return true;
  }

  const aSet = new Set(aTokens);
  const bSet = new Set(bTokens);
  let intersection = 0;
  aSet.forEach((token) => {
    if (bSet.has(token)) intersection += 1;
  });
  if (intersection <= 0) return false;
  const overlapMax = intersection / Math.max(aSet.size, bSet.size);
  const overlapMin = intersection / Math.max(1, Math.min(aSet.size, bSet.size));
  return overlapMax >= 0.82 || (overlapMin >= 0.9 && overlapMax >= 0.56);
}

function keepUniqueByNearDuplicate(lines, maxItems = 20) {
  const out = [];
  const seen = [];
  for (const line of asArray(lines)) {
    const text = String(line || "").trim();
    if (!text) continue;
    const key = canonicalStatementKey(text);
    if (!key) continue;
    if (seen.some((existing) => areNearDuplicateLines(existing, key))) continue;
    seen.push(key);
    out.push(text);
    if (out.length >= maxItems) break;
  }
  return out;
}

function categoryTokens(value) {
  return String(value || "")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function uniqueLines(lines, maxItems = 20) {
  const out = [];
  const seen = new Set();
  for (const line of asArray(lines)) {
    const text = String(line || "").trim();
    if (!text) continue;
    const key = canonicalText(text);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(text);
    if (out.length >= maxItems) break;
  }
  return out;
}

function normalizeTablePreview(preview) {
  if (!preview || typeof preview !== "object") return null;
  const columns = asArray(preview.columns).map((value) => String(value));
  const rows = asArray(preview.rows)
    .filter((row) => Array.isArray(row))
    .map((row) => row.map((value) => String(value)));
  if (columns.length === 0 && rows.length === 0) return null;
  const totalRows = Number(preview.total_rows);
  const totalCols = Number(preview.total_cols);
  return {
    columns,
    rows,
    totalRows: Number.isFinite(totalRows) ? totalRows : rows.length,
    totalCols: Number.isFinite(totalCols) ? totalCols : columns.length,
  };
}

function compactTablePreview(preview, maxRows = 8, maxCols = 8) {
  const normalized = normalizeTablePreview(preview);
  if (!normalized) return null;
  return {
    ...normalized,
    columns: normalized.columns.slice(0, maxCols),
    rows: normalized.rows.slice(0, maxRows).map((row) => row.slice(0, maxCols)),
  };
}

function firstNumber(value) {
  const match = String(value || "").match(/(\d+)/);
  return match ? Number(match[1]) : Number.POSITIVE_INFINITY;
}

function mediaOrderKey(item, kind = "figure") {
  const roman = kind === "table" && String(item?.caption || "").match(/^\s*Table\s+([IVX]+)\b/i);
  if (roman && /^(?:X{0,3})(?:IX|IV|V?I{0,3})$/i.test(roman[1])) {
    const values = [...roman[1].toUpperCase()].map(ch => ({ I: 1, V: 5, X: 10 })[ch]);
    const ordinal = values.reduce((sum, v, i) => sum + (v < values[i + 1] ? -v : v), 0);
    return [0, ordinal, "", 0, roman[1]];
  }
  const candidates = [
    String(item?.[kind === "table" ? "table_id" : "figure_id"] || "").trim(),
    String(item?.anchor || "").trim(),
    String(item?.caption || "").trim(),
  ].filter(Boolean);
  const patterns = kind === "table"
    ? [/\btable\b\s*[_:\s-]*(s?\d+)([a-z]?)/i, /(?:\bfig(?:ure)?\b|^f)\s*[_:\s-]*(s?\d+)([a-z]?)/i]
    : [/(?:\bfig(?:ure)?\b|^f)\s*[_:\s-]*(s?\d+)([a-z]?)/i, /\btable\b\s*[_:\s-]*(s?\d+)([a-z]?)/i];
  for (let idx = 0; idx < candidates.length; idx += 1) {
    const candidate = candidates[idx];
    for (const pattern of patterns) {
      const match = candidate.match(pattern);
      if (!match) continue;
      const raw = String(match[1] || "").toUpperCase();
      const suffix = String(match[2] || "").toLowerCase();
      const suppPenalty = raw.startsWith("S") ? 1 : 0;
      const digitsMatch = raw.match(/(\d+)/);
      const number = digitsMatch ? Number(digitsMatch[1]) : Number.POSITIVE_INFINITY;
      return [suppPenalty, number, suffix || "", idx, candidate.toLowerCase()];
    }
  }
  const fallback = String(item?.anchor || item?.caption || "").toLowerCase();
  const chunk = Number(item?.chunk_id || Number.POSITIVE_INFINITY);
  return [99, chunk, "", 99, fallback];
}

function sortMediaItems(items, kind = "figure") {
  const enriched = asArray(items).map((item, idx) => ({
    item,
    idx,
    key: mediaOrderKey(item, kind),
  }));
  enriched.sort((left, right) => {
    const keyCmp = compareAnchorKeys(left.key, right.key);
    if (keyCmp !== 0) return keyCmp;
    return left.idx - right.idx;
  });
  return enriched.map((entry) => entry.item);
}

function extractAnchorFromLine(line) {
  const text = String(line || "");
  const matches = [...text.matchAll(/\[([^\]]+)\]/g)];
  if (matches.length === 0) return "";
  return String(matches[matches.length - 1][1] || "").trim();
}

function anchorSortKey(anchor) {
  const value = String(anchor || "").toLowerCase().trim();
  if (!value) return [99, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, ""];

  if (value.startsWith("section:")) {
    const parts = value.split(":");
    const sectionIndex = firstNumber(parts[parts.length - 1]);
    const subsectionIndex = firstNumber(parts[parts.length - 2]);
    return [0, subsectionIndex, sectionIndex, value];
  }
  if (value.startsWith("figure:page_")) {
    return [1, firstNumber(value), Number.POSITIVE_INFINITY, value];
  }
  if (value.startsWith("figure:")) {
    return [2, firstNumber(value), Number.POSITIVE_INFINITY, value];
  }
  if (value.startsWith("table:")) {
    return [3, firstNumber(value), Number.POSITIVE_INFINITY, value];
  }
  if (value.startsWith("supp")) {
    return [4, firstNumber(value), Number.POSITIVE_INFINITY, value];
  }
  return [8, firstNumber(value), Number.POSITIVE_INFINITY, value];
}

function compareAnchorKeys(left, right) {
  for (let idx = 0; idx < Math.max(left.length, right.length); idx += 1) {
    const a = left[idx];
    const b = right[idx];
    if (a === b) continue;
    if (a < b) return -1;
    if (a > b) return 1;
  }
  return 0;
}

function orderLinesForFlow(lines, maxItems = 20) {
  const unique = uniqueLines(lines, Math.max(maxItems * 2, maxItems));
  const enriched = unique.map((line, idx) => {
    const anchor = extractAnchorFromLine(line);
    return { line, idx, key: anchorSortKey(anchor) };
  });
  enriched.sort((left, right) => {
    const anchorCmp = compareAnchorKeys(left.key, right.key);
    if (anchorCmp !== 0) return anchorCmp;
    return left.idx - right.idx;
  });
  return enriched.map((item) => item.line).slice(0, maxItems);
}

function methodCategoryRank(line) {
  const match = String(line || "").match(/^\[([^\]]+)\]/);
  const category = match ? String(match[1]).toLowerCase().trim() : "";
  const order = ["methods", "stats", "clinical", "limitations", "ethics", "reproducibility"];
  const idx = order.indexOf(category);
  return idx >= 0 ? idx : order.length + 1;
}

function orderMethodLines(lines, maxItems = 24) {
  const unique = uniqueLines(lines, Math.max(maxItems * 2, maxItems));
  const enriched = unique.map((line, idx) => {
    const anchor = extractAnchorFromLine(line);
    return {
      line,
      idx,
      categoryRank: methodCategoryRank(line),
      anchorKey: anchorSortKey(anchor),
    };
  });
  enriched.sort((left, right) => {
    if (left.categoryRank !== right.categoryRank) {
      return left.categoryRank - right.categoryRank;
    }
    const anchorCmp = compareAnchorKeys(left.anchorKey, right.anchorKey);
    if (anchorCmp !== 0) return anchorCmp;
    return left.idx - right.idx;
  });
  return enriched.map((item) => item.line).slice(0, maxItems);
}

const METHOD_DISPLAY_SIGNAL_RE =
  /\b(method|methods|survey|respondents?|sample|population|adults aged|noninstitutionalized|civilian|data source|source:|samhsa|nsduh|national survey|gad-7|screening tool|score|scale|instrument|measure|questionnaire|protocol|statistical|model|covariate|adjusted|weighted|confidence interval|fpl|federal poverty level)\b/i;
const METHOD_DISPLAY_LEAK_RE =
  /\b(did not differ significantly|differed significantly|was lower than|were lower than|was higher than|were higher than|increased from|decreased from|varied by|more likely than|less likely than|had moderate or severe symptoms|engaged in binge|engaged in heavy drinking|misused prescription|misuse of prescription|percentages? (?:were|was|did)|\d+(?:\.\d+)?%\s+vs\.?)\b/i;
const METHOD_DISPLAY_NOTE_ONLY_RE =
  /\b(?:mutually exclusive|could be of any race|calculated as a percentage of the u\.s\.?|center for behavioral health statistics and quality)/i;
const METHOD_DISPLAY_FRAGMENT_RE = /^\s*(?:was|were|is|are|been|being|and|or|but|vs\.?|\d+(?:\.\d+)?\s*%?\)|\))/i;

function isStrictMethodDisplayLine(line) {
  const text = cleanSectionLine(line);
  if (!text) return false;
  if (METHOD_DISPLAY_FRAGMENT_RE.test(text)) return false;
  if (METHOD_DISPLAY_LEAK_RE.test(text)) return false;
  if (METHOD_DISPLAY_NOTE_ONLY_RE.test(text)) return false;
  if (/\b(?:race|ethnic|hispanic|latino|asian|nhpi|aian)\b/i.test(text) && !/\b(covariate|adjust|model|stratif|sample|survey|respondent|classification|categor)/i.test(text)) {
    return false;
  }
  return METHOD_DISPLAY_SIGNAL_RE.test(text);
}

function buildSectionOverview(title, lines) {
  const count = asArray(lines).length;
  if (count === 0) return "";
  const ordered = asArray(lines);
  const firstAnchor = extractAnchorFromLine(ordered[0]);
  const lastAnchor = extractAnchorFromLine(ordered[ordered.length - 1]);
  const anchorPart =
    firstAnchor && lastAnchor
      ? ` from ${firstAnchor} to ${lastAnchor}`
      : firstAnchor
        ? ` starting at ${firstAnchor}`
        : "";
  return `${title} overview: ${count} ordered point${count === 1 ? "" : "s"}${anchorPart}.`;
}

function normalizeSectionBucket(value) {
  const text = String(value || "").toLowerCase().trim();
  if (!text) return "";
  if (/(conclusion|concluding|summary)/.test(text)) return "conclusion";
  if (/(discussion|interpretation|implication|limitations?)/.test(text)) return "discussion";
  if (/(intro|background|objective|aim|rationale|hypoth)/.test(text)) return "introduction";
  if (
    /(results?|finding|outcome|associated|revealed|identified|demonstrated|show(?:ed|s)|effect|dysconnectivity|hyperconnectivity)/.test(
      text
    )
  ) {
    return "results";
  }
  if (/(method|materials|participants|procedure|statistical|analysis|acquisition|design|sample)/.test(text)) return "methods";
  return "";
}

function sectionBucketFromAnchor(anchor) {
  const value = String(anchor || "").trim();
  if (!value) return "";
  const lower = value.toLowerCase();
  if (lower.startsWith("section:")) {
    const parts = value.split(":");
    const sectionName = parts.length > 2 ? parts.slice(1, -1).join(":") : parts[1] || "";
    return normalizeSectionBucket(sectionName);
  }
  if (lower.startsWith("figure:") || lower.startsWith("table:")) return "results";
  if (/^f\d+[a-z]?$/i.test(value) || /^t\d+[a-z]?$/i.test(value)) return "results";
  if (lower.startsWith("supp")) return "results";
  return "";
}

function sectionBucketFromLine(line) {
  const anchorBucket = sectionBucketFromAnchor(extractAnchorFromLine(line));
  if (anchorBucket) return anchorBucket;
  const text = String(line || "").toLowerCase();
  if (!text) return "";
  if (/\b(conclusion|conclude|in summary|overall)\b/.test(text)) return "conclusion";
  if (/\b(discussion|implication|interpretation|contextualize|limitation)\b/.test(text)) return "discussion";
  if (/\b(introduction|background|objective|aim|hypothesis)\b/.test(text)) return "introduction";
  if (
    /\b(result|finding|observed|showed|significant|association|effect|revealed|identified|demonstrated|connectivity pattern)\b/.test(
      text
    )
  ) {
    return "results";
  }
  if (
    /\b(method|materials|participants|procedure|statistical analysis|model|dataset|scanner|covariate|mdmr was used)\b/.test(
      text
    )
  ) {
    return "methods";
  }
  return "";
}

function clampViewerZoom(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 1;
  return Math.max(0.25, Math.min(4, numeric));
}

function failureNextStep(message, provider = "") {
  const reason = String(message || "").toLowerCase();
  if (/grobid/.test(reason)) {
    return "Check that GROBID and Docker are ready, then submit a new run.";
  }
  if (/publisher blocked|could not resolve a pdf|access-restricted|downloadable pdf/.test(reason)) {
    return "Choose From Upload and select the main PDF.";
  }
  if (/local model|local text.analysis|local gpu|llama[._-]?cpp|gguf|metal device/.test(reason)) {
    return "Review local model and GPU diagnostics, then rerun analysis.";
  }
  if (provider === "openai" || reason.includes("openai")) {
    if (/usage guardrail|spending limit|budget|quota/.test(reason)) {
      return "Check the OpenAI usage limits before rerunning analysis.";
    }
    if (/rejected the project key|invalid api key|api_key|http 401|missing project key/.test(reason)) {
      return "Check the OpenAI project key and its expiry before rerunning analysis.";
    }
  }
  return "Review the failure reason and run diagnostics before rerunning analysis.";
}

function rerunGuidance(summary, provider) {
  if (summary?.report_status !== "failed") {
    return "This older report lacks section-level evidence. Rerun analysis to update it.";
  }
  return failureNextStep(summary.executive_summary, provider);
}

async function fetchJobRow(jobId) {
  const job = await fetchJob(jobId);
  const id = Number(job?.job_id || job?.id);
  if (id !== jobId) throw new Error("The returned job did not match the requested job.");
  return { ...job, job_id: id, source_kind: job.source_kind || job.source_type || "unknown" };
}

export default function App() {
  const reportDeepLinkRef = useRef(readReportDeepLinkParams());
  const reportDeepLinkLoadedRef = useRef(false);
  const [workflowStep, setWorkflowStep] = useState("select_source");
  const [nextStepText, setNextStepText] = useState(
    "Choose a main PDF or enter a URL or DOI."
  );

  const [sourceMode, setSourceMode] = useState("upload");
  const [url, setUrl] = useState("");
  const [doi, setDoi] = useState("");
  const [mainFile, setMainFile] = useState(null);
  const [supplementFiles, setSupplementFiles] = useState([]);

  const [validation, setValidation] = useState({
    valid: null,
    message: "Choose a source to validate.",
  });

  const [statusPayload, setStatusPayload] = useState(null);
  const [backendReady, setBackendReady] = useState(false);
  const [connectionState, setConnectionState] = useState("starting");
  const [connectionAttempt, setConnectionAttempt] = useState(0);

  const [jobs, setJobs] = useState([]);
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [missingJobId, setMissingJobId] = useState(null);
  const selectedJob = useMemo(
    () => jobs.find((item) => item.job_id === selectedJobId) || null,
    [jobs, selectedJobId]
  );

  const [loadedReport, setLoadedReport] = useState(null);
  const currentReport = selectedJob?.status === "completed"
    && loadedReport?.jobId === selectedJob.job_id
    && loadedReport?.documentId === selectedJob.document_id ? loadedReport : null;
  const reportSummary = currentReport?.summary;
  const reportPayload = reportSummary?.report_status === "ready" ? currentReport.full : null;
  const documentMedia = reportPayload ? currentReport.media : null;
  const mediaError = reportPayload ? currentReport.mediaError : "";
  const savedDiagnostics = currentReport?.full?.analysis_diagnostics
    || currentReport?.full?.summary_json?.analysis_diagnostics;
  const reportDiagnostics = savedDiagnostics?.diagnostics || savedDiagnostics;
  const reportProvider = reportDiagnostics?.provider;
  const [detailViewOpen, setDetailViewOpen] = useState(false);
  const [detailViewExpanded, setDetailViewExpanded] = useState(false);
  const [detailTextZoom, setDetailTextZoom] = useState(1);
  const [detailModalSize, setDetailModalSize] = useState(1);
  const [detailModalOffset, setDetailModalOffset] = useState({ x: 0, y: 0 });
  const [assetViewer, setAssetViewer] = useState(null);

  const [submitBusy, setSubmitBusy] = useState(false);
  const [loadBusy, setLoadBusy] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [saveBusy, setSaveBusy] = useState(false);
  const [reportSaved, setReportSaved] = useState(false);
  const [runtimeInfo, setRuntimeInfo] = useState(null);
  const [lastError, setLastError] = useState("");

  const [eventBar, setEventBar] = useState({ level: "info", text: "Connecting to PaperEval…", ts: nowLabel() });
  const [eventHistory, setEventHistory] = useState([]);

  const lastRuntimeSinceRef = useRef(null);
  const eventDedupeRef = useRef(new Map());
  const selectedJobIdRef = useRef(null);
  const reportRequestRef = useRef(0);
  const reportAttemptRef = useRef(null);
  const jobRefreshRef = useRef(0);
  const deepLinkWaitingNotifiedRef = useRef(false);
  const jobStatusCacheRef = useRef(new Map());
  const mainFileInputRef = useRef(null);
  const supplementsInputRef = useRef(null);

  const processing = statusPayload?.processing || {};
  const inflight = Number(processing.inflight || 0);
  const workerCapacity = Number(processing.worker_capacity || 1);
  const runtimeBuild =
    statusPayload?.runtime_build && typeof statusPayload.runtime_build === "object"
      ? statusPayload.runtime_build
      : {};
  const runtimeCommit = String(runtimeBuild.git_commit || "").trim() || "unknown";
  const runtimeDirty = Boolean(runtimeBuild.git_dirty);
  const runtimeVersion = String(runtimeBuild.app_version || "").trim();
  const runtimeBuiltAtRaw = String(runtimeBuild.build_timestamp || "").trim();
  const runtimeCmdFingerprint = String(runtimeInfo?.backend_command_fingerprint || "").trim();
  const runtimeSourceRoot = String(runtimeBuild.source_root || "").trim() || String(runtimeInfo?.run_dir || "").trim();
  const runtimeBuiltAt = runtimeBuiltAtRaw ? formatEtDateTime(runtimeBuiltAtRaw) : "";
  const runtimeBuiltAtLabel = runtimeBuiltAt && runtimeBuiltAt !== "-" ? runtimeBuiltAt : "";
  const runtimeStartedAt = formatEtDateTime(runtimeInfo?.backend_started_at);
  const runtimeStartedLabel = runtimeStartedAt && runtimeStartedAt !== "-" ? runtimeStartedAt : "unknown";
  const runtimeVersionLabel = runtimeVersion ? `v${runtimeVersion}` : "version-unknown";
  const runtimeLineVersion = runtimeBuiltAtLabel
    ? `${runtimeVersionLabel} (${runtimeBuiltAtLabel})`
    : `${runtimeVersionLabel} (${shortToken(runtimeCommit, 10)}${runtimeDirty ? "*" : ""})`;
  const runtimeMarkerLine = [
    "Runtime",
    runtimeLineVersion,
    "|",
    runtimeInfo?.startup_state === "backend_attached" ? "connected to existing server" : runtimeInfo ? `started ${runtimeStartedLabel}` : "Web",
  ].join(" ");
  const runtimeMarkerTitle = [
    `Build marker: ${String(runtimeBuild.build_marker || "unknown")}`,
    `Git commit: ${runtimeCommit}${runtimeDirty ? " (dirty)" : ""}`,
    `Build timestamp: ${runtimeBuiltAtLabel || "unknown"}`,
    `Command fingerprint: ${runtimeCmdFingerprint || "unknown"}`,
    `Source root: ${runtimeSourceRoot || "unknown"}`,
    `Backend started: ${runtimeStartedLabel}`,
  ].join(" | ");

  const isHosted = statusPayload?.provider === "openai";
  const canSubmit = backendReady && validation.valid && !submitBusy && (!isHosted || statusPayload.provider_ready);
  const canLoadReport = selectedJob?.status === "completed" && !loadBusy && !saveBusy && backendReady;
  const isPaused = Boolean(processing.paused);
  const validationClass =
    validation.valid === true ? "ok" : validation.valid === false ? "bad" : "neutral";
  const structuredSummary =
    reportPayload?.summary_json && typeof reportPayload.summary_json === "object"
      ? reportPayload.summary_json
      : null;
  const executiveParagraphs = splitParagraphs(
    stripConfidenceTag(structuredSummary?.executive_summary || reportPayload?.summary || "")
  );
  const executiveSectionCards = executiveSectionsFromSummary(
    structuredSummary,
    structuredSummary?.executive_summary || reportPayload?.summary || ""
  );
  const executiveOverviewText = executiveSectionCards.length > 0
    ? `${executiveSectionCards.length} section${executiveSectionCards.length === 1 ? "" : "s"} summarized from extracted evidence.`
    : "";
  const keyFindingLines = orderLinesForFlow(listLines(structuredSummary?.key_findings), 20);
  const executiveBriefRows = buildExecutiveBriefRows(structuredSummary);
  const displayExecutiveSectionCards = addFocusRowsToExecutiveCards(executiveSectionCards, executiveBriefRows);
  const methodsCardLines = orderLinesForFlow(
    keepUniqueByNearDuplicate(listLines(reportSummary?.methods_card).map((line) => cleanSectionLine(line)), 16),
    8
  );
  const sectionsCardLines = orderLinesForFlow(
    keepUniqueByNearDuplicate(listLines(reportSummary?.sections_card).map((line) => cleanSectionLine(line)), 24),
    12
  );
  const scientificDetailLines = orderLinesForFlow(
    keepUniqueByNearDuplicate(
      (Array.isArray(reportSummary?.scientific_card)
        ? listLines(reportSummary.scientific_card)
        : asArray(structuredSummary?.scientific_details).map((item) => toDisplayLine(item)))
        .map((line) => String(line || "").trim())
        .filter(Boolean),
      28
    ),
    12
  );
  const sectionSnapshotGroups = groupPrefixedSectionLines(sectionsCardLines);
  const reportFailed = reportSummary?.report_status === "failed";
  const rerunRecommended = Boolean(reportSummary?.rerun_recommended);
  const activeProvider = statusPayload?.provider || "";
  const reportWarnings = asArray(reportSummary?.report_warnings)
    .map((item) => String(item || "").trim())
    .filter(Boolean);
  const reportCapabilities = reportSummary?.report_capabilities && typeof reportSummary.report_capabilities === "object"
    ? reportSummary.report_capabilities
    : {};
  const reportValidity =
    asObject(reportSummary?.report_validity) ||
    asObject(reportDiagnostics?.run_validity) ||
    null;
  const reportValidityReasons = asArray(reportValidity?.reasons)
    .map((item) => String(item || "").trim())
    .filter(Boolean)
    .slice(0, 6);
  const reportValidityWarnings = asArray(reportValidity?.warning_reasons)
    .map((item) => String(item || "").trim())
    .filter(Boolean)
    .slice(0, 4);
  const reportModelUsage = asObject(reportDiagnostics?.model_usage);
  const reportOpenAiUsage = asObject(reportDiagnostics?.openai_usage);
  const reportMultimodalQuality = asObject(reportDiagnostics?.multimodal_quality);
  const reportMultimodalTotals = asObject(reportMultimodalQuality?.totals) || {};
  const reportMultimodalFlags = asArray(reportMultimodalQuality?.quality_flags)
    .map((flag) => String(flag || "").trim())
    .filter(Boolean);
  const reportMultimodalByModality = asObject(reportMultimodalQuality?.by_modality) || {};
  const reportPromptBudget = asObject(reportDiagnostics?.prompt_budget_diagnostics);
  const reportPromptBudgetTotals = asObject(reportPromptBudget?.totals) || {};
  const reportPromptBudgetFlags = asArray(reportPromptBudget?.quality_flags)
    .map((flag) => String(flag || "").trim())
    .filter(Boolean);
  const reportPromptBudgetByModality = asObject(reportPromptBudget?.by_modality) || {};
  const reportLatencyProfile =
    asObject(reportSummary?.latency_profile) ||
    asObject(reportPayload?.latency_profile) ||
    asObject(savedDiagnostics?.latency_profile) ||
    asObject(reportDiagnostics?.latency_profile) ||
    null;
  const reportLatencyBottlenecks = asArray(reportLatencyProfile?.top_bottlenecks)
    .map((item) => asObject(item))
    .filter(Boolean)
    .slice(0, 3);
  const reportLatencyFlags = asArray(reportLatencyProfile?.quality_flags)
    .map((flag) => String(flag || "").trim())
    .filter(Boolean)
    .slice(0, 4);
  const reportLatencyPromptTotals = asObject(reportLatencyProfile?.prompt_totals) || {};
  const reportSynthesisEvidencePlan =
    asObject(structuredSummary?.section_diagnostics?.synthesis_evidence_plan) ||
    asObject(reportDiagnostics?.section_diagnostics?.synthesis_evidence_plan) ||
    null;
  const reportEvidencePacketCoverage =
    asObject(structuredSummary?.evidence_packet_coverage) ||
    asObject(structuredSummary?.section_diagnostics?.evidence_packet_coverage) ||
    asObject(reportDiagnostics?.section_diagnostics?.evidence_packet_coverage) ||
    null;
  const evidenceCoverageBySection = countEntries(reportEvidencePacketCoverage?.by_section, 5);
  const evidenceCoverageByModality = countEntries(reportEvidencePacketCoverage?.by_modality, 4);
  const evidenceCoverageByDetailType = countEntries(reportEvidencePacketCoverage?.by_detail_type, 7);
  const evidenceCoverageMissingSections = asArray(reportEvidencePacketCoverage?.missing_core_sections)
    .map((item) => String(item || "").trim())
    .filter(Boolean)
    .slice(0, 6);
  const evidenceCoverageQualityFlags = asArray(reportEvidencePacketCoverage?.quality_flags)
    .map((item) => String(item || "").trim())
    .filter(Boolean)
    .slice(0, 6);
  const synthesisPlanCounts = asObject(reportSynthesisEvidencePlan?.selected_detail_counts) || {};
  const synthesisPlanByModality = countEntries(synthesisPlanCounts.by_modality, 4);
  const synthesisPlanBySection = countEntries(synthesisPlanCounts.by_section, 5);
  const synthesisPlanByDetailType = countEntries(synthesisPlanCounts.by_detail_type, 7);
  const synthesisPlanSectionInputs = countEntries(reportSynthesisEvidencePlan?.section_input_counts, 5);
  const synthesisPlanGuidance = asArray(reportSynthesisEvidencePlan?.guidance)
    .map((item) => String(item || "").trim())
    .filter(Boolean)
    .slice(0, 4);
  const synthesisPlanQualityFlags = asArray(reportSynthesisEvidencePlan?.quality_flags)
    .map((item) => String(item || "").trim())
    .filter(Boolean)
    .concat(
      asArray(reportSummary?.synthesis_quality_flags)
        .map((item) => String(item || "").trim())
        .filter(Boolean)
    )
    .filter((item, index, all) => all.indexOf(item) === index)
    .slice(0, 6);
  const synthesisPlanCriticalMissingSlots = asArray(
    reportSynthesisEvidencePlan?.critical_missing_focus_slots ||
      reportSummary?.critical_missing_focus_slots
  )
    .map((slot) => asObject(slot))
    .filter(Boolean)
    .map((slot, index) => ({
      id: String(slot.slot_key || slot.label || index),
      label: String(slot.label || humanizeKey(slot.slot_key) || `Missing Focus ${index + 1}`),
      reason: String(slot.reason || "").trim(),
    }))
    .slice(0, 6);
  const synthesisPlanFocusSlots = normalizeFocusSlots(reportSynthesisEvidencePlan?.focus_slots);
  const synthesisPlanFoundSlots = synthesisPlanFocusSlots.filter((slot) => slot.status === "found").slice(0, 6);
  const synthesisPlanMissingSlots = synthesisPlanFocusSlots.filter((slot) => slot.status === "missing").slice(0, 5);
  const modalityEntries =
    structuredSummary?.modalities && typeof structuredSummary.modalities === "object"
      ? Object.entries(structuredSummary.modalities)
      : [];
  const rawDiscrepancies = asArray(structuredSummary?.discrepancies)
    .filter((item) => item && typeof item === "object")
    .filter((item) => isEvidenceBackedDiscrepancy(item));
  const discrepancyLines = rawDiscrepancies.length > 0
    ? orderLinesForFlow(
      rawDiscrepancies
        .slice()
        .sort((left, right) => {
          const order = { high: 0, medium: 1, low: 2 };
          const leftRank = order[String(left?.severity || "medium").toLowerCase()] ?? 1;
          const rightRank = order[String(right?.severity || "medium").toLowerCase()] ?? 1;
          if (leftRank !== rightRank) return leftRank - rightRank;
          return 0;
        })
        .map((item) => formatDiscrepancyLine(item)),
      24
    )
    : orderLinesForFlow(
      listLines(asArray(structuredSummary?.discrepancies).filter((item) => typeof item !== "object")),
      24
    );
  const methodsStrengthLines = orderLinesForFlow(listLines(structuredSummary?.methods_strengths), 24);
  const methodsWeaknessLines = orderLinesForFlow(listLines(structuredSummary?.methods_weaknesses), 24);
  const reproducibilityLines = orderLinesForFlow(
    listLines(structuredSummary?.reproducibility_ethics || structuredSummary?.reproducibility_and_ethics),
    16
  );
  const uncertaintyLines = orderLinesForFlow(
    listLines(structuredSummary?.uncertainty_gaps || structuredSummary?.uncertainty_and_gaps).map((line) =>
      clarifyUncertaintyLine(line)
    ),
    20
  );
  const paperMeta =
    structuredSummary?.paper_meta && typeof structuredSummary.paper_meta === "object"
      ? structuredSummary.paper_meta
      : structuredSummary?.paper_metadata && typeof structuredSummary.paper_metadata === "object"
        ? structuredSummary.paper_metadata
        : null;
  const paperMetaEntries = paperMeta
    ? Object.entries(paperMeta).filter(([, value]) => value !== null && value !== undefined && String(value) !== "")
    : [];
  const authorSummary = summarizeAuthorsForDisplay(paperMeta?.authors);
  const paperHeading = reportPayload && (
    <PaperHeading key={currentReport.jobId} meta={paperMeta} paper={reportPayload.document} authors={authorSummary} />
  );
  const apiRoot = useMemo(() => API_BASE.replace(/\/api\/?$/, ""), []);
  const toApiMediaUrl = (path) => {
    if (!path) return "";
    if (String(path).startsWith("http://") || String(path).startsWith("https://")) return String(path);
    return `${apiRoot}${String(path).startsWith("/") ? "" : "/"}${path}`;
  };
  const mediaFigures = asArray(documentMedia?.figures);
  const mediaTables = asArray(documentMedia?.tables);
  const tableLikeFigures = dedupeMediaItems(
    mediaFigures.filter((item) => !isSupplementMediaItem(item) && isTableLikeMediaItem(item))
  );
  const mainFigures = sortMediaItems(
    dedupeMediaItems(mediaFigures.filter((item) => !isSupplementMediaItem(item) && !isTableLikeMediaItem(item))),
    "figure"
  );
  const suppFigures = sortMediaItems(
    dedupeMediaItems(
      mediaFigures
        .filter((item) => isSupplementMediaItem(item))
        .concat(mediaTables.filter((item) => isSupplementMediaItem(item)))
    ),
    "figure"
  );
  const allTables = sortMediaItems(
    dedupeMediaItems(
      mediaTables
        .filter((item) => !isSupplementMediaItem(item))
        .concat(tableLikeFigures)
    ),
    "table"
  );
  const totalMediaAssets = mainFigures.length + suppFigures.length + allTables.length;
  const mediaOverview = totalMediaAssets > 0
    ? `Assets overview: ${totalMediaAssets} visual item${totalMediaAssets === 1 ? "" : "s"} grouped in reading order.`
    : "";
  const suppFigureExpectedRefs = asArray(structuredSummary?.coverage?.supp_figures?.expected_refs)
    .map((value) => formatEvidenceRef(value) || String(value || "").trim())
    .filter(Boolean);
  const suppTableExpectedRefs = asArray(structuredSummary?.coverage?.supp_tables?.expected_refs)
    .map((value) => formatEvidenceRef(value) || String(value || "").trim())
    .filter(Boolean);
  const suppExpectedRefs = keepUniqueByCanonical(
    suppFigureExpectedRefs.concat(suppTableExpectedRefs),
    48
  );
  const assetSections = [
    { title: "Tables", items: allTables },
    { title: "Figures", items: mainFigures },
    { title: "Supplementary Figures", items: suppFigures },
  ];

  const textModalityPackets = asArray(structuredSummary?.modalities?.text?.findings).filter(
    (item) => item && typeof item === "object"
  );
  const inferredMethodDetails = textModalityPackets
    .filter((item) => {
      const tokens = categoryTokens(item.category || "other");
      const preferred = ["methods", "stats", "reproducibility", "ethics", "limitations", "clinical"];
      return tokens.some((token) => preferred.includes(token));
    })
    .map((item) => {
      const statement = item.statement || item.summary || item.claim || item.result || "";
      const evidence = asArray(item.evidence_refs).slice(0, 5).join(", ");
      const tokens = categoryTokens(item.category || "other");
      const preferred = ["methods", "stats", "reproducibility", "ethics", "limitations", "clinical"];
      const normalizedCategory = tokens.find((token) => preferred.includes(token)) || String(item.category || "");
      const category = normalizedCategory ? `[${normalizedCategory}] ` : "";
      return `${category}${statement}${evidence ? ` [${evidence}]` : ""}`;
    });
  const methodologyDetailLines = orderMethodLines(
    asArray(structuredSummary?.methodology_details).map((item) => toDisplayLine(item)).concat(inferredMethodDetails),
    24
  );
  const discrepancyOverview = discrepancyLines.length > 0
    ? `Discrepancy review: ${discrepancyLines.length} potential item${discrepancyLines.length === 1 ? "" : "s"}. These are model-flagged checks and must be manually verified against the source paper before drawing conclusions.`
    : "";
  const methodsOverview = buildSectionOverview("Methods", methodologyDetailLines);
  const methodsStrengthOverview = buildSectionOverview("Method strengths", methodsStrengthLines);
  const methodsWeaknessOverview = buildSectionOverview("Method weaknesses", methodsWeaknessLines);
  const reproducibilityOverview = buildSectionOverview("Reproducibility and ethics", reproducibilityLines);
  const uncertaintyOverview = buildSectionOverview("Uncertainty and gaps", uncertaintyLines);
  const displayMethodologyLines = methodologyDetailLines.map((line) => stripMethodsLabel(line));
  const displayMethodStrengthLines = methodsStrengthLines.map((line) => stripMethodsLabel(line));
  const displayMethodWeaknessLines = methodsWeaknessLines.map((line) => stripMethodsLabel(line));
  const displayReproducibilityLines = reproducibilityLines.map((line) => stripMethodsLabel(line));
  const methodsCompactRows = asArray(structuredSummary?.methods_compact)
    .filter((slot) => slot && typeof slot === "object")
    .slice(0, 12)
    .map((slot) => ({
      line: formatCompactMethodLine(slot),
      status: String(slot.status || "not_found").toLowerCase(),
    }))
    .filter((row) => row.line);
  const methodsCompactRowsDisplay = [];
  const compactSeen = [];
  for (const row of methodsCompactRows) {
    if (!row?.line) continue;
    const key = canonicalStatementKey(row.line);
    if (!key) continue;
    if (compactSeen.some((existing) => areNearDuplicateLines(existing, key))) continue;
    compactSeen.push(key);
    methodsCompactRowsDisplay.push(row);
  }
  const showMethodsCompactNarrative = methodsCompactRowsDisplay.length > 0 && !Boolean(reportCapabilities.presentation_evidence);
  const sectionsCompactMap =
    structuredSummary?.sections_compact && typeof structuredSummary.sections_compact === "object"
      ? structuredSummary.sections_compact
      : null;
  const compactRowsForSection = (sectionKey, maxItems) =>
    asArray(sectionsCompactMap?.[sectionKey])
      .filter((slot) => slot && typeof slot === "object")
      .slice(0, maxItems)
      .map((slot) => ({
        line: formatCompactSectionLine(slot),
        status: String(slot.status || "not_found").toLowerCase(),
      }))
      .filter((row) => row.line);
  const introductionCompactRows = compactRowsForSection("introduction", 3);
  const resultsCompactRows = compactRowsForSection("results", 5);
  const discussionCompactRows = compactRowsForSection("discussion", 4);
  const conclusionCompactRows = compactRowsForSection("conclusion", 2);
  const hasCompactSections =
    introductionCompactRows.length > 0 ||
    resultsCompactRows.length > 0 ||
    discussionCompactRows.length > 0 ||
    conclusionCompactRows.length > 0;
  const figureModalityPackets = asArray(structuredSummary?.modalities?.figure?.findings).filter(
    (item) => item && typeof item === "object"
  );
  const tableModalityPackets = asArray(structuredSummary?.modalities?.table?.findings).filter(
    (item) => item && typeof item === "object"
  );
  const supplementModalityPackets = asArray(structuredSummary?.modalities?.supplement?.findings).filter(
    (item) => item && typeof item === "object"
  );
  const sectionBuckets = {
    introduction: [],
    methods: [],
    results: [],
    conclusion: [],
    discussion: [],
  };
  if (!hasCompactSections) {
    for (const packet of textModalityPackets) {
      const line = toDisplayLine(packet);
      if (!line) continue;
      const fromAnchor = sectionBucketFromAnchor(packet?.anchor);
      const fromCategory = normalizeSectionBucket(packet?.category);
      const fromText = sectionBucketFromLine(line);
      const bucket = fromAnchor || fromText || fromCategory || "";
      if (bucket && sectionBuckets[bucket]) {
        sectionBuckets[bucket].push(line);
      }
    }
  }
  const textDisplayLines = textModalityPackets.map((item) => toDisplayLine(item)).filter(Boolean);

  const introFallbackLines = textDisplayLines.filter((line) => isIntroLikeLine(line) && !isMethodLikeLine(line));
  const introSeedLines = textDisplayLines
    .slice(0, 8)
    .filter((line) => !isMethodLikeLine(line) && !isResultLikeLine(line));
  const introductionSectionLines = hasCompactSections
    ? introductionCompactRows.map((row) => row.line)
    : orderLinesForFlow(
      keepUniqueByCanonical(sectionBuckets.introduction.filter((line) => !isMethodLikeLine(line)).concat(introFallbackLines, introSeedLines), 32),
      14
    );

  const methodsCompactCandidateLines = Boolean(reportCapabilities.presentation_evidence)
    ? []
    : methodsCompactRowsDisplay.map((row) => row.line);
  const methodsCandidates = sectionBuckets.methods
    .concat(methodsCompactCandidateLines)
    .concat(displayMethodologyLines)
    .concat(displayMethodStrengthLines)
    .concat(displayMethodWeaknessLines)
    .filter((line) => {
      const bucket = sectionBucketFromLine(line);
      if (bucket === "results" && !isMethodLikeLine(line)) return false;
      return isMethodLikeLine(line) || bucket === "methods";
    });
  const methodsSectionLines = orderMethodLines(keepUniqueByNearDuplicate(methodsCandidates, 40), 24);

  const mediaResultLines = figureModalityPackets
    .map((item) => toDisplayLine(item))
    .concat(tableModalityPackets.map((item) => toDisplayLine(item)))
    .concat(supplementModalityPackets.map((item) => toDisplayLine(item)));

  const textResultLines = keepUniqueByCanonical(
    sectionBuckets.results
      .concat(textDisplayLines.filter((line) => isResultLikeLine(line)))
      .filter((line) => {
        const bucket = sectionBucketFromLine(line);
        if (bucket === "introduction" || bucket === "discussion" || bucket === "conclusion") return false;
        if (isMethodLikeLine(line) && !hasConcreteOutcomeDetail(line)) return false;
        return true;
      }),
    40
  );
  const mediaResultLinesQualified = keepUniqueByCanonical(
    mediaResultLines.filter((line) => !isGenericVisualNarration(line) || hasConcreteOutcomeDetail(line)),
    30
  );

  const resultsSectionLines = hasCompactSections
    ? resultsCompactRows.map((row) => row.line)
    : orderLinesForFlow(
      keepUniqueByCanonical(
        textResultLines
          .concat(mediaResultLinesQualified)
          .filter((line) => {
            const bucket = sectionBucketFromLine(line);
            if (bucket === "introduction" || bucket === "discussion" || bucket === "conclusion") return false;
            if (isMethodLikeLine(line) && !hasConcreteOutcomeDetail(line)) return false;
            return true;
          }),
        50
      ),
      30
    );

  const inferredConclusionLines = sectionBuckets.discussion
    .filter((line) => isConclusionLikeLine(line) && !isMethodLikeLine(line));
  const conclusionCandidates = sectionBuckets.conclusion
    .filter((line) => !isMethodLikeLine(line))
    .concat(inferredConclusionLines);
  const conclusionSectionLines = hasCompactSections
    ? conclusionCompactRows.map((row) => row.line)
    : orderLinesForFlow(keepUniqueByCanonical(conclusionCandidates, 20), 12);

  const discussionCandidates = sectionBuckets.discussion.filter((line) => {
      const bucket = sectionBucketFromLine(line);
      if (bucket === "methods" && !isConclusionLikeLine(line)) return false;
      return true;
    });
  const discussionSectionLines = hasCompactSections
    ? discussionCompactRows.map((row) => row.line)
    : orderLinesForFlow(
      keepUniqueByCanonical(discussionCandidates, 28),
      18
    );
  const introductionEmptyMessage =
    hasCompactSections
      ? "No introduction slots extracted."
      : sectionBuckets.introduction.length === 0
      ? "No explicit Introduction heading was detected in extracted text; showing best available background/objective lines."
      : "No introduction evidence extracted.";
  const conclusionEmptyMessage =
    hasCompactSections
      ? "No conclusion slots extracted."
      : sectionBuckets.conclusion.length === 0
      ? "No explicit Conclusion heading was detected in extracted text."
      : "No conclusion evidence extracted.";
  const introductionEvidenceLabels = sectionEvidenceLabels(introductionSectionLines);
  const methodsEvidenceLabels = sectionEvidenceLabels(methodsSectionLines);
  const resultsEvidenceLabels = sectionEvidenceLabels(resultsSectionLines);
  const conclusionEvidenceLabels = sectionEvidenceLabels(conclusionSectionLines);
  const discussionEvidenceLabels = sectionEvidenceLabels(discussionSectionLines);
  const backendSections =
    structuredSummary?.sections && typeof structuredSummary.sections === "object"
      ? structuredSummary.sections
      : null;
  const hasBackendSections = Boolean(backendSections);
  const useCompactSections = hasCompactSections && !hasBackendSections;
  const backendIntroduction = hasBackendSections ? backendSections?.introduction : null;
  const backendMethods = hasBackendSections ? backendSections?.methods : null;
  const backendResults = hasBackendSections ? backendSections?.results : null;
  const backendConclusion = hasBackendSections ? backendSections?.conclusion : null;
  const backendDiscussion = hasBackendSections ? backendSections?.discussion : null;
  const introductionDetailLines = hasBackendSections ? sectionBlockDisplayLines(backendIntroduction, { maxItems: 14 }) : [];
  const methodsDetailLines = hasBackendSections ? sectionBlockDisplayLines(backendMethods, { maxItems: 24 }) : [];
  const resultsDetailLines = hasBackendSections
    ? sectionBlockDisplayLines(backendResults, { maxItems: 30, resultsMode: true })
    : [];
  const conclusionDetailLines = hasBackendSections ? sectionBlockDisplayLines(backendConclusion, { maxItems: 12 }) : [];
  const discussionDetailLines = hasBackendSections ? sectionBlockDisplayLines(backendDiscussion, { maxItems: 18 }) : [];

  const introductionDisplayLines = useCompactSections
    ? mergeCompactWithDetailLines(introductionSectionLines, introductionDetailLines, { maxItems: 10, extraLimit: 7 })
    : hasBackendSections
      ? introductionDetailLines
    : introductionSectionLines;
  const methodsDisplayLinesRaw = hasBackendSections
    ? methodsDetailLines
    : methodsSectionLines;
  const methodsDisplayLinesFiltered = methodsDisplayLinesRaw.filter(isStrictMethodDisplayLine);
  const methodsDisplayLines = orderMethodLines(keepUniqueByNearDuplicate(methodsDisplayLinesFiltered, 8), 8);
  const resultsDisplayLines = useCompactSections
    ? mergeCompactWithDetailLines(resultsSectionLines, resultsDetailLines, { maxItems: 24, extraLimit: 20 })
    : hasBackendSections
      ? resultsDetailLines
    : resultsSectionLines;
  const conclusionDisplayLines = useCompactSections
    ? mergeCompactWithDetailLines(conclusionSectionLines, conclusionDetailLines, { maxItems: 8, extraLimit: 6 })
    : hasBackendSections
      ? conclusionDetailLines
    : conclusionSectionLines;
  const discussionDisplayLines = useCompactSections
    ? mergeCompactWithDetailLines(discussionSectionLines, discussionDetailLines, { maxItems: 10, extraLimit: 6 })
    : hasBackendSections
      ? discussionDetailLines
    : discussionSectionLines;

  const introductionDisplayEvidenceLabels = useCompactSections
    ? mergeUniqueLabels(sectionBlockEvidenceLabels(backendIntroduction), sectionEvidenceLabels(introductionDisplayLines))
    : hasBackendSections
      ? sectionBlockEvidenceLabels(backendIntroduction)
    : introductionEvidenceLabels;
  const methodsDisplayEvidenceLabels = hasBackendSections
    ? mergeUniqueLabels(sectionBlockEvidenceLabels(backendMethods), sectionEvidenceLabels(methodsDisplayLines))
    : methodsEvidenceLabels;
  const resultsDisplayEvidenceLabels = useCompactSections
    ? mergeUniqueLabels(sectionBlockEvidenceLabels(backendResults), sectionEvidenceLabels(resultsDisplayLines))
    : hasBackendSections
      ? sectionBlockEvidenceLabels(backendResults)
    : resultsEvidenceLabels;
  const conclusionDisplayEvidenceLabels = useCompactSections
    ? mergeUniqueLabels(sectionBlockEvidenceLabels(backendConclusion), sectionEvidenceLabels(conclusionDisplayLines))
    : hasBackendSections
      ? sectionBlockEvidenceLabels(backendConclusion)
    : conclusionEvidenceLabels;
  const discussionDisplayEvidenceLabels = useCompactSections
    ? mergeUniqueLabels(sectionBlockEvidenceLabels(backendDiscussion), sectionEvidenceLabels(discussionDisplayLines))
    : hasBackendSections
      ? sectionBlockEvidenceLabels(backendDiscussion)
    : discussionEvidenceLabels;

  const introductionFallbackUsed = hasBackendSections ? Boolean(backendIntroduction?.fallback_used) : false;
  const methodsFallbackUsed = hasBackendSections ? Boolean(backendMethods?.fallback_used) : false;
  const resultsFallbackUsed = hasBackendSections ? Boolean(backendResults?.fallback_used) : false;
  const conclusionFallbackUsed = hasBackendSections ? Boolean(backendConclusion?.fallback_used) : false;
  const discussionFallbackUsed = hasBackendSections ? Boolean(backendDiscussion?.fallback_used) : false;

  const introductionFallbackReason = hasBackendSections ? String(backendIntroduction?.fallback_reason || "").trim() : "";
  const methodsFallbackReason = hasBackendSections ? String(backendMethods?.fallback_reason || "").trim() : "";
  const resultsFallbackReason = hasBackendSections ? String(backendResults?.fallback_reason || "").trim() : "";
  const conclusionFallbackReason = hasBackendSections ? String(backendConclusion?.fallback_reason || "").trim() : "";
  const discussionFallbackReason = hasBackendSections ? String(backendDiscussion?.fallback_reason || "").trim() : "";
  const introductionSourceQuality = sectionSourceQuality(introductionFallbackUsed, introductionFallbackReason, introductionDisplayEvidenceLabels);
  const methodsSourceQuality = sectionSourceQuality(methodsFallbackUsed, methodsFallbackReason, methodsDisplayEvidenceLabels);
  const resultsSourceQuality = sectionSourceQuality(resultsFallbackUsed, resultsFallbackReason, resultsDisplayEvidenceLabels);
  const conclusionSourceQuality = sectionSourceQuality(conclusionFallbackUsed, conclusionFallbackReason, conclusionDisplayEvidenceLabels);
  const discussionSourceQuality = sectionSourceQuality(discussionFallbackUsed, discussionFallbackReason, discussionDisplayEvidenceLabels);

  const introductionDisplayEmptyMessage = hasBackendSections
    ? introductionFallbackReason || "No introduction evidence extracted."
    : introductionEmptyMessage;
  const conclusionDisplayEmptyMessage = hasBackendSections
    ? conclusionFallbackReason || "No conclusion evidence extracted."
    : conclusionEmptyMessage;

  // A selection change invalidates in-flight loads and saves, even on A → B → A.
  const selectJob = (jobId, { manual = false } = {}) => {
    if (manual) reportDeepLinkLoadedRef.current = true;
    if (selectedJobIdRef.current === jobId) return;
    setMissingJobId(null);
    selectedJobIdRef.current = jobId;
    reportRequestRef.current += 1;
    reportAttemptRef.current = null;
    setSelectedJobId(jobId);
    setLoadedReport(null);
    setReportSaved(false);
    setLoadBusy(false);
    setLoadError("");
    setSaveBusy(false);
    setDetailViewOpen(false);
    setAssetViewer(null);
    setLastError("");
  };

  const showMissingJob = (jobId) => {
    reportDeepLinkLoadedRef.current = true;
    selectJob(null);
    setMissingJobId(jobId);
    setWorkflowStep("monitoring");
    setNextStepText(`Job ${jobId} is unavailable. Select another job or submit the paper again.`);
  };

  const markSourceDirty = () => {
    setValidation({ valid: null, message: "Input updated. Click Validate Input to continue." });
    setNextStepText("Step 2: click Validate Input.");
    if (workflowStep !== "select_source") {
      setWorkflowStep("select_source");
    }
  };

  const pushEvent = (text, level = "info", dedupeKey = null, timestamp = null) => {
    if (dedupeKey) {
      const prev = eventDedupeRef.current.get(dedupeKey);
      if (prev && Date.now() - prev < 2_000) {
        return;
      }
      eventDedupeRef.current.set(dedupeKey, Date.now());
    }
    const payload = { level, text, ts: timestamp ? formatEtDateTime(timestamp) : nowLabel() };
    setEventBar(payload);
    setEventHistory((prev) => [payload, ...prev].slice(0, 20));
  };

  const validateInput = () => {
    if (sourceMode === "url") {
      const { resolvedUrl, normalizedDoi } = resolveUrlAndDoiInputs(url, doi);
      if (!resolvedUrl && !normalizedDoi) {
        setValidation({
          valid: false,
          message: "URL or DOI is required. Add one in Step 1 and validate again.",
        });
        setWorkflowStep("select_source");
        setNextStepText("Add URL or DOI, then click Validate.");
        return false;
      }

      if (resolvedUrl && !/^https?:\/\//i.test(resolvedUrl) && !normalizedDoi) {
        setValidation({
          valid: false,
          message: "Enter a full URL (https://...) or DOI (10.xxxx/...).",
        });
        setWorkflowStep("select_source");
        setNextStepText("Correct URL/DOI format, then click Validate.");
        return false;
      }

      setUrl(resolvedUrl);
      setDoi(normalizedDoi);
      setValidation({ valid: true, message: "Validation passed for URL/DOI source." });
      setWorkflowStep("validate");
      if (backendReady) {
        setNextStepText("Step 3: click Submit Analysis.");
      } else {
        setNextStepText("Validation passed. Waiting for backend reconnect to enable submit.");
      }
      return true;
    }

    if (!mainFile) {
      setValidation({
        valid: false,
        message: "Main PDF is required. Choose a file in Step 1.",
      });
      setWorkflowStep("select_source");
      setNextStepText("Choose the main PDF and validate again.");
      return false;
    }

    const invalidSupp = supplementFiles.find((file) => {
      const lower = file.name.toLowerCase();
      return !SUPPLEMENT_EXTS.some((ext) => lower.endsWith(ext));
    });
    if (invalidSupp) {
      setValidation({
        valid: false,
        message: `Unsupported supplement type: ${invalidSupp.name}.`,
      });
      setWorkflowStep("select_source");
      setNextStepText("Remove unsupported supplement files, then validate again.");
      return false;
    }

    setValidation({ valid: true, message: "Validation passed for upload source." });
    setWorkflowStep("validate");
    if (backendReady) {
      setNextStepText("Step 3: click Submit Analysis.");
    } else {
      setNextStepText("Validation passed. Waiting for backend reconnect to enable submit.");
    }
    return true;
  };

  const refreshRuntimeInfo = async () => {
    try {
      const info = await getDesktopRuntimeInfo();
      setRuntimeInfo(info);
    } catch {
      // Ignore when running outside tauri dev shell.
    }
  };

  const refreshStatusAndJobs = async (cancelled = () => false) => {
    const refresh = ++jobRefreshRef.current;
    const [statusRes, jobsRes] = await Promise.all([
      fetchStatus(),
      fetchJobs({ sort: "updated_at:desc", limit: 250, offset: 0 }),
    ]);

    if (cancelled() || refresh !== jobRefreshRef.current) return 1000;
    setStatusPayload(statusRes);
    setBackendReady(true);
    setConnectionState("ready");
    setLastError("");

    const nextJobs = Array.isArray(jobsRes.items) ? jobsRes.items : [];
    const nextJobIds = new Set(nextJobs.map((item) => item.job_id));
    const cache = jobStatusCacheRef.current;
    for (const [jobId] of cache.entries()) {
      if (!nextJobIds.has(jobId)) {
        cache.delete(jobId);
      }
    }
    for (const item of nextJobs) {
      const prev = cache.get(item.job_id);
      const failedNow =
        item.status === "failed" &&
        (!prev || prev.status !== "failed" || prev.message !== item.message);
      if (failedNow) {
        const reason = item.message || "No error details were provided.";
        pushEvent(`Job #${item.job_id} failed: ${reason}`, "error", `job-failed-${item.job_id}-${item.updated_at || ""}`);
      }
      cache.set(item.job_id, {
        status: item.status,
        message: item.message || "",
        updated_at: item.updated_at || "",
      });
    }
    const selected = selectedJobIdRef.current;
    // A missing row on the recent page does not imply the job was removed.
    if (selected && !nextJobIds.has(selected)) {
      const stale = () => cancelled() || refresh !== jobRefreshRef.current || selectedJobIdRef.current !== selected;
      try {
        const row = await fetchJobRow(selected);
        if (stale()) return 1000;
        nextJobs.push(row);
      } catch (err) {
        if (stale()) return 1000;
        if (err.statusCode !== 404) return 3000;
        showMissingJob(selected);
      }
    }
    setJobs(nextJobs);
    const target = reportDeepLinkRef.current;
    if (!selected && nextJobs.length > 0 && !reportDeepLinkLoadedRef.current && !target.jobId && !target.documentId) {
      selectJob(nextJobs[0].job_id);
    }

    const running = nextJobs.some((item) => item.status === "running");
    return running ? 1000 : 4000;
  };

  const refreshRuntimeEvents = async () => {
    try {
      const payload = await fetchRuntimeEvents({ since: lastRuntimeSinceRef.current, limit: 25 });
      const items = Array.isArray(payload.events) ? payload.events : [];
      if (items.length === 0) {
        return;
      }
      lastRuntimeSinceRef.current = items[items.length - 1].timestamp;
      items.forEach((item) => {
        pushEvent(
          formatEvent(item),
          item.severity || "info",
          item.event_id || `${item.kind}:${item.timestamp}`,
          item.timestamp || null
        );
      });
    } catch {
      // Runtime event feed should not break UI polling.
    }
  };

  useEffect(() => {
    let cancelled = false;
    let timer = null;
    let restartPending = connectionAttempt > 0;

    const bootstrap = async () => {
      try {
        if (isTauri()) {
          // The window is usable immediately. Wait for the shell to verify the server
          // before reading jobs or allowing uploads on a possibly occupied port.
          // A retry starts a fresh effect, cancelling the previous status poll first.
          const info = restartPending ? await restartBackend() : await getDesktopRuntimeInfo();
          restartPending = false;
          if (cancelled) return;
          if (["booting", "backend_starting"].includes(info.startup_state)) {
            timer = setTimeout(bootstrap, 200);
            return;
          }
          setRuntimeInfo(info);
          if (!["backend_ready", "backend_attached"].includes(info.startup_state)) {
            throw new Error(info.last_start_error || "Check the backend logs and retry.");
          }
        }
        const payload = await fetchBootstrap();
        if (cancelled) return;
        setStatusPayload({
          backend_ready: payload.backend_ready,
          processing: payload.processing,
          ...(payload.models || {}),
          grobid: payload.grobid || null,
          runtime_build:
            payload?.runtime_build && typeof payload.runtime_build === "object"
              ? payload.runtime_build
              : {},
        });
        setBackendReady(Boolean(payload.backend_ready));
        setConnectionState(payload.backend_ready ? "ready" : "unavailable");
        setJobs(Array.isArray(payload.latest_jobs) ? payload.latest_jobs : []);
        const target = reportDeepLinkRef.current;
        if (!selectedJobIdRef.current && !target.jobId && !target.documentId && !reportDeepLinkLoadedRef.current) {
          selectJob(payload.latest_jobs?.[0]?.job_id || null);
        }
        pushEvent("PaperEval is connected.", "info", "bootstrap-loaded");
      } catch (err) {
        if (cancelled) return;
        setConnectionState("unavailable");
        setBackendReady(false);
        const msg = toUiErrorMessage(err);
        setLastError(msg);
        pushEvent(msg, "error", "bootstrap-error");
        if (isTauri()) return;
      }
      if (!cancelled) timer = setTimeout(pollLoop, 1200);
    };

    const pollLoop = async () => {
      if (cancelled) return;
      let nextDelay = 3000;
      try {
        nextDelay = await refreshStatusAndJobs(() => cancelled);
        if (!cancelled) await refreshRuntimeEvents();
      } catch (err) {
        if (cancelled) return;
        setBackendReady(false);
        setConnectionState("unavailable");
        const msg = toUiErrorMessage(err);
        setLastError(msg);
        pushEvent(`Backend unavailable. ${msg}`, "error", "poll-backend-unavailable");
        nextDelay = 3000;
      }
      if (!cancelled) {
        timer = setTimeout(pollLoop, nextDelay);
      }
    };

    bootstrap();

    return () => {
      cancelled = true;
      if (timer) {
        clearTimeout(timer);
      }
    };
  }, [connectionAttempt]);

  useEffect(() => {
    if (!selectedJob) {
      return;
    }

    if (selectedJob.status === "completed") return;
    reportAttemptRef.current = null;
    if (selectedJob.status === "failed") {
      setWorkflowStep("monitoring");
      setNextStepText(failureNextStep(selectedJob.message));
      return;
    }
    if (selectedJob.status === "running") {
      setWorkflowStep("monitoring");
      setNextStepText("Your report will appear here when the analysis finishes.");
      return;
    }
    if (selectedJob.status === "queued") {
      setWorkflowStep("submitted");
      setNextStepText("Job is queued. Monitor Active Work.");
    }
  }, [selectedJob?.job_id, selectedJob?.status, selectedJob?.status === "failed" ? selectedJob.message : null]);

  const handleSubmit = async () => {
    const valid = validateInput();
    if (!valid) {
      pushEvent("Validation failed. Resolve issues and retry.", "warning", "validate-failed");
      return;
    }
    if (!backendReady) {
      pushEvent("Backend unavailable. Retry connection before submission.", "error", "submit-no-backend");
      return;
    }

    setSubmitBusy(true);
    try {
      let result;
      if (sourceMode === "url") {
        const { resolvedUrl, normalizedDoi } = resolveUrlAndDoiInputs(url, doi);
        result = await submitFromUrl(resolvedUrl, normalizedDoi || null, activeProvider);
      } else {
        result = await submitFromUpload(mainFile, supplementFiles, activeProvider);
      }
      setWorkflowStep("submitted");
      setNextStepText("Job submitted. Monitor progress in Active Work.");
      pushEvent(`Submitted document ${result.document_id} (job ${result.job_id}).`, "info", `submit-success-${result.job_id}`);

      // The submission is already accepted. A slow or failed refresh must not
      // restore the previous report or cause the user to submit a duplicate.
      jobRefreshRef.current += 1;
      selectJob(result.job_id, { manual: true });
      setJobs((prev) => prev.some((job) => job.job_id === result.job_id)
        ? prev
        : [{ ...result, source_kind: sourceMode, status: "queued", progress: 0 }, ...prev]);
      refreshStatusAndJobs().catch(() => {
        pushEvent("Job submitted. Waiting for the next status update.", "warning", "submit-refresh");
      });
    } catch (err) {
      const msg = toUiErrorMessage(err);
      pushEvent(`Submit failed: ${msg}`, "error", "submit-failed");
      setLastError(msg);
      setValidation({
        valid: false,
        message: `Submission failed: ${msg}`,
      });
      setWorkflowStep("select_source");
      setNextStepText("Submission failed. Adjust source input and validate again.");
    } finally {
      setSubmitBusy(false);
    }
  };

  const handleClearSourceInputs = () => {
    setUrl("");
    setDoi("");
    setMainFile(null);
    setSupplementFiles([]);
    setSourceMode("upload");
    setValidation({
      valid: null,
      message: "Source inputs cleared. Add URL/DOI or files, then validate.",
    });
    setWorkflowStep("select_source");
    setNextStepText("Step 1: choose a main PDF (or enter URL/DOI), then click Validate.");
    if (mainFileInputRef.current) {
      mainFileInputRef.current.value = "";
    }
    if (supplementsInputRef.current) {
      supplementsInputRef.current.value = "";
    }
    pushEvent("Source inputs cleared.", "info", "source-inputs-cleared");
  };

  const loadReportForJob = async (targetJob, { source = "manual" } = {}) => {
    if (!targetJob) {
      pushEvent("Load Report requires at least one completed job.", "warning", "load-not-completed");
      return;
    }
    if (targetJob.status !== "completed") {
      pushEvent(`Report is not ready yet for job ${targetJob.job_id}.`, "warning", `load-report-not-ready-${targetJob.job_id}`);
      return;
    }

    selectJob(targetJob.job_id, { manual: source === "manual" });
    reportAttemptRef.current = targetJob.job_id;
    const request = ++reportRequestRef.current;
    setLoadBusy(true);
    setLoadError("");
    setLoadedReport(null);
    setReportSaved(false);
    setWorkflowStep("review");
    setNextStepText(`Loading the report for job #${targetJob.job_id}…`);
    try {
      const [summary, full, mediaResult, saveStatus] = await Promise.all([
        fetchReportSummary(targetJob.document_id),
        fetchReport(targetJob.document_id),
        fetchDocumentMedia(targetJob.document_id)
          .then((payload) => ({ ok: true, payload }))
          .catch((error) => ({ ok: false, error })),
        fetchReportSaveStatus(targetJob.document_id).catch(() => ({ saved: false })),
      ]);
      if (request !== reportRequestRef.current) return;
      const media = mediaResult.ok ? mediaResult.payload : null;
      let mediaError = "";
      if (!mediaResult.ok) {
        mediaError = `Visual media links are unavailable for this report. ${toUiErrorMessage(mediaResult.error)}`;
      } else if (!Array.isArray(media?.figures) && !Array.isArray(media?.tables)) {
        mediaError = "Visual media links are unavailable for this report.";
      }
      setLoadedReport({
        jobId: targetJob.job_id,
        documentId: targetJob.document_id,
        summary, full, media, mediaError,
      });
      if (summary?.report_status !== "ready") {
        const failed = summary?.report_status === "failed";
        const diagnostics = full?.analysis_diagnostics || full?.summary_json?.analysis_diagnostics;
        const guidance = failed
          ? rerunGuidance(summary, (diagnostics?.diagnostics || diagnostics)?.provider)
          : "Report is not ready yet. Check the job status and try again.";
        setWorkflowStep("review");
        setNextStepText(guidance);
        pushEvent(summary?.executive_summary || guidance, failed ? "error" : "info", `load-report-invalid-${targetJob.job_id}`);
        return;
      }
      setReportSaved(Boolean(saveStatus?.saved));
      if (source === "deep-link" && reportDeepLinkRef.current.openDetail) {
        setDetailViewOpen(true);
        setDetailViewExpanded(true);
      }
      if (mediaResult.ok) {
        const figureCount = asArray(media?.figures).length;
        const tableCount = asArray(media?.tables).length;
        pushEvent(
          `Loaded media assets: ${figureCount} figure item${figureCount === 1 ? "" : "s"}, ${tableCount} table item${tableCount === 1 ? "" : "s"}.`,
          "info",
          "load-media-counts"
        );
      }
      setWorkflowStep("review");
      setNextStepText("Your report is ready. Open Detailed Analysis to review the evidence.");
      pushEvent(
        `Loaded report for job #${targetJob.job_id} (document ${targetJob.document_id}).`,
        "info",
        `load-report-success-${targetJob.job_id}`
      );
    } catch (err) {
      if (request !== reportRequestRef.current) return;
      const msg = toUiErrorMessage(err);
      setLoadError(msg);
      setNextStepText("The report could not be loaded. Use Load Latest Report to try again.");
      setLastError(msg);
      pushEvent(`Failed to load report: ${msg}`, "error", "load-report-failed");
    } finally {
      if (request === reportRequestRef.current) setLoadBusy(false);
    }
  };

  useEffect(() => {
    const target = reportDeepLinkRef.current;
    if (!backendReady || reportDeepLinkLoadedRef.current || (!target.jobId && !target.documentId)) {
      return;
    }
    let cancelled = false;
    const findLinkedJob = () =>
      jobs.find((item) => {
        if (target.jobId) return Number(item.job_id) === target.jobId;
        if (target.documentId && Number(item.document_id) === target.documentId) return true;
        return false;
      }) || null;

    const loadLinkedReport = async () => {
      let targetJob = findLinkedJob();
      if (!targetJob && target.jobId) {
        try {
          targetJob = await fetchJobRow(target.jobId);
          if (cancelled || reportDeepLinkLoadedRef.current) return;
          setJobs((prev) => {
            if (prev.find((item) => item.job_id === targetJob.job_id)) return prev;
            return [targetJob, ...prev];
          });
        } catch (err) {
          if (!cancelled && !reportDeepLinkLoadedRef.current) {
            if (err.statusCode === 404) {
              showMissingJob(target.jobId);
              return;
            }
            pushEvent(`Linked report job could not be loaded: ${toUiErrorMessage(err)}`, "error", "deep-link-job-load-failed");
          }
          return;
        }
      }
      if (!targetJob || cancelled || reportDeepLinkLoadedRef.current) {
        return;
      }
      selectJob(targetJob.job_id);
      if (targetJob.status !== "completed") {
        if (!deepLinkWaitingNotifiedRef.current) {
          deepLinkWaitingNotifiedRef.current = true;
          pushEvent(`Linked report job ${targetJob.job_id} is ${targetJob.status}; waiting for completion.`, "info", `deep-link-waiting-${targetJob.job_id}`);
        }
        return;
      }
      reportDeepLinkLoadedRef.current = true;
      await loadReportForJob(targetJob, { source: "deep-link" });
    };

    loadLinkedReport();
    return () => {
      cancelled = true;
    };
  }, [jobs, backendReady]);

  // Polls replace the row object. Fetch once per selection, even if a request
  // fails, and let an explicit link choose its own job and reader mode first.
  useEffect(() => {
    const target = reportDeepLinkRef.current;
    if (!reportDeepLinkLoadedRef.current && (target.jobId || target.documentId)) return;
    if (!backendReady || selectedJob?.status !== "completed" ||
        selectedJobIdRef.current !== selectedJob.job_id || reportAttemptRef.current === selectedJob.job_id) return;
    loadReportForJob(selectedJob, { source: "automatic" });
  }, [selectedJob?.job_id, selectedJob?.status, backendReady]);

  const handleSaveReport = async () => {
    if (!selectedJob || selectedJob.status !== "completed") {
      pushEvent("Save Report requires a completed job selection.", "warning", "save-not-completed");
      return;
    }
    const request = reportRequestRef.current;
    setSaveBusy(true);
    try {
      const payload = await saveReport(selectedJob.document_id);
      if (request !== reportRequestRef.current) return;
      setReportSaved(true);
      pushEvent(
        `Saved report for document ${selectedJob.document_id} at ${payload?.saved_path || "saved_reports folder"}.`,
        "info",
        "save-report-success"
      );
    } catch (err) {
      if (request !== reportRequestRef.current) return;
      const msg = toUiErrorMessage(err);
      pushEvent(`Save report failed: ${msg}`, "error", "save-report-failed");
      setLastError(msg);
    } finally {
      if (request === reportRequestRef.current) setSaveBusy(false);
    }
  };

  const handleRetryBackend = () => {
    setConnectionState("starting");
    setBackendReady(false);
    setLastError("");
    pushEvent("Reconnecting to PaperEval…", "info", "retry-backend");
    setConnectionAttempt((attempt) => attempt + 1);
  };

  const handleOpenLogs = async () => {
    try {
      await openLogsFolder();
    } catch {
      pushEvent("Open Logs is only available inside the desktop shell runtime.", "warning", "open-logs-unavailable");
    }
  };

  const handleExportReport = () => {
    if (!reportSummary?.export_url) {
      pushEvent("Export URL is not available.", "warning", "export-missing");
      return;
    }
    const link = reportSummary.export_url.startsWith("http")
      ? reportSummary.export_url
      : `${API_BASE.replace(/\/api$/, "")}${reportSummary.export_url}`;
    window.open(link, "_blank", "noopener,noreferrer");
  };

  const handleOpenDetailView = () => {
    if (!reportPayload) {
      pushEvent("Load a report first to open detailed analysis.", "warning", "detail-view-no-report");
      return;
    }
    setAssetViewer(null);
    setDetailViewOpen(true);
  };

  const closeDetailView = () => {
    setAssetViewer(null);
    setDetailViewOpen(false);
  };

  const adjustDetailTextZoom = (delta) => {
    setDetailTextZoom((prev) => {
      const next = Math.round((prev + delta) * 100) / 100;
      return Math.min(DETAIL_TEXT_ZOOM_MAX, Math.max(DETAIL_TEXT_ZOOM_MIN, next));
    });
  };

  const resetDetailTextZoom = () => {
    setDetailTextZoom(1);
  };

  const adjustDetailModalSize = (delta) => {
    setDetailModalSize((prev) => {
      const next = Math.round((prev + delta) * 100) / 100;
      return Math.min(DETAIL_MODAL_SIZE_MAX, Math.max(DETAIL_MODAL_SIZE_MIN, next));
    });
  };

  const resetDetailModalLayout = () => {
    setDetailViewExpanded(false);
    setDetailModalSize(1);
    setDetailModalOffset({ x: 0, y: 0 });
  };

  const maximizeDetailHostWindow = async () => {
    if (typeof window === "undefined" || !window.__TAURI_INTERNALS__) return;
    try {
      const appWindow = getCurrentWindow();
      const maximized = await appWindow.isMaximized();
      if (!maximized) await appWindow.maximize();
    } catch {
      // Browser preview and older shells can ignore native window sizing.
    }
  };

  const handleDetailExpandedToggle = () => {
    if (detailViewExpanded) {
      setDetailViewExpanded(false);
      return;
    }
    setDetailModalOffset({ x: 0, y: 0 });
    setDetailModalSize((prev) => Math.max(prev, 1.15));
    setDetailViewExpanded(true);
    void maximizeDetailHostWindow();
  };

  const handleDetailModalDragStart = (event) => {
    if (detailViewExpanded || event.button !== 0) return;
    if (event.target?.closest?.("button,a,input,summary")) return;
    event.preventDefault();
    const startX = event.clientX;
    const startY = event.clientY;
    const origin = detailModalOffset;
    const clampOffset = (value, axis) => {
      if (typeof window === "undefined") return value;
      const limit = axis === "x"
        ? Math.max(120, window.innerWidth / 2 - 140)
        : Math.max(80, window.innerHeight / 2 - 120);
      return Math.min(limit, Math.max(-limit, value));
    };
    const onPointerMove = (moveEvent) => {
      setDetailModalOffset({
        x: clampOffset(origin.x + moveEvent.clientX - startX, "x"),
        y: clampOffset(origin.y + moveEvent.clientY - startY, "y"),
      });
    };
    const onPointerUp = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
    };
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
  };

  const openAssetViewer = (src, title, kindHint = "") => {
    if (!src) return;
    const kind = String(kindHint || "").trim() || mediaViewerKind(src);
    setAssetViewer({ kind, src, title: String(title || "Asset"), zoom: kind === "image" ? 1 : undefined });
  };

  const adjustImageZoom = (delta) => {
    setAssetViewer((prev) => {
      if (!prev || prev.kind !== "image") return prev;
      return { ...prev, zoom: clampViewerZoom((prev.zoom || 1) + delta) };
    });
  };

  const resetImageZoom = () => {
    setAssetViewer((prev) => {
      if (!prev || prev.kind !== "image") return prev;
      return { ...prev, zoom: 1 };
    });
  };

  const openTableViewer = (title, tablePreview, sourceHref, imageHref) => {
    setAssetViewer({
      kind: "table",
      title: String(title || "Table"),
      tablePreview,
      imageHref,
      sourceHref: String(sourceHref || ""),
    });
  };

  const handleProcessingAction = async (action) => {
    try {
      if (action === "pause") {
        await pauseProcessing();
        pushEvent("Processing paused.", "info", "processing-pause");
      } else if (action === "resume") {
        await resumeProcessing();
        pushEvent("Processing resumed.", "info", "processing-resume");
      } else if (action === "cleanup") {
        const payload = await cleanOrphans();
        pushEvent(`Cleaned ${payload.killed || 0} orphan workers.`, "info", "processing-cleanup");
      } else if (action === "recover") {
        const payload = await recoverProcessing();
        pushEvent(
          `Recovered ${payload.recovered_jobs || 0} stale jobs.`,
          "info",
          "processing-recover"
        );
      }
      await refreshStatusAndJobs();
    } catch (err) {
      const msg = toUiErrorMessage(err);
      pushEvent(`Processing action failed: ${msg}`, "error", `processing-${action}-fail`);
      setLastError(msg);
    }
  };

  const handleDiagnosticsExport = async () => {
    try {
      const path = await exportDiagnosticsBundle();
      pushEvent(`Diagnostics bundle created at ${path}.`, "info", "diag-export");
    } catch (err) {
      const msg = String(err?.message || err || "Diagnostics export failed.");
      pushEvent(msg, "error", "diag-export-failed");
    }
  };

  const modelReady = statusPayload?.provider
    ? Boolean(statusPayload?.provider_ready)
    : Boolean(statusPayload?.model_exists && statusPayload?.mmproj_exists);
  const localGpuMode = statusPayload?.local_gpu_mode || "";
  const modelLabel = statusPayload?.provider === "openai"
    ? `OpenAI ${statusPayload?.openai_deep_model || "Ready"}`
    : !modelReady
      ? "Missing"
      : localGpuMode === "cpu_fallback"
        ? "Local CPU fallback"
        : localGpuMode === "cpu"
          ? "Local CPU"
          : "Local GPU";
  const grobidReady = Boolean(statusPayload?.grobid?.ready);
  const nativeParser = statusPayload?.grobid?.parser === "native";
  // The initial desktop response can arrive before the parser health check.
  const parserPending = !statusPayload?.grobid;
  const starting = connectionState === "starting";
  const pendingLabel = starting ? "Checking…" : "Unavailable";
  const activeStep = WORKFLOW_STEPS.findIndex((step) => step.id === workflowStep);

  return (
    <div className="app-shell">
      <header className="top-bar">
        <img className="app-icon" src="./PaperEval-icon.png" alt="" />
        <div className="app-title">
          <h1>PaperEval <span>Desktop V8</span></h1>
          <p className="runtime-marker-line" title={runtimeMarkerTitle}>
            {starting ? "Starting the analysis service…" : runtimeMarkerLine} · HF3
          </p>
        </div>
        <div className="top-actions">
          <button onClick={handleOpenLogs}>Open Logs</button>
          <button disabled={starting} onClick={handleRetryBackend}>Retry Backend</button>
        </div>
      </header>

      <section className="health-bar card" aria-label="System status">
        <div className="health-item">
          <span>Backend</span>
          <strong className={starting ? "warn" : backendReady ? "ok" : "bad"}>
            {starting ? "Starting" : backendReady ? "Ready" : "Unavailable"}
          </strong>
        </div>
        <div className="health-item">
          <span>Models</span>
          <strong className={!backendReady ? "muted" : modelReady ? "ok" : "bad"}>
            {backendReady ? modelLabel : pendingLabel}
          </strong>
        </div>
        <div className="health-item">
          <span>{parserPending || nativeParser ? "PDF parser" : "GROBID"}</span>
          <strong className={!backendReady || parserPending ? "muted" : nativeParser || grobidReady ? "ok" : "bad"}>
            {!backendReady ? pendingLabel : parserPending ? "Checking…" : nativeParser ? "Native" : grobidReady ? "Ready" : "Unavailable"}
          </strong>
        </div>
        <div className="health-item">
          <span>Processing</span>
          <strong>{!backendReady ? pendingLabel : isPaused ? "Paused" : processing.running ? "Running" : "Stopped"}</strong>
        </div>
        <div className="health-item">
          <span>In flight</span>
          <strong>{backendReady ? `${inflight} / ${workerCapacity}` : "—"}</strong>
        </div>
      </section>
      {!backendReady && (
        <div className={`connection-card ${starting ? "" : "bad"}`} role="status">
          {starting ? "Starting the backend." : lastError || "Backend unavailable."} You can select and validate a source while waiting.
        </div>
      )}

      <main className="workspace-grid">
        <section className="card panel workflow-panel">
          <h2 className="section-head">Workflow <small>Step {activeStep + 1} of {WORKFLOW_STEPS.length}</small></h2>
          <div className="workflow-scroll">
            <div className="step-list" aria-label="Workflow progress">
              {WORKFLOW_STEPS.map((step, idx) => {
                const state = idx < activeStep ? "done" : idx === activeStep ? "active" : "pending";
                return (
                  <div key={step.id} className={`step-item ${state}`} aria-current={state === "active" ? "step" : undefined} title={`${step.label} · ${state}`}>
                    <span>{state === "done" ? "✓" : idx + 1}</span>
                    <small>{step.label.split(" ")[0]}</small>
                  </div>
                );
              })}
            </div>

            <div className="next-step" role="status">{nextStepText}</div>
            <div className="subsection">
              <div className="source-action-row">
                <h3>1. Select Source</h3>
                <button type="button" onClick={handleClearSourceInputs}>Clear Inputs</button>
              </div>
              <div className="source-modes" role="radiogroup" aria-label="Source type">
                <label className="radio-row">
                  <input
                    type="radio"
                    name="source-type"
                    checked={sourceMode === "url"}
                    onChange={() => {
                      setSourceMode("url");
                      setValidation({ valid: null, message: "Source changed. Click Validate Input to continue." });
                      setWorkflowStep("select_source");
                      setNextStepText("Enter URL/DOI and click Validate.");
                    }}
                  />
                  <span>From URL / DOI</span>
                </label>
                <label className="radio-row">
                  <input
                    type="radio"
                    name="source-type"
                    checked={sourceMode === "upload"}
                    onChange={() => {
                      setSourceMode("upload");
                      setValidation({ valid: null, message: "Source changed. Click Validate Input to continue." });
                      setWorkflowStep("select_source");
                      setNextStepText("Choose a main PDF and click Validate.");
                    }}
                  />
                  <span>From Upload</span>
                </label>
              </div>

              <div className="field-grid">
                <label>
                  URL
                  <input
                    type="text"
                    placeholder="https://doi.org/..."
                    value={url}
                    onChange={(event) => {
                      setSourceMode("url");
                      setUrl(event.target.value);
                      markSourceDirty();
                    }}
                  />
                </label>
                <label>
                  DOI
                  <input
                    type="text"
                    placeholder="10.1000/xyz123"
                    value={doi}
                    onChange={(event) => {
                      setSourceMode("url");
                      setDoi(event.target.value);
                      markSourceDirty();
                    }}
                  />
                </label>
                <label>
                  Main PDF
                  <input
                    ref={mainFileInputRef}
                    type="file"
                    accept="application/pdf"
                    onChange={(event) => {
                      setSourceMode("upload");
                      setMainFile(event.target.files?.[0] || null);
                      markSourceDirty();
                    }}
                  />
                </label>
                <label>
                  Supplements
                  <input
                    ref={supplementsInputRef}
                    type="file"
                    multiple
                    onChange={(event) => {
                      setSourceMode("upload");
                      setSupplementFiles(Array.from(event.target.files || []));
                      markSourceDirty();
                    }}
                  />
                </label>
              </div>
              <div className="hint">Typing selects URL / DOI. Choosing files selects Upload.</div>
              {mainFile && <div className="hint">Main PDF: {mainFile.name}</div>}
              {supplementFiles.length > 0 && <div className="hint">Supplements: {supplementFiles.length} selected</div>}
            </div>

            <div className="subsection">
              <div className="source-action-row">
                <h3>2. Validate Input</h3>
                <button onClick={validateInput}>Validate</button>
              </div>
              <div role="status" className={`validation ${validationClass}`}>{validation.message}</div>
            </div>

            <div className="subsection">
              <h3>3. Submit</h3>
              {isHosted && (
                <p className="provider-note">
                  Submitting sends paper excerpts and images to OpenAI. Only submit material you can share.
                  {!modelReady && " OpenAI is unavailable. Check the project configuration."}
                </p>
              )}
              <button className="primary submit" disabled={!canSubmit} onClick={handleSubmit}>
                {submitBusy ? "Submitting..." : "Submit Analysis"}
              </button>
              {!backendReady && <div className="hint">Submission is disabled while backend is unavailable.</div>}
            </div>

            <div className="subsection controls-grid">
              <h3>Processing Controls</h3>
              <button disabled={!backendReady || isPaused} onClick={() => handleProcessingAction("pause")}>Pause Processing</button>
              <button disabled={!backendReady || !isPaused} onClick={() => handleProcessingAction("resume")}>Resume Processing</button>
              <button disabled={!backendReady} onClick={() => handleProcessingAction("cleanup")}>Clean Worker Orphans</button>
              <button disabled={!backendReady} onClick={() => handleProcessingAction("recover")}>Recover Processing State</button>
            </div>
          </div>
        </section>

        <section className="card panel active-panel">
          <h2 className="section-head">Active Work <small>{jobs.length} {jobs.length === 1 ? "job" : "jobs"}</small></h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Job</th>
                  <th>Source</th>
                  <th>Status</th>
                  <th>Progress</th>
                  <th>Updated (ET)</th>
                </tr>
              </thead>
              <tbody>
                {jobs.length === 0 && (
                  <tr>
                    <td colSpan={5} className="empty-row">No jobs yet. Submit analysis to populate this table.</td>
                  </tr>
                )}
                {jobs.map((item) => (
                  <tr
                    key={item.job_id}
                    className={jobRowClassName(item, selectedJobId)}
                    onClick={() => selectJob(item.job_id, { manual: true })}
                  >
                    <td>
                      <button className="job-select" aria-pressed={item.job_id === selectedJobId} aria-label={`Select job ${item.job_id}, document ${item.document_id}`}>
                        #{item.job_id}<small>Doc {item.document_id}</small>
                      </button>
                    </td>
                    <td>{sourceKindLabel(item.source_kind)}</td>
                    <td>
                      <JobStatusPill job={item} reportStatus={item.job_id === selectedJobId ? reportSummary?.report_status : null} />
                    </td>
                    <td>
                      {formatJobProgress(item)}
                      {item.status === "running" && <progress value={item.progress} max={1} aria-label={`Job ${item.job_id} progress`} />}
                    </td>
                    <td><time dateTime={item.updated_at}>{item.updated_at ? formatEtDateTime(item.updated_at) : "-"}</time></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="subsection">
            <h3>Selected Job Details</h3>
            {!selectedJob && (
              <p className="empty">
                {missingJobId ? `Job ${missingJobId} is unavailable. Select another job or submit the paper again.` : "No job selected."}
              </p>
            )}
            {selectedJob && (
              <>
                <div className="detail-grid">
                  <div>Job ID</div><div>{selectedJob.job_id}</div>
                  <div>Document ID</div><div>{selectedJob.document_id}</div>
                  <div>Status</div>
                  <div>
                    <JobStatusPill job={selectedJob} reportStatus={reportSummary?.report_status} />
                  </div>
                  <div>Progress</div><div>{formatJobProgress(selectedJob)}</div>
                  <div>Message</div><div>{reportFailed ? "Processing finished. The report failed validation." : selectedJob.message || "-"}</div>
                </div>
                {selectedJob.status === "failed" && (
                  <div className="failure-callout">
                    <strong>Failure Reason</strong>
                    <p>{selectedJob.message || "No error details were provided by backend."}</p>
                    <p className="hint">Next step: {failureNextStep(selectedJob.message)}</p>
                  </div>
                )}
              </>
            )}
          </div>
        </section>

        <section className="card panel report-panel">
          <h2 className="section-head">
            <span>Report{selectedJob && ` · Job #${selectedJob.job_id}`}</span>
            {selectedJob && <small>Document {selectedJob.document_id}</small>}
          </h2>
          <div className="report-scroll" key={selectedJobId}>
            <div className="button-row">
              <button disabled={!canLoadReport} onClick={() => loadReportForJob(selectedJob)}>
                {loadBusy ? "Loading…" : currentReport ? "Refresh Report" : "Load Latest Report"}
              </button>
              <button disabled={!reportPayload || saveBusy || reportSaved} onClick={handleSaveReport}>
                {saveBusy ? "Saving..." : reportPayload && reportSaved ? "Report Saved" : "Save Report"}
              </button>
              <button disabled={!reportSummary?.export_url} onClick={handleExportReport}>Export Report JSON</button>
              <button className="primary" disabled={!reportPayload} onClick={handleOpenDetailView}>Open Detailed Analysis</button>
            </div>

            <div className="report-status" role="status">
              Report: {loadBusy ? "Loading…" : loadError ? "Unable to load" : reportSummary?.report_status === "ready" ? "Ready" : reportFailed || selectedJob?.status === "failed" ? "Failed" : "Not Ready"}
            </div>
            {loadError && <div className="failure-inline">{loadError}</div>}
            {reportFailed && (
              <div className="failure-inline">
                {reportSummary?.executive_summary || "Report failed validation and was not loaded."}
              </div>
            )}
            {rerunRecommended && (
              <div className="failure-inline">
                {rerunGuidance(reportSummary, reportProvider)}
              </div>
            )}
            {reportWarnings.length > 0 && (
              <div className="warning-inline">
                {reportWarnings.slice(0, 4).map((warning) => (
                  <div key={warning}>{warning}</div>
                ))}
              </div>
            )}
            {mediaError && <div className="failure-inline">{mediaError}</div>}
            {selectedJob?.status === "failed" && (
              <div className="failure-inline">
                {selectedJob.message || "Analysis failed before report generation."}
              </div>
            )}

            <div className="subsection report-executive">
              <h3>Executive Summary</h3>
              {paperHeading}
              {!reportPayload && <p className="empty">{reportFailed ? "No valid report available." : "No report loaded yet."}</p>}
              {reportPayload && displayExecutiveSectionCards.length === 0 && executiveParagraphs.length === 0 && (
                <p className="empty">No executive summary available.</p>
              )}
              {reportPayload && displayExecutiveSectionCards.length > 0 && (
                <div className="executive-section-grid">
                  {displayExecutiveSectionCards.map((card) => (
                    <ExecutiveSectionSummary key={`exec-${card.section}`} card={card} />
                  ))}
                </div>
              )}
              {reportPayload && displayExecutiveSectionCards.length === 0 && executiveBriefRows.length > 0 && (
                <div className="executive-brief">
                  {executiveBriefRows.map((row) => (
                    <article key={row.label} className={row.muted ? "muted" : ""}>
                      <h4>{row.label}</h4>
                      <p>{row.text}</p>
                    </article>
                  ))}
                </div>
              )}
              {displayExecutiveSectionCards.length === 0 && executiveParagraphs.map((paragraph, idx) => (
                <p key={`exec-inline-${idx}`}>{paragraph}</p>
              ))}
            </div>

            <div className="subsection">
              <h3>Key Findings</h3>
              {keyFindingLines.length === 0 && <p className="empty">No key findings available.</p>}
              {keyFindingLines.length > 0 && (
                <ol className="detail-list detail-list-ordered">
                  {keyFindingLines.slice(0, 6).map((line, idx) => (
                    <li key={`kfs-${idx}`}>{cleanSectionLine(line)}</li>
                  ))}
                </ol>
              )}
              <SectionEvidenceNotes lines={keyFindingLines.slice(0, 6)} />
            </div>

            {scientificDetailLines.length > 0 && (
              <div className="subsection">
                <h3>Scientific Details</h3>
                <ol className="detail-list detail-list-ordered">
                  {scientificDetailLines.slice(0, 8).map((line, idx) => (
                    <li key={`scientific-card-${idx}`}>{cleanSectionLine(line)}</li>
                  ))}
                </ol>
                <SectionEvidenceNotes lines={scientificDetailLines.slice(0, 8)} />
              </div>
            )}

            <div className="subsection">
              <h3>Section Snapshot</h3>
              {!reportSummary && <p className="empty">No report loaded yet.</p>}
              {methodsCardLines.length > 0 && (
                <div className="report-callout" style={{ marginBottom: 8 }}>
                  <h4>Methods at a glance</h4>
                  {methodsCardLines.map((line, idx) => (
                    <p key={`methods-card-${idx}`}>{line}</p>
                  ))}
                </div>
              )}
              {sectionSnapshotGroups.length > 0 && (
                <div className="section-snapshot-grid">
                  {sectionSnapshotGroups.map((group) => (
                    <article key={`snapshot-${group.section}`} className="section-snapshot-group">
                      <h4>{group.label}</h4>
                      <ul>
                        {group.lines.slice(0, 4).map((line, idx) => (
                          <li key={`${group.section}-line-${idx}`}>{line}</li>
                        ))}
                      </ul>
                    </article>
                  ))}
                </div>
              )}
              {reportSummary?.modality_cards?.length > 0 && (
                <details className="report-inline-details">
                  <summary>Modality Evidence</summary>
                  <div className="summary-cards-scroll">
                  <div className="modality-grid">
                    {reportSummary.modality_cards.map((card) => (
                      <div key={card.modality} className="modality-card">
                        <h4>{String(card.modality || "modality").toUpperCase()}</h4>
                        <div>{card.finding_count || 0} findings</div>
                        {(card.highlights || []).slice(0, 3).map((item, idx) => {
                          const labels = sourceBadgeLabels(extractLineEvidenceRefs(item), 2);
                          return (
                            <p key={`${card.modality}-h-${idx}`}>
                              <span>{cleanSectionLine(item)}</span>
                              {labels.length > 0 && (
                                <span className="source-badges">
                                  {labels.map((label) => (
                                    <span key={`${card.modality}-h-${idx}-${label}`} className="source-badge">
                                      {label}
                                    </span>
                                  ))}
                                </span>
                              )}
                            </p>
                          );
                        })}
                        {(card.coverage_gaps || []).slice(0, 2).map((item, idx) => (
                          <p key={`${card.modality}-g-${idx}`} className="coverage-gap">{item}</p>
                        ))}
                      </div>
                    ))}
                  </div>
                  </div>
                </details>
              )}
            </div>

            {Object.keys(reportCapabilities).length > 0 && (
              <details className="subsection">
                <summary>Report Capabilities</summary>
                <div className="detail-grid">
                  <div>Methods compact</div><div>{String(Boolean(reportCapabilities.methods_compact))}</div>
                  <div>Sections compact</div><div>{String(Boolean(reportCapabilities.sections_compact))}</div>
                  <div>Scientific details</div><div>{String(Boolean(reportCapabilities.scientific_details))}</div>
                  <div>Coverage snapshot line</div><div>{String(Boolean(reportCapabilities.coverage_snapshot_line))}</div>
                </div>
              </details>
            )}

            <div className="subsection">
              <h3>Discrepancies</h3>
              <div>{reportSummary ? reportSummary.discrepancy_count : 0} flagged discrepancies</div>
            </div>

            <details className="subsection">
              <summary>Diagnostics</summary>
              <div className="button-row">
                <button onClick={refreshRuntimeInfo}>Refresh Runtime</button>
                <button onClick={handleDiagnosticsExport}>Export Diagnostics</button>
              </div>
              <div className="diag-block">
                <div>API Base: {API_BASE}</div>
                <div>Current provider: {activeProvider || "Connecting"}</div>
                {currentReport && <div>Report provider: {reportProvider || "Unknown"}</div>}
                {isHosted && (
                  <div>Extraction: {statusPayload.openai_text_model} · Vision: {statusPayload.openai_vision_model} · Synthesis: {statusPayload.openai_deep_model}</div>
                )}
                <div>Backend Ready: {String(backendReady)}</div>
                <div>Desktop PID: {runtimeInfo?.desktop_pid || runtimeInfo?.desktop_instance_pid || "unknown"}</div>
                <div>Backend PID: {runtimeInfo?.backend_pid || "unknown"}</div>
                <div>UI Python: {runtimeInfo?.ui_python_path || "unknown"}</div>
                <div>Backend Python: {runtimeInfo?.backend_python_path || "unknown"}</div>
                {reportModelUsage && (
                  <>
                    <div>Text model calls: {reportModelUsage.text_calls ?? 0}</div>
                    <div>Reasoning model calls: {reportModelUsage.deep_calls ?? 0}</div>
                    <div>Vision model calls: {reportModelUsage.vision_calls ?? 0}</div>
                  </>
                )}
                {reportOpenAiUsage && (
                  <>
                    <div>
                      OpenAI estimated cost: $
                      {Number(reportOpenAiUsage.estimated_cost_usd || 0).toFixed(4)}
                    </div>
                    <div>OpenAI tokens: {Number(reportOpenAiUsage.total_tokens || 0).toLocaleString()}</div>
                  </>
                )}
                {reportValidity && (
                  <div className="synthesis-evidence-block">
                    <strong>Run validity</strong>
                    <div className="multimodal-quality-grid">
                      <div>Valid</div>
                      <div>{String(Boolean(reportValidity.valid))}</div>
                      <div>Rerun required</div>
                      <div>{String(Boolean(reportValidity.rerun_required))}</div>
                      <div>Text calls</div>
                      <div>{formatCount(reportValidity.text_calls)}</div>
                      <div>Text cache reused</div>
                      <div>{String(Boolean(reportValidity.text_cache_reused))}</div>
                      <div>Narrative synthesis</div>
                      <div>
                        {Boolean(reportValidity.narrative_synthesis_required)
                          ? Boolean(reportValidity.narrative_synthesis_ran)
                            ? `ran (${formatCount(reportValidity.narrative_synthesis_deep_calls)} call${Number(reportValidity.narrative_synthesis_deep_calls || 0) === 1 ? "" : "s"})`
                            : "missing"
                          : "not required"}
                      </div>
                    </div>
                    {(reportValidityReasons.length > 0 || reportValidityWarnings.length > 0) && (
                      <div className="quality-flag-row">
                        {reportValidityReasons.map((reason) => (
                          <span key={`validity-reason-${reason}`} className="quality-flag">
                            {formatQualityFlag(reason)}
                          </span>
                        ))}
                        {reportValidityWarnings.map((reason) => (
                          <span key={`validity-warning-${reason}`} className="quality-flag">
                            {formatQualityFlag(reason)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                {reportEvidencePacketCoverage && (
                  <div className="synthesis-evidence-block">
                    <strong>Evidence packet coverage</strong>
                    <div className="synthesis-evidence-meta">
                      <span>Usable packets: {formatCount(reportEvidencePacketCoverage.usable_packets)} / {formatCount(reportEvidencePacketCoverage.packet_total)}</span>
                      <span>Usable rate: {formatPercent(reportEvidencePacketCoverage.usable_packet_rate)}</span>
                      <span>Cross-modal packets: {formatCount(reportEvidencePacketCoverage.cross_modal_packet_count)}</span>
                      <span>Typed packets: {formatCount(reportEvidencePacketCoverage.typed_packet_count)}</span>
                    </div>
                    {evidenceCoverageQualityFlags.length > 0 && (
                      <div className="quality-flag-row">
                        {evidenceCoverageQualityFlags.map((flag) => (
                          <span key={`coverage-flag-${flag}`} className="quality-flag">
                            {formatQualityFlag(flag)}
                          </span>
                        ))}
                      </div>
                    )}
                    {evidenceCoverageMissingSections.length > 0 && (
                      <div className="synthesis-missing-list critical">
                        {evidenceCoverageMissingSections.map((section) => (
                          <span key={`coverage-missing-${section}`}>
                            Missing {humanizeKey(section)}
                          </span>
                        ))}
                      </div>
                    )}
                    <div className="synthesis-evidence-columns">
                      <div>
                        <h4>Packet sections</h4>
                        {evidenceCoverageBySection.length > 0 ? (
                          evidenceCoverageBySection.map((item) => (
                            <span key={`coverage-section-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No section packet counts.</span>
                        )}
                      </div>
                      <div>
                        <h4>Packet modalities</h4>
                        {evidenceCoverageByModality.length > 0 ? (
                          evidenceCoverageByModality.map((item) => (
                            <span key={`coverage-modality-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No modality packet counts.</span>
                        )}
                      </div>
                      <div>
                        <h4>Packet detail types</h4>
                        {evidenceCoverageByDetailType.length > 0 ? (
                          evidenceCoverageByDetailType.map((item) => (
                            <span key={`coverage-detail-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No typed packet counts.</span>
                        )}
                      </div>
                    </div>
                  </div>
                )}
                {(reportSynthesisEvidencePlan || synthesisPlanQualityFlags.length > 0 || synthesisPlanCriticalMissingSlots.length > 0) && (
                  <div className="synthesis-evidence-block">
                    <strong>Synthesis evidence plan</strong>
                    <div className="synthesis-evidence-meta">
                      <span>Paper type: {String(reportSynthesisEvidencePlan?.paper_type || "unknown")}</span>
                      <span>Missing focus slots: {formatCount(reportSynthesisEvidencePlan?.missing_focus_slot_count)}</span>
                    </div>
                    {synthesisPlanQualityFlags.length > 0 && (
                      <div className="quality-flag-row">
                        {synthesisPlanQualityFlags.map((flag) => (
                          <span key={`synthesis-flag-${flag}`} className="quality-flag">
                            {formatQualityFlag(flag)}
                          </span>
                        ))}
                      </div>
                    )}
                    <div className="synthesis-evidence-columns">
                      <div>
                        <h4>Selected modalities</h4>
                        {synthesisPlanByModality.length > 0 ? (
                          synthesisPlanByModality.map((item) => (
                            <span key={`mod-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No selected detail counts.</span>
                        )}
                      </div>
                      <div>
                        <h4>Selected sections</h4>
                        {synthesisPlanBySection.length > 0 ? (
                          synthesisPlanBySection.map((item) => (
                            <span key={`section-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No section counts.</span>
                        )}
                      </div>
                      <div>
                        <h4>Detail types</h4>
                        {synthesisPlanByDetailType.length > 0 ? (
                          synthesisPlanByDetailType.map((item) => (
                            <span key={`type-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No scientific detail types.</span>
                        )}
                      </div>
                      <div>
                        <h4>Section inputs</h4>
                        {synthesisPlanSectionInputs.length > 0 ? (
                          synthesisPlanSectionInputs.map((item) => (
                            <span key={`input-${item.key}`}>{humanizeKey(item.key)}: {formatCount(item.count)}</span>
                          ))
                        ) : (
                          <span>No section input counts.</span>
                        )}
                      </div>
                    </div>
                    {synthesisPlanCriticalMissingSlots.length > 0 && (
                      <div>
                        <h4>Critical missing focus</h4>
                        <div className="synthesis-missing-list critical">
                          {synthesisPlanCriticalMissingSlots.map((slot) => (
                            <span key={`critical-missing-${slot.id}`} title={slot.reason || undefined}>
                              {slot.label}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                    {(synthesisPlanFoundSlots.length > 0 || synthesisPlanMissingSlots.length > 0) && (
                      <div className="synthesis-focus-slots">
                        {synthesisPlanFoundSlots.length > 0 && (
                          <div>
                            <h4>Found focus slots</h4>
                            <div className="synthesis-focus-list">
                              {synthesisPlanFoundSlots.map((slot) => (
                                <div key={`found-${slot.id}`} className="synthesis-focus-card found">
                                  <div className="synthesis-focus-title">
                                    <strong>{slot.label}</strong>
                                    <span>{humanizeKey(slot.status)}</span>
                                  </div>
                                  {slot.statement && <p>{slot.statement}</p>}
                                  <div className="synthesis-focus-meta">
                                    {slot.sectionLabel && <span>{humanizeKey(slot.sectionLabel)}</span>}
                                    {slot.sourceModality && <span>{humanizeKey(slot.sourceModality)}</span>}
                                    {slot.source && <span>{humanizeKey(slot.source)}</span>}
                                    {slot.detailTypes.map((item) => (
                                      <span key={`${slot.id}-${item}`}>{humanizeKey(item)}</span>
                                    ))}
                                  </div>
                                  {slot.refs.length > 0 && (
                                    <div className="synthesis-focus-refs">
                                      {slot.refs.map((ref) => (
                                        <span key={`${slot.id}-${ref}`}>{formatEvidenceRef(ref) || ref}</span>
                                      ))}
                                    </div>
                                  )}
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                        {synthesisPlanMissingSlots.length > 0 && (
                          <div>
                            <h4>Missing focus slots</h4>
                            <div className="synthesis-missing-list">
                              {synthesisPlanMissingSlots.map((slot) => (
                                <span key={`missing-${slot.id}`} title={slot.reason || undefined}>
                                  {slot.label}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                    {synthesisPlanGuidance.length > 0 && (
                      <ul className="synthesis-guidance-list">
                        {synthesisPlanGuidance.map((item, idx) => (
                          <li key={`synthesis-guidance-${idx}`}>{item}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
                {reportMultimodalQuality && (
                  <div className="multimodal-quality-block">
                    <strong>Multimodal quality</strong>
                    <div className="multimodal-quality-grid">
                      <div>Evidence packets</div>
                      <div>{formatCount(reportMultimodalTotals.evidence_packets)}</div>
                      <div>Vision failures</div>
                      <div>
                        {formatCount(reportMultimodalTotals.vision_failures)}
                        {" "}
                        ({formatPercent(reportMultimodalTotals.vision_failure_rate)})
                      </div>
                      <div>OCR fallback calls</div>
                      <div>
                        {formatCount(reportMultimodalTotals.ocr_fallback_calls)}
                        {" "}
                        ({formatPercent(reportMultimodalTotals.ocr_dependency_rate)})
                      </div>
                      <div>Caption-first skips</div>
                      <div>{formatCount(reportMultimodalTotals.caption_first_skipped_vision)}</div>
                      <div>Skipped media assets</div>
                      <div>{formatCount(reportMultimodalTotals.missing_or_skipped_assets)}</div>
                    </div>
                    {reportMultimodalFlags.length > 0 && (
                      <div className="quality-flag-row">
                        {reportMultimodalFlags.slice(0, 4).map((flag) => (
                          <span key={flag} className="quality-flag">{formatQualityFlag(flag)}</span>
                        ))}
                      </div>
                    )}
                    <div className="multimodal-quality-grid compact">
                      {Object.entries(reportMultimodalByModality).map(([modality, block]) => {
                        const safeBlock = asObject(block) || {};
                        return (
                          <div key={modality} className="multimodal-quality-modality">
                            <strong>{humanizeKey(modality)}</strong>
                            <span>Caption anchors: {formatCount(safeBlock.caption_anchored_count)}</span>
                            <span>Caption-first skips: {formatCount(safeBlock.caption_first_skipped_vision)}</span>
                            <span>OCR-dependent: {formatCount(safeBlock.ocr_dependent_count)}</span>
                            <span>Skipped assets: {formatCount(safeBlock.missing_or_skipped_assets)}</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
                {reportLatencyProfile && (
                  <div className="multimodal-quality-block">
                    <strong>Latency profile</strong>
                    <div className="multimodal-quality-grid">
                      <div>Total known time</div>
                      <div>{formatDurationSeconds(reportLatencyProfile.total_known_seconds)}</div>
                      <div>Slowest stage</div>
                      <div>{humanizeKey(reportLatencyProfile.slowest_stage || "unknown")}</div>
                      {Number(reportLatencyPromptTotals.max_prompt_seconds || 0) > 0 && (
                        <>
                          <div>Slowest prompt call</div>
                          <div>
                            {formatDurationSeconds(reportLatencyPromptTotals.max_prompt_seconds)}
                            {reportLatencyPromptTotals.max_prompt_seconds_modality
                              ? ` (${humanizeKey(reportLatencyPromptTotals.max_prompt_seconds_modality)})`
                              : ""}
                          </div>
                        </>
                      )}
                    </div>
                    {reportLatencyFlags.length > 0 && (
                      <div className="quality-flag-row">
                        {reportLatencyFlags.map((flag) => (
                          <span key={flag} className="quality-flag">{formatQualityFlag(flag)}</span>
                        ))}
                      </div>
                    )}
                    {reportLatencyBottlenecks.length > 0 && (
                      <div className="multimodal-quality-grid compact">
                        {reportLatencyBottlenecks.map((block, idx) => (
                          <div key={`${block.stage || "stage"}-${idx}`} className="multimodal-quality-modality">
                            <strong>{humanizeKey(block.stage || `Stage ${idx + 1}`)}</strong>
                            <span>{formatDurationSeconds(block.duration_seconds)}</span>
                            {block.execution?.timed_out && (
                              <span>Subprocess timeout</span>
                            )}
                            {Number(block.prompt_budget?.max_prompt_seconds || 0) > 0 && (
                              <span>Slowest prompt: {formatDurationSeconds(block.prompt_budget.max_prompt_seconds)}</span>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                {reportPromptBudget && (
                  <div className="multimodal-quality-block">
                    <strong>Context budget</strong>
                    <div className="multimodal-quality-grid">
                      <div>Prompt calls</div>
                      <div>{formatCount(reportPromptBudgetTotals.prompt_calls)}</div>
                      <div>Largest prompt</div>
                      <div>
                        {formatCount(reportPromptBudgetTotals.max_prompt_chars)}
                        {reportPromptBudgetTotals.max_prompt_modality
                          ? ` chars (${humanizeKey(reportPromptBudgetTotals.max_prompt_modality)})`
                          : " chars"}
                      </div>
                      <div>Average prompt</div>
                      <div>{formatCount(Math.round(Number(reportPromptBudgetTotals.average_prompt_chars || 0)))} chars</div>
                    </div>
                    {reportPromptBudgetFlags.length > 0 && (
                      <div className="quality-flag-row">
                        {reportPromptBudgetFlags.slice(0, 4).map((flag) => (
                          <span key={flag} className="quality-flag">{formatQualityFlag(flag)}</span>
                        ))}
                      </div>
                    )}
                    <div className="multimodal-quality-grid compact">
                      {Object.entries(reportPromptBudgetByModality).map(([modality, block]) => {
                        const safeBlock = asObject(block) || {};
                        return (
                          <div key={modality} className="multimodal-quality-modality">
                            <strong>{humanizeKey(modality)}</strong>
                            <span>Calls: {formatCount(safeBlock.prompt_calls)}</span>
                            <span>Max chars: {formatCount(safeBlock.max_prompt_chars)}</span>
                            <span>Blocks: {formatCount(safeBlock.max_prompt_blocks)}</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
                {lastError && <div className="error-text">Last error: {lastError}</div>}
              </div>
            </details>

            <details className="subsection">
              <summary>Recent Events (ET)</summary>
              <ul className="events-list">
                {eventHistory.slice(0, 6).map((event, idx) => (
                  <li key={`${event.ts}-${idx}`} className={event.level}>
                    <span className="event-time">{event.ts}</span>
                    <span>{event.text}</span>
                  </li>
                ))}
              </ul>
            </details>

            {reportPayload?.summary_json && (
              <details className="subsection">
                <summary>Summary JSON Preview</summary>
                <pre>{JSON.stringify(reportPayload.summary_json, null, 2).slice(0, 2000)}</pre>
              </details>
            )}
          </div>
        </section>
      </main>

      {detailViewOpen && reportPayload && (
        <div className="detail-modal-backdrop" onClick={closeDetailView}>
          <section
            role="dialog"
            aria-label="Detailed Analysis"
            className={`detail-modal card${detailViewExpanded ? " is-expanded" : ""}`}
            style={{
              "--detail-text-zoom": detailTextZoom,
              "--detail-modal-size": detailModalSize,
              "--detail-modal-x": `${detailViewExpanded ? 0 : detailModalOffset.x}px`,
              "--detail-modal-y": `${detailViewExpanded ? 0 : detailModalOffset.y}px`,
            }}
            onClick={(event) => event.stopPropagation()}
          >
            <header
              className="detail-modal-header"
              onPointerDown={handleDetailModalDragStart}
              title={detailViewExpanded ? "Restore size before moving this report window." : "Drag this header to move the report window."}
            >
              <div className="detail-modal-title">
                <h3>Detailed Analysis · Job #{selectedJob?.job_id}</h3>
                <span>{detailViewExpanded ? "Expanded reader view" : "Drag header to move"}</span>
              </div>
              <div className="detail-modal-controls" aria-label="Detailed analysis controls">
                <button
                  type="button"
                  onClick={handleDetailExpandedToggle}
                >
                  {detailViewExpanded ? "Restore Size" : "Expand Window"}
                </button>
                <div className="detail-window-controls" aria-label="Window size controls">
                  <span className="detail-control-label">Window</span>
                  <button
                    type="button"
                    onClick={() => adjustDetailModalSize(-DETAIL_MODAL_SIZE_STEP)}
                    disabled={detailModalSize <= DETAIL_MODAL_SIZE_MIN}
                    aria-label="Make detailed analysis window smaller"
                  >
                    Box-
                  </button>
                  <button
                    type="button"
                    onClick={() => adjustDetailModalSize(DETAIL_MODAL_SIZE_STEP)}
                    disabled={detailModalSize >= DETAIL_MODAL_SIZE_MAX}
                    aria-label="Make detailed analysis window larger"
                  >
                    Box+
                  </button>
                  <button type="button" onClick={resetDetailModalLayout}>
                    Reset Box
                  </button>
                </div>
                <div className="detail-zoom-controls" aria-label="Text zoom controls">
                  <span className="detail-control-label">
                    Text size {Math.round(detailTextZoom * 100)}%
                  </span>
                  <button
                    type="button"
                    onClick={() => adjustDetailTextZoom(-DETAIL_TEXT_ZOOM_STEP)}
                    disabled={detailTextZoom <= DETAIL_TEXT_ZOOM_MIN}
                    aria-label={`Zoom text out, minimum ${Math.round(DETAIL_TEXT_ZOOM_MIN * 100)} percent`}
                    title={`Minimum ${Math.round(DETAIL_TEXT_ZOOM_MIN * 100)}%`}
                  >
                    A-
                  </button>
                  <button
                    type="button"
                    onClick={resetDetailTextZoom}
                    aria-label={`Reset text zoom. Range ${Math.round(DETAIL_TEXT_ZOOM_MIN * 100)} to ${Math.round(DETAIL_TEXT_ZOOM_MAX * 100)} percent`}
                    title={`Text zoom range ${Math.round(DETAIL_TEXT_ZOOM_MIN * 100)}%-${Math.round(DETAIL_TEXT_ZOOM_MAX * 100)}%`}
                  >
                    {Math.round(detailTextZoom * 100)}%
                  </button>
                  <button
                    type="button"
                    onClick={() => adjustDetailTextZoom(DETAIL_TEXT_ZOOM_STEP)}
                    disabled={detailTextZoom >= DETAIL_TEXT_ZOOM_MAX}
                    aria-label={`Zoom text in, maximum ${Math.round(DETAIL_TEXT_ZOOM_MAX * 100)} percent`}
                    title={`Maximum ${Math.round(DETAIL_TEXT_ZOOM_MAX * 100)}%`}
                  >
                    A+
                  </button>
                  <span className="detail-control-range">
                    {Math.round(DETAIL_TEXT_ZOOM_MIN * 100)}%-{Math.round(DETAIL_TEXT_ZOOM_MAX * 100)}%
                  </span>
                </div>
                <button type="button" onClick={closeDetailView}>Close</button>
              </div>
            </header>
            <div className="detail-modal-body">
              {!reportPayload && <p className="empty">No report loaded yet.</p>}
              {reportPayload && (
                <>
                  {rerunRecommended && (
                    <div className="failure-inline">
                      {rerunGuidance(reportSummary, reportProvider)}
                    </div>
                  )}
                  {reportWarnings.length > 0 && (
                    <div className="warning-inline">
                      {reportWarnings.slice(0, 2).map((warning) => (
                        <div key={`detail-warning-${warning}`}>{warning}</div>
                      ))}
                    </div>
                  )}
                  <div className="subsection">
                    <h3>Executive Summary</h3>
                    {paperHeading}
                    {displayExecutiveSectionCards.length === 0 && executiveParagraphs.length === 0 && <p className="empty">No executive summary available.</p>}
                    {displayExecutiveSectionCards.length > 0 && (
                      <div className="executive-section-grid detailed">
                        {displayExecutiveSectionCards.map((card) => (
                          <ExecutiveSectionSummary key={`detail-exec-${card.section}`} card={card} />
                        ))}
                      </div>
                    )}
                    {displayExecutiveSectionCards.length === 0 && executiveBriefRows.length > 0 && (
                      <div className="executive-brief">
                        {executiveBriefRows.map((row) => (
                          <article key={`detail-${row.label}`} className={row.muted ? "muted" : ""}>
                            <h4>{row.label}</h4>
                            <p>{row.text}</p>
                          </article>
                        ))}
                      </div>
                    )}
                    {displayExecutiveSectionCards.length === 0 && executiveParagraphs.map((paragraph, idx) => (
                      <p key={`exec-${idx}`}>{paragraph}</p>
                    ))}
                  </div>

                  {scientificDetailLines.length > 0 && (
                    <div className="subsection">
                      <h3>Scientific Details</h3>
                      <ol className="detail-list detail-list-ordered">
                        {scientificDetailLines.map((line, idx) => (
                          <li key={`detail-scientific-${idx}`}>{cleanSectionLine(line)}</li>
                        ))}
                      </ol>
                      <SectionEvidenceNotes lines={scientificDetailLines} />
                    </div>
                  )}

                  {paperMetaEntries.length > 0 && (
                    <div className="subsection">
                      <h3>Paper Metadata</h3>
                      <div className="detail-meta-grid">
                        {paperMetaEntries.map(([key, value]) => (
                          <div key={key} className="detail-meta-row">
                            <strong>{humanizeKey(key)}</strong>
                            {String(key).toLowerCase() === "authors" ? (
                              <span>
                                {authorSummary.preview || toDisplayLine(value)}
                                {authorSummary.hadTruncation && (
                                  <details className="detail-evidence-footnote">
                                    <summary>
                                      Show extracted author list ({authorSummary.rawCount})
                                    </summary>
                                    <div>{asArray(value).map((item) => String(item || "").trim()).filter(Boolean).join("; ")}</div>
                                  </details>
                                )}
                              </span>
                            ) : (
                              <span>{toDisplayLine(value)}</span>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="subsection">
                    <h3>Introduction</h3>
                    <div
                      className={`section-source-quality-badge ${introductionSourceQuality.className}`}
                      title={introductionSourceQuality.title}
                    >
                      {introductionSourceQuality.label}
                    </div>
                    {introductionDisplayLines.length === 0 && <p className="empty">{introductionDisplayEmptyMessage}</p>}
                    {introductionDisplayLines.length > 0 && (
                      <ol className="detail-list detail-list-ordered">
                        {introductionDisplayLines.map((line, idx) => (
                          <li key={`intro-${idx}`}>{cleanSectionLine(line)}</li>
                        ))}
                      </ol>
                    )}
                    <SectionEvidenceNotes lines={introductionDisplayLines} />
                    {introductionDisplayEvidenceLabels.length > 0 && (
                      <details className="detail-evidence-footnote">
                        <summary>Evidence refs ({introductionDisplayEvidenceLabels.length})</summary>
                        <div>{introductionDisplayEvidenceLabels.join(", ")}</div>
                      </details>
                    )}
                  </div>

                  <div className="subsection">
                    <h3>Methods</h3>
                    <div
                      className={`section-source-quality-badge ${methodsSourceQuality.className}`}
                      title={methodsSourceQuality.title}
                    >
                      {methodsSourceQuality.label}
                    </div>
                    {showMethodsCompactNarrative && (
                      <>
                        <strong>Methods At a Glance</strong>
                        <ol className="detail-list detail-list-ordered">
                          {methodsCompactRowsDisplay.map((row, idx) => (
                            <li
                              key={`methods-compact-${idx}`}
                              className={row.status === "found" ? "" : "detail-list-item-muted"}
                            >
                              {row.line}
                            </li>
                          ))}
                        </ol>
                        <strong>Additional Method Notes</strong>
                      </>
                    )}
                    {methodsDisplayLines.length === 0 && <p className="empty">{methodsFallbackReason || "No methods evidence extracted."}</p>}
                    {methodsDisplayLines.length > 0 && (
                      <ol className="detail-list detail-list-ordered">
                        {methodsDisplayLines.map((line, idx) => (
                          <li key={`methods-${idx}`}>{cleanSectionLine(line)}</li>
                        ))}
                      </ol>
                    )}
                    <SectionEvidenceNotes lines={methodsDisplayLines} />
                    {methodsDisplayEvidenceLabels.length > 0 && (
                      <details className="detail-evidence-footnote">
                        <summary>Evidence refs ({methodsDisplayEvidenceLabels.length})</summary>
                        <div>{methodsDisplayEvidenceLabels.join(", ")}</div>
                      </details>
                    )}
                  </div>

                  <div className="subsection">
                    <h3>Results</h3>
                    <div
                      className={`section-source-quality-badge ${resultsSourceQuality.className}`}
                      title={resultsSourceQuality.title}
                    >
                      {resultsSourceQuality.label}
                    </div>
                    {resultsDisplayLines.length === 0 && totalMediaAssets === 0 && <p className="empty">{resultsFallbackReason || "No results evidence extracted."}</p>}
                    {resultsDisplayLines.length > 0 && (
                      <ol className="detail-list detail-list-ordered">
                        {resultsDisplayLines.map((line, idx) => (
                          <li key={`results-${idx}`}>{cleanSectionLine(line)}</li>
                        ))}
                      </ol>
                    )}
                    <SectionEvidenceNotes lines={resultsDisplayLines} />
                    {resultsDisplayEvidenceLabels.length > 0 && (
                      <details className="detail-evidence-footnote">
                        <summary>Evidence refs ({resultsDisplayEvidenceLabels.length})</summary>
                        <div>{resultsDisplayEvidenceLabels.join(", ")}</div>
                      </details>
                    )}
                    {(mainFigures.length > 0 || suppFigures.length > 0 || allTables.length > 0) && (
                      <>
                        <strong>Embedded Figures and Tables</strong>
                        {mediaOverview && <p className="detail-overview">{mediaOverview}</p>}
                        <div className="detail-asset-lanes">
                          {assetSections.map(({ title, items }) => (
                            <div key={title} className="detail-modality-card detail-asset-lane">
                              <h4>{title}</h4>
                              {items.length === 0 && title === "Supplementary Figures" && suppExpectedRefs.length > 0 && (
                                <p className="empty">
                                  {`No supplementary files were loaded. Supplementary refs mentioned in text (${suppExpectedRefs.length}): ${suppExpectedRefs.join(", ")}.`}
                                </p>
                              )}
                              {items.length === 0 && !(title === "Supplementary Figures" && suppExpectedRefs.length > 0) && <p className="empty">No assets.</p>}
                              {items.length > 0 && (
                                <div className="detail-asset-row-scroll">
                                  <ul className="detail-asset-row">
                                    {items.map((item, idx) => {
                                      const proxiedImageHref = item.image_url ? toApiMediaUrl(item.image_url) : "";
                                      const proxiedSourceHref = item.source_proxy_url
                                        ? toApiMediaUrl(item.source_proxy_url)
                                        : item.asset_url
                                          ? toApiMediaUrl(item.asset_url)
                                          : "";
                                      const assetHref = item.asset_url ? toApiMediaUrl(item.asset_url) : proxiedSourceHref;
                                      const sourceHref = proxiedSourceHref || assetHref || proxiedImageHref;
                                      const imageHref = proxiedImageHref || (isImageHref(sourceHref) ? sourceHref : "");
                                      const hasOpenableAsset = Boolean(sourceHref || imageHref);
                                      const tablePreview = normalizeTablePreview(item.table_preview);
                                      const compactPreview = compactTablePreview(item.table_preview, 8, 8);
                                      const label = assetLabel(item, `asset ${idx + 1}`);
                                      const legend = assetLegend(item);
                                      const displayLegend = displayAssetLegend(item);
                                      const viewerTitle = legend || item.caption || item.anchor || title;
                                      return (
                                        <li key={`${title}-${item.chunk_id || idx}`} className="detail-asset-card">
                                          <div className="detail-asset-title" title={viewerTitle}>
                                            {label}
                                          </div>
                                          <div
                                            className={`detail-asset-legend ${displayLegend ? "" : "missing"}`.trim()}
                                            title={legend || "Legend unavailable from source extraction."}
                                          >
                                            {displayLegend || "Legend unavailable from source extraction."}
                                          </div>
                                          {legend && legend !== displayLegend ? (
                                            <details className="detail-full-legend">
                                              <summary>Full extracted legend</summary>
                                              <p>{legend}</p>
                                            </details>
                                          ) : null}
                                          <div className="detail-asset-meta">
                                            <span>{item.anchor || "anchor:n/a"}</span>
                                            {item.page && <span>{mediaPageLabel(item)}</span>}
                                            {imageHref ? (
                                              <button
                                                type="button"
                                                className="detail-link-button"
                                                onClick={() => openAssetViewer(imageHref, viewerTitle, "image")}
                                              >
                                                Open image
                                              </button>
                                            ) : sourceHref ? (
                                              <button
                                                type="button"
                                                className="detail-link-button"
                                                onClick={() => openAssetViewer(sourceHref, viewerTitle)}
                                              >
                                                Open asset
                                              </button>
                                            ) : (
                                              <span>No preview file</span>
                                            )}
                                            {sourceHref ? (
                                              <a className="detail-link-anchor" href={sourceHref} target="_blank" rel="noreferrer">
                                                Open source
                                              </a>
                                            ) : null}
                                            {tablePreview && (
                                              <button
                                                type="button"
                                                className="detail-link-button"
                                                onClick={() =>
                                                  openTableViewer(viewerTitle, tablePreview, sourceHref, imageHref)
                                                }
                                              >
                                                Open table view
                                              </button>
                                            )}
                                          </div>
                                          {imageHref && (
                                            <button
                                              type="button"
                                              className="detail-icon-button"
                                              onClick={() => openAssetViewer(imageHref, viewerTitle, "image")}
                                            >
                                              <img
                                                className="detail-asset-icon"
                                                src={imageHref}
                                                alt={viewerTitle}
                                                onError={(event) => {
                                                  if (proxiedImageHref && event.currentTarget.src !== proxiedImageHref) {
                                                    event.currentTarget.src = proxiedImageHref;
                                                  }
                                                }}
                                              />
                                              <span>Enlarge</span>
                                            </button>
                                          )}
                                          {!imageHref && hasOpenableAsset && (
                                            <button
                                              type="button"
                                              className="detail-icon-button"
                                              onClick={() => openAssetViewer(sourceHref, viewerTitle)}
                                            >
                                              <div className="detail-asset-icon detail-asset-icon-placeholder">
                                                {isPdfHref(sourceHref) ? "PDF" : "ASSET"}
                                              </div>
                                              <span>{isPdfHref(sourceHref) ? "Open PDF" : "Open asset"}</span>
                                            </button>
                                          )}
                                          {compactPreview && (
                                            <details className="detail-inline-preview">
                                              <summary>{imageHref ? "Extracted table · verify against image" : "Quick table preview"}</summary>
                                              <div className="detail-table-preview">
                                                <div className="detail-table-caption">
                                                  Preview ({compactPreview.totalRows} rows, {compactPreview.totalCols} columns)
                                                </div>
                                                <table>
                                                  {compactPreview.columns.length > 0 && (
                                                    <thead>
                                                      <tr>
                                                        {compactPreview.columns.map((col, colIdx) => (
                                                          <th key={`${item.chunk_id || idx}-col-${colIdx}`}>{col}</th>
                                                        ))}
                                                      </tr>
                                                    </thead>
                                                  )}
                                                  <tbody>
                                                    {compactPreview.rows.map((row, rowIdx) => (
                                                      <tr key={`${item.chunk_id || idx}-row-${rowIdx}`}>
                                                        {row.map((cell, cellIdx) => (
                                                          <td key={`${item.chunk_id || idx}-cell-${rowIdx}-${cellIdx}`}>{cell}</td>
                                                        ))}
                                                      </tr>
                                                    ))}
                                                  </tbody>
                                                </table>
                                              </div>
                                            </details>
                                          )}
                                        </li>
                                      );
                                    })}
                                  </ul>
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      </>
                    )}
                  </div>

                  <div className="subsection">
                    <h3>Conclusion</h3>
                    <div
                      className={`section-source-quality-badge ${conclusionSourceQuality.className}`}
                      title={conclusionSourceQuality.title}
                    >
                      {conclusionSourceQuality.label}
                    </div>
                    {conclusionDisplayLines.length === 0 && <p className="empty">{conclusionDisplayEmptyMessage}</p>}
                    {conclusionDisplayLines.length > 0 && (
                      <ol className="detail-list detail-list-ordered">
                        {conclusionDisplayLines.map((line, idx) => (
                          <li key={`conclusion-${idx}`}>{cleanSectionLine(line)}</li>
                        ))}
                      </ol>
                    )}
                    <SectionEvidenceNotes lines={conclusionDisplayLines} />
                    {conclusionDisplayEvidenceLabels.length > 0 && (
                      <details className="detail-evidence-footnote">
                        <summary>Evidence refs ({conclusionDisplayEvidenceLabels.length})</summary>
                        <div>{conclusionDisplayEvidenceLabels.join(", ")}</div>
                      </details>
                    )}
                  </div>

                  <div className="subsection">
                    <h3>Discussion</h3>
                    <div
                      className={`section-source-quality-badge ${discussionSourceQuality.className}`}
                      title={discussionSourceQuality.title}
                    >
                      {discussionSourceQuality.label}
                    </div>
                    {discussionDisplayLines.length === 0 && <p className="empty">{discussionFallbackReason || "No discussion evidence extracted."}</p>}
                    {discussionDisplayLines.length > 0 && (
                      <ol className="detail-list detail-list-ordered">
                        {discussionDisplayLines.map((line, idx) => (
                          <li key={`discussion-${idx}`}>{cleanSectionLine(line)}</li>
                        ))}
                      </ol>
                    )}
                    <SectionEvidenceNotes lines={discussionDisplayLines} />
                    {discussionDisplayEvidenceLabels.length > 0 && (
                      <details className="detail-evidence-footnote">
                        <summary>Evidence refs ({discussionDisplayEvidenceLabels.length})</summary>
                        <div>{discussionDisplayEvidenceLabels.join(", ")}</div>
                      </details>
                    )}
                  </div>

                  {(discrepancyLines.length > 0 || uncertaintyLines.length > 0) && (
                    <details className="subsection">
                      <summary>Quality Checks</summary>
                      {discrepancyOverview && <p className="detail-overview">{discrepancyOverview}</p>}
                      {discrepancyLines.length > 0 && (
                        <>
                          <strong>Discrepancy Flags (Manual Verification Required)</strong>
                          <ol className="detail-list detail-list-ordered">
                            {discrepancyLines.map((line, idx) => (
                              <li key={`disc-${idx}`}>{line}</li>
                            ))}
                          </ol>
                        </>
                      )}
                      {uncertaintyLines.length > 0 && (
                        <>
                          <strong>Uncertainty and Coverage Gaps</strong>
                          <ol className="detail-list detail-list-ordered">
                            {uncertaintyLines.map((line, idx) => (
                              <li key={`unc-${idx}`}>{line}</li>
                            ))}
                          </ol>
                        </>
                      )}
                    </details>
                  )}

                  {structuredSummary && (
                    <details className="subsection">
                      <summary>Raw Structured JSON</summary>
                      <pre>{JSON.stringify(structuredSummary, null, 2)}</pre>
                    </details>
                  )}
                </>
              )}
            </div>
            <footer className="detail-modal-footer">
              Drag the title bar to move. Use Box+ / Box- or the lower-right corner to resize. Text zoom range:{" "}
              {Math.round(DETAIL_TEXT_ZOOM_MIN * 100)}%-{Math.round(DETAIL_TEXT_ZOOM_MAX * 100)}%.
            </footer>
            <span className="detail-resize-cue" aria-hidden="true" />
          </section>
        </div>
      )}

      {assetViewer && reportPayload && (
        <div className="detail-image-backdrop" onClick={() => setAssetViewer(null)}>
          <section role="dialog" aria-label="Asset viewer" className="detail-image-modal card" onClick={(event) => event.stopPropagation()}>
            <header className="detail-modal-header">
              <h3>
                {assetViewer.title || (assetViewer.kind === "table" ? "Table" : assetViewer.kind === "document" ? "Document" : "Image")}
              </h3>
              <div className="detail-image-actions">
                {(assetViewer.kind !== "table" && assetViewer.src) && (
                  <a href={assetViewer.src} target="_blank" rel="noreferrer">
                    Open in browser
                  </a>
                )}
                {assetViewer.kind === "image" && (
                  <>
                    <button type="button" aria-label="Zoom image out" onClick={() => adjustImageZoom(-0.25)}>-</button>
                    <button type="button" aria-label="Reset image zoom" onClick={resetImageZoom}>100%</button>
                    <button type="button" aria-label="Zoom image in" onClick={() => adjustImageZoom(0.25)}>+</button>
                    <span className="detail-zoom-badge">{Math.round((assetViewer.zoom || 1) * 100)}%</span>
                  </>
                )}
                {assetViewer.kind === "table" && assetViewer.imageHref && assetViewer.imageHref !== assetViewer.sourceHref && (
                  <a href={assetViewer.imageHref} target="_blank" rel="noreferrer">Open image</a>
                )}
                {(assetViewer.kind === "table" && assetViewer.sourceHref) && (
                  <a href={assetViewer.sourceHref} target="_blank" rel="noreferrer">
                    Open source
                  </a>
                )}
                <button onClick={() => setAssetViewer(null)}>Close</button>
              </div>
            </header>
            {assetViewer.kind === "table" ? (
              <div className="detail-image-stage detail-table-stage">
                <div className="detail-table-preview detail-table-preview-large">
                  <div className="detail-table-caption">
                    {assetViewer.imageHref ? "Extracted table · verify against image" : "Full table view"} ({assetViewer.tablePreview?.totalRows || 0} rows, {assetViewer.tablePreview?.totalCols || 0} columns)
                  </div>
                  <table>
                    {assetViewer.tablePreview?.columns?.length > 0 && (
                      <thead>
                        <tr>
                          {assetViewer.tablePreview.columns.map((col, colIdx) => (
                            <th key={`viewer-col-${colIdx}`}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                    )}
                    <tbody>
                      {asArray(assetViewer.tablePreview?.rows).map((row, rowIdx) => (
                        <tr key={`viewer-row-${rowIdx}`}>
                          {asArray(row).map((cell, cellIdx) => (
                            <td key={`viewer-cell-${rowIdx}-${cellIdx}`}>{cell}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : assetViewer.kind === "document" ? (
              <div className="detail-image-stage detail-document-stage">
                <iframe
                  className="detail-document-frame"
                  src={assetViewer.src}
                  title={assetViewer.title || "Document"}
                />
              </div>
            ) : (
              <div className="detail-image-stage">
                <img
                  className="detail-image-full"
                  src={assetViewer.src}
                  alt={assetViewer.title || "Image"}
                  style={{
                    width: `${Math.round((assetViewer.zoom || 1) * 100)}%`,
                    maxWidth: "none",
                  }}
                />
              </div>
            )}
          </section>
        </div>
      )}

      <footer className={`event-bar ${eventBar.level}`} role="status">
        <span>{eventBar.text}</span>
        <span>{eventBar.ts}</span>
      </footer>
    </div>
  );
}
