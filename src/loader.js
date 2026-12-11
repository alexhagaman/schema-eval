export function parseEvalText(text, filename = "") {
  const trimmed = text.trim();
  if (!trimmed) return [];

  if (filename.endsWith(".csv") || (!trimmed.startsWith("{") && !trimmed.startsWith("["))) {
    return parseCsv(trimmed);
  }

  const rows = trimmed.startsWith("[")
    ? JSON.parse(trimmed)
    : trimmed.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));

  return rows.map((r, i) => ({
    id: r.id ?? `row-${i}`,
    pred: r.pred ?? null,
    truth: r.truth ?? null,
    prob: Number(r.prob ?? 0.5),
    label: Number(r.label ?? 0),
  }));
}

function parseCsv(text) {
  const lines = text.split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = splitCsvLine(lines[0]);
  return lines.slice(1).map((line, i) => {
    const vals = splitCsvLine(line);
    const obj = Object.fromEntries(headers.map((h, idx) => [h.trim(), vals[idx] ?? ""]));
    return {
      id: obj.id || `row-${i}`,
      pred: obj.pred ? safeJson(obj.pred) : null,
      truth: obj.truth ? safeJson(obj.truth) : null,
      prob: Number(obj.prob ?? 0.5),
      label: Number(obj.label ?? 0),
    };
  });
}

function splitCsvLine(line) {
  const out = [];
  let cur = "";
  let inQuotes = false;
  for (const ch of line) {
    if (ch === '"') inQuotes = !inQuotes;
    else if (ch === "," && !inQuotes) { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

function safeJson(str) {
  try { return JSON.parse(str); } catch { return str; }
}