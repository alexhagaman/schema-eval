export function evaluateFields(records, schema) {
  const fields = Object.keys(schema);
  const stats = Object.fromEntries(fields.map((f) => [f, { tp: 0, fp: 0, fn: 0, typeErr: 0 }]));
  let schemaValid = 0;

  for (const row of records) {
    const pred = row.pred && typeof row.pred === "object" ? row.pred : {};
    const truth = row.truth && typeof row.truth === "object" ? row.truth : {};
    let rowOk = true;

    for (const f of fields) {
      const expectedType = schema[f];
      const hasPred = pred[f] !== undefined && pred[f] !== null && pred[f] !== "";
      const hasTruth = truth[f] !== undefined && truth[f] !== null && truth[f] !== "";
      const typeOk = !hasPred || (expectedType === "array" ? Array.isArray(pred[f]) : typeof pred[f] === expectedType);

      if (!typeOk) { stats[f].typeErr += 1; rowOk = false; }
      if (hasPred && hasTruth && JSON.stringify(pred[f]) === JSON.stringify(truth[f])) {
        stats[f].tp += 1;
      } else {
        if (hasPred) stats[f].fp += 1;
        if (hasTruth) stats[f].fn += 1;
      }
    }
    if (rowOk) schemaValid += 1;
  }

  const rows = fields.map((f) => {
    const { tp, fp, fn, typeErr } = stats[f];
    const p = tp + fp ? tp / (tp + fp) : 0;
    const r = tp + fn ? tp / (tp + fn) : 0;
    const f1 = p + r ? (2 * p * r) / (p + r) : 0;
    return { field: f, precision: p, recall: r, f1, typeErr };
  });

  const macroF1 = rows.reduce((s, r) => s + r.f1, 0) / (rows.length || 1);
  return { rows, macroF1, schemaValidRate: records.length ? schemaValid / records.length : 1 };
}

export function evaluateClassification(records, threshold = 0.5, nBins = 10) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const r of records) {
    const predPos = r.prob >= threshold;
    if (predPos && r.label === 1) tp += 1;
    else if (predPos && r.label === 0) fp += 1;
    else if (!predPos && r.label === 1) fn += 1;
    else tn += 1;
  }

  const totalPos = records.filter((r) => r.label === 1).length || 1;
  const totalNeg = records.filter((r) => r.label === 0).length || 1;
  const sorted = [...records].sort((a, b) => b.prob - a.prob);

  const roc = [{ x: 0, y: 0 }];
  const pr = [{ x: 0, y: 1 }];
  let runTp = 0, runFp = 0;
  for (const r of sorted) {
    if (r.label === 1) runTp += 1;
    else runFp += 1;
    roc.push({ x: runFp / totalNeg, y: runTp / totalPos });
    pr.push({ x: runTp / totalPos, y: runTp / (runTp + runFp) });
  }
  roc.push({ x: 1, y: 1 });

  let auc = 0;
  for (let i = 1; i < roc.length; i++) {
    auc += (roc[i].x - roc[i - 1].x) * (roc[i].y + roc[i - 1].y) * 0.5;
  }

  const bins = Array.from({ length: nBins }, () => ({ count: 0, pSum: 0, ySum: 0 }));
  for (const r of records) {
    const p = Math.min(Math.max(r.prob, 0), 1);
    const idx = Math.min(Math.floor(p * nBins), nBins - 1);
    bins[idx].count += 1;
    bins[idx].pSum += p;
    bins[idx].ySum += r.label;
  }

  let ece = 0;
  const n = records.length || 1;
  const binStats = bins.map((b, idx) => {
    if (!b.count) return { idx, count: 0, conf: (idx + 0.5) / nBins, acc: 0 };
    const conf = b.pSum / b.count;
    const acc = b.ySum / b.count;
    ece += (b.count / n) * Math.abs(acc - conf);
    return { idx, count: b.count, conf, acc };
  });

  return { tp, fp, fn, tn, auc, ece, roc, pr, binStats };
}