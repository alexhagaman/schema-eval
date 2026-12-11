const toPath = (pts, w, h, pad) =>
  pts.map((p, i) => {
    const x = pad + p.x * (w - 2 * pad);
    const y = h - pad - p.y * (h - 2 * pad);
    return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

export function renderCurvesSvg(roc, pr) {
  const w = 360, h = 210, pad = 26;
  return `
    <svg viewBox="0 0 ${w} ${h}" aria-label="ROC and PR curves">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#444746" stroke-dasharray="4 4" />
      <path d="${toPath(roc, w, h, pad)}" fill="none" stroke="#00BCD4" stroke-width="2.2" />
      <path d="${toPath(pr, w, h, pad)}" fill="none" stroke="#FF00FF" stroke-width="2.2" />
      <text x="${pad}" y="16" fill="#C4C7C5" font-size="10">1.0</text>
      <text x="${w - pad - 14}" y="${h - 8}" fill="#C4C7C5" font-size="10">1.0</text>
    </svg>
    <div class="legend">
      <span style="color:#00BCD4">━ ROC Curve</span>
      <span style="color:#FF00FF">━ Precision-Recall</span>
    </div>
  `;
}

export function renderEceSvg(binStats) {
  const w = 360, h = 210, pad = 26;
  const innerW = w - 2 * pad;
  const innerH = h - 2 * pad;
  const barW = innerW / binStats.length;

  const bars = binStats.map((b, i) => {
    if (!b.count) return "";
    const barH = b.acc * innerH;
    const x = pad + i * barW + 2;
    const y = h - pad - barH;
    return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 4).toFixed(1)}" height="${barH.toFixed(1)}" fill="#6495ED" opacity="0.85" />`;
  }).join("");

  return `
    <svg viewBox="0 0 ${w} ${h}" aria-label="Reliability diagram">
      ${bars}
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#FFCD33" stroke-width="1.8" stroke-dasharray="4 4" />
      <text x="${pad}" y="16" fill="#C4C7C5" font-size="10">Accuracy</text>
      <text x="${w - pad - 54}" y="${h - 8}" fill="#C4C7C5" font-size="10">Confidence</text>
    </svg>
    <div class="legend">
      <span style="color:#6495ED">■ Empirical Accuracy</span>
      <span style="color:#FFCD33">┈ Perfect Calibration</span>
    </div>
  `;
}