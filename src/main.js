import { parseEvalText } from "./loader.js";
import { evaluateFields, evaluateClassification } from "./metrics.js";
import { renderCurvesSvg, renderEceSvg } from "./charts.js";

const SCHEMA = { entity: "string", amount: "number", tags: "array" };

const SAMPLE_JSONL = [
  { id: "r1", pred: { entity: "Acme", amount: 120, tags: ["saas"] }, truth: { entity: "Acme", amount: 120, tags: ["saas"] }, prob: 0.94, label: 1 },
  { id: "r2", pred: { entity: "Beta", amount: 45, tags: ["cloud"] }, truth: { entity: "Beta", amount: 45, tags: ["cloud"] }, prob: 0.88, label: 1 },
  { id: "r3", pred: { entity: "Core", amount: "99", tags: ["ml"] }, truth: { entity: "Core", amount: 99, tags: ["ml"] }, prob: 0.76, label: 0 },
  { id: "r4", pred: { entity: "Delta", amount: null, tags: ["ai"] }, truth: { entity: "Delta", amount: 300, tags: ["ai"] }, prob: 0.81, label: 1 },
  { id: "r5", pred: { entity: "Echo", amount: 15, tags: [] }, truth: { entity: "Echo", amount: 15, tags: ["ops"] }, prob: 0.62, label: 0 },
  { id: "r6", pred: { entity: "Foxtrot", amount: 210, tags: ["rag"] }, truth: { entity: "Foxtrot", amount: 210, tags: ["rag"] }, prob: 0.91, label: 1 },
  { id: "r7", pred: { entity: "Golf", amount: 55, tags: ["eval"] }, truth: { entity: "Hotel", amount: 50, tags: ["eval"] }, prob: 0.34, label: 0 },
  { id: "r8", pred: { entity: "India", amount: 80, tags: "llm" }, truth: { entity: "India", amount: 80, tags: ["llm"] }, prob: 0.72, label: 1 },
  { id: "r9", pred: { entity: "Juliet", amount: 12, tags: null }, truth: { entity: "Juliet", amount: 12, tags: ["data"] }, prob: 0.18, label: 0 },
  { id: "r10", pred: { entity: "Kilo", amount: 640, tags: ["gpu", "ml"] }, truth: { entity: "Kilo", amount: 640, tags: ["gpu"] }, prob: 0.41, label: 1 },
  { id: "r11", pred: { entity: "Lima", amount: 25, tags: ["api"] }, truth: { entity: "Lima", amount: 25, tags: ["api"] }, prob: 0.22, label: 0 },
  { id: "r12", pred: { entity: "Mike", amount: 510, tags: ["sdk"] }, truth: { entity: "Mike", amount: 510, tags: ["sdk"] }, prob: 0.85, label: 1 },
].map((x) => JSON.stringify(x)).join("\n");

const els = {
  fileInput: document.getElementById("file-input"),
  threshold: document.getElementById("threshold"),
  threshVal: document.getElementById("thresh-val"),
  scorecard: document.getElementById("scorecard"),
  fieldTable: document.getElementById("field-table"),
  confusionView: document.getElementById("confusion-view"),
  curvesView: document.getElementById("curves-view"),
  eceView: document.getElementById("ece-view"),
};

let records = parseEvalText(SAMPLE_JSONL);
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function render() {
  const thresh = Number(els.threshold.value);
  els.threshVal.textContent = thresh.toFixed(2);

  const ext = evaluateFields(records, SCHEMA);
  const cls = evaluateClassification(records, thresh);

  els.scorecard.innerHTML = `
    <span>Rows: <strong>${records.length}</strong></span>
    <span>Schema Valid: <strong>${(ext.schemaValidRate * 100).toFixed(1)}%</strong></span>
    <span>Macro F1: <strong>${ext.macroF1.toFixed(3)}</strong></span>
    <span>ROC-AUC: <strong>${cls.auc.toFixed(3)}</strong></span>
    <span>ECE (10-bin): <strong>${cls.ece.toFixed(4)}</strong></span>
  `;

  els.fieldTable.innerHTML = `
    <table>
      <thead><tr><th>Field</th><th>Precision</th><th>Recall</th><th>F1</th><th>Type Err</th></tr></thead>
      <tbody>
        ${ext.rows.map((r) => `
          <tr>
            <td class="mono">${escapeHtml(r.field)}</td>
            <td>${r.precision.toFixed(2)}</td>
            <td>${r.recall.toFixed(2)}</td>
            <td><strong>${r.f1.toFixed(2)}</strong></td>
            <td>${r.typeErr}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;

  els.confusionView.innerHTML = `
    <div class="cm-grid">
      <div class="cm-cell cm-tp"><strong>${cls.tp}</strong><span>True Positive</span></div>
      <div class="cm-cell cm-fp"><strong>${cls.fp}</strong><span>False Positive</span></div>
      <div class="cm-cell cm-fn"><strong>${cls.fn}</strong><span>False Negative</span></div>
      <div class="cm-cell cm-tn"><strong>${cls.tn}</strong><span>True Negative</span></div>
    </div>
  `;

  els.curvesView.innerHTML = renderCurvesSvg(cls.roc, cls.pr);
  els.eceView.innerHTML = renderEceSvg(cls.binStats);
}

els.threshold.addEventListener("input", render);
els.fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (file) { records = parseEvalText(await file.text(), file.name); render(); }
});

window.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dragover"); });
window.addEventListener("dragleave", () => document.body.classList.remove("dragover"));
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  document.body.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) { records = parseEvalText(await file.text(), file.name); render(); }
});

render();
