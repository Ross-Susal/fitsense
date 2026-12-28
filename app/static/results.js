"use strict";
// Results page: loads the last analysis (from sessionStorage after submit, else /api/last-result)
// and renders measurements, body shape, overlays and size recommendations.
const $ = (s) => document.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const state = { unit: "cm", measurements: null, gender: null, fit: "regular", overlays: null, tab: "person" };
const TAB_HELP = {person: "Only you, background removed, scaled so your body is as tall as the height you entered (ruler in cm).", edges: "Gradient maps like the reference analysis images: left, the horizontal gradient |Gx| (vertical edges bright — the inner arm/torso wall shows as its own line inside the green silhouette outline); right, Canny edges. The chest width is read from the arm/torso walls in the horizontal-gradient panel.", lines: "Front: shoulder width bar and the levels used. Dashed = armpit. The green chest/underbust lines are the gradient-grid readings (thin lines = every scanned row of the chest band, thick line with red dots = the row used); the magenta outline is the reconstructed torso with arms removed, which the waist/hip lines span.", frontal: "Your front photo straightened square-on: if you were turned, each row is stretched by 1/cos(angle) (shoulders and hips corrected by their own angles) to undo the foreshortening. This is a warp of your photo for checking — it is not a generated photo, and the measurements use the same geometric correction analytically, not these pixels."};

// ---------- render
const toDisp = (cm) => (state.unit === "cm" ? cm : cm / 2.54).toFixed(1);
const toCm = (v) => (state.unit === "cm" ? v : v * 2.54);
const GROUP_TITLES = {tops: "Tops (shirts & tees)", trousers: "Trousers", lengths: "Lengths"};
function renderTable() {
  // Measurements as compact tiles side by side (grouped tops / trousers / lengths),
  // instead of one long table: same editable values, photo / height+weight / error / source kept per tile.
  const fmt = (v) => (v == null ? "-" : toDisp(v));
  const u = state.unit === "cm" ? "cm" : "in";
  const tile = ([k, m]) => `
    <div class="meas-tile">
      <div class="meas-head"><span>${esc(m.label)}</span><span class="muted">${m.error_cm == null ? "n/a" : "± " + toDisp(m.error_cm) + " " + u}</span></div>
      <input type="number" step="0.1" data-key="${esc(k)}" value="${toDisp(m.cm)}" aria-label="${esc(m.label)} in ${u}">
      <div class="meas-sub">Photo ${fmt(m.photo_cm)} · Height+weight ${fmt(m.prior_cm)} ${u}</div>
      <div class="meas-src">${esc(m.status)}</div>
    </div>`;
  const entries = Object.entries(state.measurements);
  let html = "";
  for (const g of ["tops", "trousers", "lengths"]) {
    const inGroup = entries.filter(([, m]) => (m.group || "tops") === g);
    if (!inGroup.length) continue;
    html += `<div class="meas-group"><div class="meas-group-title"><b>${esc(GROUP_TITLES[g])}</b></div><div class="meas-grid">${inGroup.map(tile).join("")}</div></div>`;
  }
  $("#mtable").innerHTML = html;
}
function renderShape(s) {
  if (!s) { $("#shape").innerHTML = '<p class="muted">Body shape could not be determined from your measurements.</p>'; return; }
  $("#shape").innerHTML = `<p><b>${esc(s.top)}</b> <span class="muted">(${Math.round(s.p * 100)}% match${s.certain ? "" : ", not clear-cut"})</span> – ${esc(s.text)}</p>` +
    s.all.map((x) => `<div class="bar"><span>${esc(x.shape)}</span><i style="width:${Math.round(x.p * 100)}%"></i><em>${Math.round(x.p * 100)}%</em></div>`).join("");
}
function renderOverlays() {
  const o = state.overlays; if (!o) { $("#overlays").innerHTML = ""; return; }
  $("#tab-help").textContent = TAB_HELP[state.tab];
  if (state.tab === "frontal") {
    $("#overlays").innerHTML = o.frontal_front ? `<img alt="frontalised front" src="data:image/jpeg;base64,${o.frontal_front}">` : "";
    return;
  }
  $("#overlays").innerHTML = ["front", "side"]
    .filter((v) => o[state.tab + "_" + v])
    .map((v) => `<img alt="${state.tab} ${v}" src="data:image/jpeg;base64,${o[state.tab + "_" + v]}">`).join("");
}
function renderRecs(recs) {
  $("#recs").innerHTML = recs.map((c) => `
    <div class="card cat"><h3>${esc(c.label)}: size ${esc(c.best)}<span class="badge ${esc(c.confidence)}">${esc(c.confidence)} confidence</span></h3>
    <ul class="notes">${c.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
    <div class="opts">${c.options.map((o) => `
      <div class="opt ${o.role === "recommended" ? "best" : ""} ${o.in_stock ? "" : "out"}">
        <div class="role">${esc(o.role)}</div><div class="size">${esc(o.size)}</div>
        <div class="stock ${o.in_stock ? "in" : "no"}">${o.in_stock ? o.products.length + " in stock" : "Out of stock"}</div>
        <div class="prods">${o.products.map((p) => `<div class="prod">${p.is_image ? `<img loading="lazy" src="${esc(p.url)}" alt="">` : ""}${esc(p.name)}</div>`).join("")}</div>
      </div>`).join("")}</div></div>`).join("");
}
function render(data) {
  let qualityLine = "";
  if (data.quality) {
    const pose = data.pose || {};
    const qf = Math.round(data.quality.front.score * 100), qs = Math.round(data.quality.side.score * 100);
    qualityLine = `<div class="warn">Photo quality — front ${qf}% · side ${qs}% (shoulders turned ${pose.torso_yaw_deg ?? pose.front_yaw_deg ?? "-"}°, hips ${pose.pelvis_yaw_deg ?? "-"}°, side deviation ${pose.side_deviation_deg ?? "-"}°). ` +
      `Low quality automatically shifts weight to the height+weight model.</div>`;
  }
  $("#warnings").innerHTML = qualityLine + [...(data.warnings || []), ...(data.notes || [])].map((w) => `<div class="warn">${esc(w)}</div>`).join("");
  $("#disclaimer").textContent = data.disclaimer + ` (Height ${data.input.height_cm.toFixed(0)} cm, weight ${data.input.weight_kg.toFixed(0)} kg, BMI ${data.input.bmi}.)`;
  $("#result-summary").textContent =
    `Height ${data.input.height_cm.toFixed(0)} cm · weight ${data.input.weight_kg.toFixed(0)} kg · BMI ${data.input.bmi}` +
    (data.body_shape ? ` · body shape: ${data.body_shape.top}` : "") +
    ` · fit preference: ${state.fit}. Correct any measurement below, then refresh your sizes.`;
  renderTable(); renderRecs(data.recommendations); renderShape(data.body_shape);
  state.overlays = data.overlays || null; state.tab = "person"; renderOverlays();
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x.dataset.tab === "person"));
}
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  state.tab = b.dataset.tab; document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b)); renderOverlays();
}));
document.querySelectorAll(".seg button[data-unit]").forEach((b) => (b.onclick = () => {
  if (!state.measurements) return;
  const edited = readTable();                     // keep edits when switching units
  state.unit = b.dataset.unit;
  document.querySelectorAll(".seg button[data-unit]").forEach((x) => x.classList.toggle("on", x === b));
  for (const [k, v] of Object.entries(edited)) state.measurements[k].cm = v;
  renderTable();
}));
function readTable() {
  const out = {};
  document.querySelectorAll("#mtable input").forEach((i) => { const v = parseFloat(i.value); if (v > 0) out[i.dataset.key] = +toCm(v).toFixed(1); });
  return out;
}
$("#update").onclick = async () => {
  const values = readTable();
  $("#update").disabled = true;
  try {
    const r = await fetch("/api/recommend", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gender: state.gender, values, fit: state.fit }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error);
    for (const [k, v] of Object.entries(values)) state.measurements[k].cm = v;
    renderRecs(data.recommendations);
  } catch (err) { alert(err.message); } finally { $("#update").disabled = false; }
};

// ---------- load this visit's result, else the server's last result, else show the empty state
(async () => {
  let data = null;
  try {
    const stored = JSON.parse(sessionStorage.getItem("fitsense_result") || "null");
    if (stored && stored.data) { data = stored.data; state.fit = stored.fit || data.fit || "regular"; }
  } catch (_) { /* corrupted storage: fall through to the server copy */ }
  if (!data) {
    try {
      const r = await fetch("/api/last-result");
      if (r.ok) { data = await r.json(); state.fit = data.fit || "regular"; }
    } catch (_) { /* show the empty state below */ }
  }
  if (!data || !data.measurements) {
    $("#no-result").classList.remove("hidden");
    return;
  }
  state.measurements = data.measurements; state.gender = data.input.gender;
  render(data);
  $("#results").classList.remove("hidden");
})();
