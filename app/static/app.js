"use strict";
// Input page only: collect details + photos, analyse, then move to the separate /results page.
const $ = (s) => document.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const RESULT_KEY = "fitsense_result";

// ---------- unit toggles + photo previews
$("#height-unit").onchange = (e) => {
  const ft = e.target.value === "ftin";
  $("#height-in").classList.toggle("hidden", !ft);
  $("#height").placeholder = ft ? "ft" : "e.g. 175";
};
function clearPreview(key) {
  const img = $("#" + key + "-prev");
  img.removeAttribute("src");
  img.style.display = "";
  document.querySelector(`.drop[for="${key}"]`).classList.remove("has");
  const nameEl = $("#" + key + "-name");
  if (nameEl) nameEl.textContent = "";
  $("#" + key).value = "";
}
function setPreview(key, file) {
  if (!file) return;
  const img = $("#" + key + "-prev");
  img.src = URL.createObjectURL(file);
  img.style.display = "block";
  document.querySelector(`.drop[for="${key}"]`).classList.add("has");
  const nameEl = $("#" + key + "-name");
  if (nameEl) nameEl.textContent = file.name;
}
for (const k of ["front", "side"]) {
  $("#" + k).onchange = (e) => setPreview(k, e.target.files[0]);
  const drop = document.querySelector(`.drop[for="${k}"]`);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (!file) return;
    try {
      const transfer = new DataTransfer();
      transfer.items.add(file);
      $("#" + k).files = transfer.files;   // so the submit handler reads the dropped file
    } catch (_) { /* older browsers: preview only */ }
    setPreview(k, file);
  });
}
document.querySelectorAll("[data-remove]").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    clearPreview(btn.dataset.remove);
  });
});
const heightCm = () => {
  const v = parseFloat($("#height").value);
  if ($("#height-unit").value === "cm") return v;
  return (v * 12 + (parseFloat($("#height-in").value) || 0)) * 2.54;
};
const weightKg = () => {
  const v = parseFloat($("#weight").value);
  return $("#weight-unit").value === "kg" ? v : v * 0.45359237;
};

// ---------- submit: analyse, then go to the results page
function status(msg, kind) {
  const s = $("#status");
  s.className = kind || "";
  s.innerHTML = kind === "busy" ? '<span class="spin"></span>' + esc(msg) : esc(msg);
}
$("#form").onsubmit = async (e) => {
  e.preventDefault();
  const gender = (document.querySelector('input[name="gender"]:checked') || {}).value;
  const front = $("#front").files[0], side = $("#side").files[0];
  if (!gender) return status("Please choose Men's or Women's.", "err");
  if (!(heightCm() > 0) || !(weightKg() > 0)) return status("Please enter your height and weight.", "err");
  if (!front || !side) return status("Please add both a front and a side photo.", "err");
  const fit = (document.querySelector('input[name="fit"]:checked') || {}).value || "regular";
  const fd = new FormData();
  fd.append("front", front); fd.append("side", side); fd.append("gender", gender);
  fd.append("height_cm", heightCm().toFixed(1)); fd.append("weight_kg", weightKg().toFixed(1));
  fd.append("fit", fit);
  fd.append("use_prior", $("#use-prior").checked ? "1" : "0");
  $("#go").disabled = true;
  status("Analysing your photos… this takes about 10 seconds. You'll be moved to your results page next.", "busy");
  try { sessionStorage.removeItem(RESULT_KEY); } catch (_) { /* results page falls back to the server's last result */ }
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "Something went wrong.");
    try {
      sessionStorage.setItem(RESULT_KEY, JSON.stringify({ fit, data }));
    } catch (_) { /* payload too large for storage: /results loads it from /api/last-result instead */ }
    window.location.href = "/results";
  } catch (err) {
    status(err.message, "err");
    $("#go").disabled = false;
  }
};
