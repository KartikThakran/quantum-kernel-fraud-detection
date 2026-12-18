"use strict";
const el = id => document.getElementById(id);
async function load(name) {
  const response = await fetch("results/" + name + ".json");
  if (!response.ok) throw Error("Report unavailable");
  return response.json();
}

function render(report) {
  const cohort = el("cohort").value;
  const key = el("metric").value;
  const count = ["fp","fn"].includes(key);
  const models = report.models.filter(m => m.feature_set === cohort);
  const cap = count ? Math.max(1,...models.map(m => m[key])) : 1;
  const parts = report.profile.partitions;
  const prefix = cohort === "full" ? "" : "subset_";
  const test = parts[prefix + "test"];
  el("summary").textContent = [parts[prefix+"train"].rows.toLocaleString("en-US")+" training rows",
    test.rows.toLocaleString("en-US")+" test rows", test.frauds+" frauds"].join("  ·  ");
  el("rows").replaceChildren();
  for (const m of models.sort((a,b) => (count ? 1 : -1)*(a[key]-b[key]))) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = '<span></span><div class="track"><div class="bar"></div></div><output></output>';
    row.querySelector("span").textContent = m.model_name;
    const bar = row.querySelector(".bar");
    bar.style.width = 100*m[key]/cap+"%";
    if (m.kernel_time_sec) bar.style.background = "#ac9bff";
    row.querySelector("output").textContent = count ? m[key] : m[key].toFixed(4);
    el("rows").append(row);
  }
  el("hint").textContent = count ? "Lower is better. Bar lengths are relative to the largest count." :
    "Higher is better on a 0–1 scale. Compare models within a cohort only.";
  const focus = models.find(m => m.kernel_time_sec) || models.find(m => m.model_name === "Random Forest");
  el("note").textContent = "At its validation-selected threshold, the "+focus.model_name+
    " detected "+focus.tp+" of "+test.frauds+" frauds and raised "+focus.fp+" false alarms.";
}

load("ulb-v3").then(report => {
  for (const id of ["cohort","metric"]) el(id).onchange = () => render(report);
  render(report);
}).catch(() => { el("summary").textContent = "Report unavailable. Open the aggregate results below."; });

load("fidelity").then(matrix => {
  for (const value of matrix.flat()) {
    const cell = document.createElement("i");
    cell.style.background = "hsl("+(247-80*Math.sqrt(value))+" 71% "+(26+39*Math.sqrt(value))+"%)";
    el("kernel").append(cell);
  }
}).catch(() => { el("kernel").parentElement.hidden = true; });
