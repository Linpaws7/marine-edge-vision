"use strict";
const byId = id => document.getElementById(id);
const models = [["fp32", "FP32"], ["int8", "Mixed INT8"]];
const pct = x => (100 * x).toFixed(1) + "%";
const node = (tag, text) => {
  const item = document.createElement(tag);
  item.textContent = text;
  return item;
};

function renderQuality() {
  const condition = byId("condition").value;
  const pane = byId("quality");
  pane.replaceChildren();
  for (const [key, name] of models) {
    const m = results[key].metrics[condition];
    const line = node("div", name);
    line.className = "row";
    line.append(node("span", "Recall " + pct(m.tp / (m.tp + m.fn))));
    const meter = node("progress", pct(m.tp / (m.tp + m.fn)));
    meter.value = m.recall;
    meter.setAttribute("aria-label", name + " recall");
    pane.append(line, meter, node("p", m.tp + " matched · " + m.fn + " missed · " + m.fp + (m.fp === 1 ? " false positive" : " false positives")));
  }
  byId("note").textContent = "40 labelled images, 54 boxes. All stress tests retain the original labels, even where fish are obscured.";
}

function estimate() {
  const inputs = [...document.querySelectorAll("input")];
  const output = byId("savings");
  if (inputs.some(i => !i.value || !i.validity.valid || i.valueAsNumber > 1e8)) {
    output.textContent = "Check the input values.";
    return;
  }
  const [hours, rate, review, capital, upkeep] = inputs.map(i => i.valueAsNumber);
  const net = hours * rate * (1 - review / 100) - upkeep;
  const amount = net.toLocaleString("en-GB", {style:"currency",currency:"GBP",maximumFractionDigits:0});
  const payback = net > 0 ? (capital * 12 / net).toFixed(1) + " months to recover installation costs" : "No positive annual saving";
  output.textContent = amount + " net annual saving · " + payback;
}

byId("host").textContent = results.host.cpu + " · " + results.host.platform + " · OpenVINO · 2 CPU threads";
for (const [key, name] of models) {
  const r = results[key];
  const row = node("tr", "");
  for (const value of [name, r.model_mib + " MiB", r.median_ms + " ms", r.p95_ms + " ms", r.fps + " fps", r.max_sampled_rss_mib + " MiB"]) {
    row.append(node("td", value));
  }
  const link = node("a","CSV ↓");
  link.href = "reports/" + key + ".csv";
  link.download = key + ".csv";
  row.insertCell().append(link);
  byId("runs").append(row);
}
byId("condition").addEventListener("change", renderQuality);
document.querySelectorAll("input").forEach(i => i.addEventListener("input", estimate));
renderQuality();
estimate();

byId("variant").addEventListener("change", event => {
  const dir = event.target.value === "int8" ? "demo/int8/" : "demo/";
  const clip = document.querySelector("video");
  const position = clip.currentTime;
  const resume = !clip.paused;
  clip.onloadedmetadata = () => {
    clip.currentTime = Math.min(position, clip.duration);
    if (resume) clip.play().catch(() => {});
  };
  clip.poster = dir + "preview.jpg";
  clip.src = dir + "tracks.mp4";
  byId("tracklog").href = dir + "tracks.csv";
});
