// Complaint text is user-generated: always escape before inserting as HTML.
function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

const tabs = document.querySelectorAll(".tab-btn");
const views = document.querySelectorAll(".view");

let mapInstance = null;
let markerLayer = null;

tabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    tabs.forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    views.forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(`view-${btn.dataset.view}`).classList.add("active");

    if (btn.dataset.view === "map") {
      initMap();
      loadMapData();
    } else if (btn.dataset.view === "results") {
      loadResults();
    }
  });
});

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("complaint-input").value = btn.dataset.text;
  });
});

document.getElementById("triage-submit").addEventListener("click", async () => {
  const submitBtn = document.getElementById("triage-submit");
  const text = document.getElementById("complaint-input").value.trim();
  if (!text) return;
  const track = document.querySelector('input[name="track"]:checked').value;

  submitBtn.disabled = true;
  submitBtn.textContent = "Routing...";
  try {
    const res = await fetch("/triage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, track }),
    });
    const data = await res.json();

    // Validity gate: rejected = not a complaint; needs_review = flag for a human.
    const banner = document.getElementById("validity-banner");
    const status = data.status || "ok";
    banner.className = `validity-banner validity-${status}`;
    if (status === "ok") {
      banner.classList.add("hidden");
    } else {
      const title = status === "rejected" ? "Not a complaint" : "Needs manual review";
      const conf = data.confidence != null ? ` (confidence ${(data.confidence * 100).toFixed(0)}%)` : "";
      banner.textContent = `${title}: ${data.status_reason}${conf}`;
    }
    if (status === "rejected") {
      document.getElementById("triage-output").classList.add("hidden");
      return;
    }

    document.getElementById("triage-output").classList.remove("hidden");
    document.getElementById("out-dept").textContent = data.department || "-";
    const urgEl = document.getElementById("out-urg");
    urgEl.textContent = data.urgency || "-";
    urgEl.className = `badge badge-${data.urgency || "Low"}`;

    document.getElementById("out-loc").textContent = data.location || "(none)";
    document.getElementById("out-lm").textContent = data.landmark || "(none)";
    document.getElementById("out-issue").textContent = data.issue_type || "(none)";
    document.getElementById("out-cluster").textContent = data.cluster_id == null ? "-" : `#${data.cluster_id}`;

    document.getElementById("out-raw").textContent = data.text_raw;
    document.getElementById("out-clean").textContent = data.text_clean;
    document.getElementById("out-kn").textContent = data.kannada_translit || "-";

    const tagBox = document.getElementById("out-lang-tags");
    tagBox.innerHTML = "";
    (data.lang_tags || []).forEach(([word, lang]) => {
      const span = document.createElement("span");
      span.className = `lang-pill lang-${lang}`;
      span.textContent = `${word} (${lang})`;
      tagBox.appendChild(span);
    });

    const simBody = document.getElementById("out-similar");
    simBody.innerHTML = "";
    if (!data.similar_complaints || data.similar_complaints.length === 0) {
      simBody.innerHTML = '<tr><td colspan="6">No similar complaints above threshold.</td></tr>';
    } else {
      data.similar_complaints.forEach((s) => {
        const tr = document.createElement("tr");
        tr.innerHTML =
          `<td class="mono">${esc(s.post_id)}</td>` +
          `<td>${esc(s.location || "-")}</td>` +
          `<td>${esc(s.department)}</td>` +
          `<td><span class="badge badge-${esc(s.urgency)}">${esc(s.urgency)}</span></td>` +
          `<td class="num">${Number(s.similarity).toFixed(3)}</td>` +
          `<td>${esc(s.text_raw)}</td>`;
        simBody.appendChild(tr);
      });
    }
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Route Complaint";
  }
});

function initMap() {
  if (mapInstance) {
    setTimeout(() => mapInstance.invalidateSize(), 100);
    return;
  }
  mapInstance = L.map("map-container").setView([12.9716, 77.5946], 11);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(mapInstance);
  markerLayer = L.layerGroup().addTo(mapInstance);
}

const URG_COLORS = { High: "#b91c1c", Medium: "#92400e", Low: "#166534" };

const DEPT_COLORS = {
  "Roads": "#0b3d6b", "Water supply": "#0f766e", "Drainage": "#4f6d9a",
  "Electricity and streetlights": "#a16207", "Garbage and sanitation": "#65712b",
  "Traffic": "#7e3f8f", "Parks": "#2f6b3a", "Other": "#6b7280",
};

// Popup for one locality: a light header (place, totals), then one section per urgency level
// ("High: 2", "Medium: 1"), each listing its issue-group cards (department, duplicate count, issue, sample).
function buildPlacePopup(p, top) {
  const order = ["High", "Medium", "Low"];
  const shown = p.clusters.slice(0, 10);
  const sections = order.map((u) => {
    const groups = shown.filter((c) => c.urgency === u);
    if (!groups.length) return "";
    const n = p.clusters.filter((c) => c.urgency === u).reduce((s, c) => s + c.count, 0);
    const cards = groups.map((c) => {
      const dot = DEPT_COLORS[c.department] || "#6b7280";
      return `<li class="mp-card">` +
        `<div class="mp-card-top"><span class="mp-dept"><i style="background:${dot}"></i>${esc(c.department)}</span>` +
        (c.live ? `<span class="mp-new" title="routed live this session">NEW</span>` : "") +
        `<span class="mp-dup${c.count > 1 ? " mp-dup-many" : ""}" title="reports grouped as the same issue">×${c.count} report${c.count > 1 ? "s" : ""}</span></div>` +
        `<p class="mp-text">${esc(c.sample_text)}</p>` +
        (c.issue_type ? `<span class="mp-issue">${esc(c.issue_type)}</span>` : "") +
        `</li>`;
    }).join("");
    return `<li class="mp-sec"><span class="mp-chip mp-chip-${u}"><b></b>${u}: ${n}</span><ul>${cards}</ul></li>`;
  }).join("");
  const more = p.clusters.length > shown.length ? `<p class="mp-more">+ ${p.clusters.length - shown.length} more issue groups</p>` : "";
  return `<div class="mp">` +
    `<div class="mp-head">` +
    `<div class="mp-place"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a7 7 0 0 0-7 7c0 5.2 7 13 7 13s7-7.8 7-13a7 7 0 0 0-7-7zm0 9.5A2.5 2.5 0 1 1 12 6.5a2.5 2.5 0 0 1 0 5z"/></svg>${esc(p.location)}</div>` +
    `<div class="mp-sub">${p.total} complaint${p.total > 1 ? "s" : ""} · ${p.clusters.length} issue group${p.clusters.length > 1 ? "s" : ""} · most urgent: <b class="mp-top-${esc(top)}">${esc(top)}</b></div>` +
    `</div>` +
    `<ul class="mp-list">${sections}</ul>${more}` +
    `<div class="mp-foot">Model predictions, not verified labels</div>` +
    `</div>`;
}

async function loadMapData() {
  const dept = document.getElementById("filter-dept").value;
  const urg = document.getElementById("filter-urg").value;
  const params = new URLSearchParams();
  if (dept) params.set("department", dept);
  if (urg) params.set("urgency", urg);

  const [clustersRes, complaintsRes] = await Promise.all([
    fetch(`/clusters?${params.toString()}`),
    fetch(`/complaints?${params.toString()}`),
  ]);
  const clusters = await clustersRes.json();
  const complaints = await complaintsRes.json();

  markerLayer.clearLayers();
  const URG_RANK = { High: 3, Medium: 2, Low: 1 };

  // One bubble per locality: complaints in the same place share gazetteer coordinates, so drawing
  // one circle per cluster would stack them invisibly. Group by coordinates instead.
  const places = new Map();
  clusters.filter((c) => c.located && c.lat != null).forEach((c) => {
    const key = `${c.lat},${c.lon}`;
    if (!places.has(key)) places.set(key, { lat: c.lat, lon: c.lon, location: c.location, clusters: [], total: 0 });
    const p = places.get(key);
    p.clusters.push(c);
    p.total += c.count;
  });
  const unlocated = clusters.filter((c) => !c.located || c.lat == null);

  places.forEach((p) => {
    p.clusters.sort((a, b) => (URG_RANK[b.urgency] || 0) - (URG_RANK[a.urgency] || 0) || b.count - a.count);
    const top = p.clusters[0].urgency;
    const color = URG_COLORS[top] || "#1e3a5f";
    const marker = L.circleMarker([p.lat, p.lon], {
      radius: Math.min(26, 7 + Math.sqrt(p.total) * 4),
      color: "#ffffff",
      weight: 1.5,
      fillColor: color,
      fillOpacity: 0.8,
    });
    marker.bindPopup(buildPlacePopup(p, top), { className: "civic-popup", maxWidth: 340, minWidth: 300,
      autoPanPaddingTopLeft: [60, 20], autoPanPaddingBottomRight: [20, 20] });
    marker.bindTooltip(`${esc(p.location)}: ${p.total}`, { direction: "top" });
    marker.addTo(markerLayer);
  });

  const dupTotal = clusters.filter((c) => c.count > 1).length;
  const liveTotal = complaints.filter((r) => r.live).length;
  document.getElementById("map-summary").textContent =
    `${complaints.length} complaints` + (liveTotal ? ` (${liveTotal} routed live this session)` : "") + " · " +
    `${places.size} places on the map · ${clusters.length} issue groups ` +
    `(${dupTotal} with duplicate reports)` +
    (unlocated.length ? ` · ${unlocated.length} without a known location (not plotted)` : "") +
    " · bubble size = number of complaints, colour = most urgent complaint there";
  document.getElementById("complaint-count").textContent = complaints.length;
  await loadHotspots(params);
  const tbody = document.getElementById("map-table-body");
  tbody.innerHTML = "";
  complaints.slice(0, 60).forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td class="mono">${r.live ? "<b>" + esc(r.post_id) + "</b>" : esc(r.post_id)}</td>` +
      `<td class="mono">#${esc(r.cluster_id)}</td>` +
      `<td>${esc(r.location || "-")}</td>` +
      `<td>${esc(r.department)}</td>` +
      `<td><span class="badge badge-${esc(r.urgency)}">${esc(r.urgency)}</span></td>` +
      `<td>${esc(r.issue_type || "-")}</td>` +
      `<td>${esc(r.text_raw)}</td>`;
    tbody.appendChild(tr);
  });
}

document.getElementById("filter-dept").addEventListener("change", loadMapData);
document.getElementById("filter-urg").addEventListener("change", loadMapData);

async function loadResults() {
  const res = await fetch("/results");
  const rows = await res.json();
  const tbody = document.getElementById("results-table-body");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${esc(r.task)}</td>` +
      `<td>${esc(r.metric)}</td>` +
      `<td class="num"><strong>${esc(r.classical)}</strong></td>` +
      `<td class="num"><strong>${esc(r.transformer)}</strong></td>` +
      `<td>${esc(r.notes)}</td>`;
    tbody.appendChild(tr);
  });
}

function renderExplanation(explanation) {
  let panel = document.getElementById("explanation-panel");
  if (!panel) {
    panel = document.createElement("div");
    panel.id = "explanation-panel";
    panel.className = "card full-width explanation-panel";
    const output = document.getElementById("triage-output");
    output.appendChild(panel);
  }
  if (!explanation) { panel.textContent = "No explanation available."; return; }
  const evidence = (explanation.evidence || []).map((item) =>
    `<li><strong>${esc(item.label)}:</strong> ${esc((item.matches || []).join(", "))}</li>`).join("");
  const notes = (explanation.review_notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
  const score = explanation.department_model_score == null ? "Not exposed" : Number(explanation.department_model_score).toFixed(3);
  panel.innerHTML = `<h3>Why did the system decide this?</h3>` +
    `<p><strong>Department model score:</strong> ${esc(score)} <span class="hint">${esc(explanation.score_note || "")}</span></p>` +
    `<ul>${evidence || "<li>No configured evidence phrase matched.</li>"}${notes}</ul>` +
    `<p class="hint">${esc(explanation.explanation_scope || "")}</p>`;
}

async function loadHotspots(params) {
  const host = document.getElementById("hotspot-summary");
  if (!host) return;
  try {
    const res = await fetch(`/hotspots?${params.toString()}`);
    const rows = await res.json();
    host.innerHTML = rows.length ? rows.slice(0, 6).map((r) =>
      `<div class="hotspot-item"><strong>${esc(r.location)}</strong>` +
      `<span>${r.complaint_count} reports · ${r.high_count} high urgency</span>` +
      `<small>${esc(r.top_department)} · ${esc(r.top_issue)}</small></div>`).join("") :
      '<p class="hint">No locality-linked complaints in this filtered view.</p>';
  } catch (e) { host.textContent = "Hotspot summary unavailable."; }
}

// Create a locality hotspot summary panel in the map view without changing the existing markup.
(function addHotspotPanel() {
  const mapView = document.getElementById("view-map");
  const mapCard = mapView && mapView.querySelector(".card");
  if (!mapCard || document.getElementById("hotspot-card")) return;
  const card = document.createElement("div");
  card.id = "hotspot-card";
  card.className = "card";
  card.innerHTML = '<div class="card-header"><h3>Locality Hotspots</h3><span class="hint">Counts in current test sample</span></div><div id="hotspot-summary" class="hotspot-grid"></div><p class="hint">These are observed report counts, not population-normalised risk estimates.</p>';
  mapCard.insertAdjacentElement("afterend", card);
})();
