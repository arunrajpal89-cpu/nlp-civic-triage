// Complaint text is user-generated: always escape before inserting as HTML.
function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

const tabs = document.querySelectorAll(".tab-btn");
const views = document.querySelectorAll(".view");

let mapInstance = null;
let markerLayer = null;
let metaLoaded = false;
let cachedGazetteer = [];
let cachedDepartments = [];
let cachedHierarchy = [];

const DEPT_PALETTE = [
  "#0b3d6b", "#0f766e", "#4f6d9a", "#a16207",
  "#65712b", "#7e3f8f", "#2f6b3a", "#6b7280",
];
const URG_COLORS = { High: "#b91c1c", Medium: "#92400e", Low: "#166534" };

function deptColor(dept) {
  const idx = cachedDepartments.indexOf(dept);
  return idx >= 0 ? DEPT_PALETTE[idx % DEPT_PALETTE.length] : "#6b7280";
}

async function ensureDynamicMetadata() {
  if (metaLoaded) return;
  const [deptRes, gazRes] = await Promise.all([
    fetch("/departments"),
    fetch("/gazetteer"),
  ]);
  const deptData = await deptRes.json();
  cachedGazetteer = await gazRes.json();
  cachedDepartments = deptData.departments || [];
  cachedHierarchy = deptData.priority_hierarchy || [];

  const deptSelect = document.getElementById("filter-dept");
  deptSelect.innerHTML = '<option value="">All Departments</option>' +
    cachedDepartments.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");

  const urgSelect = document.getElementById("filter-urg");
  urgSelect.innerHTML = '<option value="">All Urgencies</option>' +
    (deptData.urgency_levels || []).map((u) => `<option value="${esc(u)}">${esc(u)}</option>`).join("");

  metaLoaded = true;
}

tabs.forEach((btn) => {
  btn.addEventListener("click", async () => {
    tabs.forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    views.forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(`view-${btn.dataset.view}`).classList.add("active");

    if (btn.dataset.view === "map") {
      await ensureDynamicMetadata();
      initMap();
      loadMapData();
    } else if (btn.dataset.view === "results") {
      loadResults();
    }
  });
});

document.querySelectorAll(".sample-btn[data-text]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("complaint-input").value = btn.dataset.text;
  });
});

document.getElementById("copy-reply-btn").addEventListener("click", async () => {
  const txt = document.getElementById("out-reply").textContent || "";
  if (!txt) return;
  const btn = document.getElementById("copy-reply-btn");
  try {
    await navigator.clipboard.writeText(txt);
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy Reply"; }, 1400);
  } catch {
    btn.textContent = "Copy failed";
    setTimeout(() => { btn.textContent = "Copy Reply"; }, 1400);
  }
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

    // Validity gate banner
    const banner = document.getElementById("validity-banner");
    const status = data.status || "ok";
    banner.className = `validity-banner validity-${status}`;
    if (status === "ok" && !data.admin_review) {
      banner.classList.add("hidden");
    } else if (status !== "ok") {
      const title = status === "rejected" ? "Not a complaint" : "Needs manual review";
      const conf = data.confidence != null ? ` (confidence ${(data.confidence * 100).toFixed(0)}%)` : "";
      banner.textContent = `${title}: ${data.status_reason}${conf}`;
    } else {
      banner.className = "validity-banner validity-needs_review";
      banner.textContent = `Marked for Admin Review before map plotting: ${(data.admin_review_reasons || []).join(" · ")}`;
    }

    // Always show Suggested Reply (including for rejected / discussion posts)
    const replyCard = document.getElementById("reply-card");
    if (data.reply) {
      replyCard.classList.remove("hidden");
      document.getElementById("out-reply").textContent = data.reply;
      document.getElementById("reply-style-badge").textContent = (data.reply_style && data.reply_style.label) || "Detected style";
    } else {
      replyCard.classList.add("hidden");
    }

    if (status === "rejected") {
      document.getElementById("triage-output").classList.add("hidden");
      return;
    }

    document.getElementById("triage-output").classList.remove("hidden");
    document.getElementById("out-dept").textContent = data.department || "-";

    // Departmental model score + < 0.5 admin review indicator
    const scoreEl = document.getElementById("out-dept-score");
    const dScore = data.department_model_score;
    if (dScore == null) {
      scoreEl.innerHTML = '<span class="hint">Not exposed (transformer track)</span>';
    } else {
      const num = Number(dScore).toFixed(3);
      if (Number(dScore) < 0.5) {
        scoreEl.innerHTML = `<span class="badge badge-High">${num} (&lt; 0.50 · Admin Review)</span>`;
      } else {
        scoreEl.innerHTML = `<span class="badge badge-Low">${num}</span>`;
      }
    }

    const urgEl = document.getElementById("out-urg");
    urgEl.textContent = data.urgency || "-";
    urgEl.className = `badge badge-${data.urgency || "Low"}`;

    // Effective priority (Rule 1 + Rule 2 automatic escalation)
    const prioEl = document.getElementById("out-priority");
    const pInfo = data.priority_info || {};
    const effPrio = pInfo.priority || data.urgency || "-";
    const rankStr = pInfo.department_priority_rank ? `Dept Rank #${pInfo.department_priority_rank}` : "";
    const escBadge = pInfo.escalated ? ' <span class="badge badge-High">Escalated +1</span>' : "";
    const reasons = (pInfo.priority_reasons || []).length ? `<br><small class="hint">${esc(pInfo.priority_reasons.join(" · "))}</small>` : "";
    prioEl.innerHTML = `<span class="badge badge-${esc(effPrio)}">${esc(effPrio)}</span> <small class="hint">${esc(rankStr)}</small>${escBadge}${reasons}`;

    // Location + BERT/spell-check resolution
    const locRes = data.location_resolution || {};
    const shownLoc = data.resolved_location || data.location;
    if (shownLoc) {
      const suffix = locRes.method && locRes.method !== "exact" ? ` (${locRes.method})` : "";
      document.getElementById("out-loc").textContent = `${shownLoc}${suffix}`;
    } else {
      const topCand = (locRes.candidates || [])[0];
      document.getElementById("out-loc").textContent = topCand
        ? `(Admin review — nearest: ${topCand.locality} [${topCand.method}])`
        : "(none)";
    }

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

    renderExplanation(data.explanation);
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

function buildPlacePopup(p, top) {
  const order = ["High", "Medium", "Low"];
  const shown = p.clusters.slice(0, 10);
  const sections = order.map((u) => {
    const groups = shown.filter((c) => c.urgency === u);
    if (!groups.length) return "";
    const n = p.clusters.filter((c) => c.urgency === u).reduce((s, c) => s + c.count, 0);
    const cards = groups.map((c) => {
      const dot = deptColor(c.department);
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
    marker.bindPopup(buildPlacePopup(p, top), {
      className: "civic-popup", maxWidth: 340, minWidth: 300,
      autoPanPaddingTopLeft: [60, 20], autoPanPaddingBottomRight: [20, 20],
    });
    marker.bindTooltip(`${esc(p.location)}: ${p.total}`, { direction: "top" });
    marker.addTo(markerLayer);
  });

  const dupTotal = clusters.filter((c) => c.count > 1).length;
  const liveTotal = complaints.filter((r) => r.live).length;
  document.getElementById("map-summary").textContent =
    `${complaints.length} complaints` + (liveTotal ? ` (${liveTotal} routed live this session)` : "") + " · " +
    `${places.size} places on the map · ${clusters.length} issue groups ` +
    `(${dupTotal} with duplicate reports)` +
    (unlocated.length ? ` · ${unlocated.length} held for review or unlocated` : "");
  document.getElementById("complaint-count").textContent = complaints.length;

  await Promise.all([
    loadAdminReview(),
    loadPriorityHierarchy(params),
    loadHotspots(params),
  ]);

  const tbody = document.getElementById("map-table-body");
  tbody.innerHTML = "";
  complaints.slice(0, 60).forEach((r) => {
    const score = r.department_model_score != null ? Number(r.department_model_score).toFixed(2) : "-";
    const prio = r.priority || r.urgency;
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td class="mono">${r.live ? "<b>" + esc(r.post_id) + "</b>" : esc(r.post_id)}</td>` +
      `<td class="mono">#${esc(r.cluster_id)}</td>` +
      `<td>${esc(r.location || (r.admin_review ? "Pending admin" : "-"))}</td>` +
      `<td>${esc(r.department)}</td>` +
      `<td class="num">${esc(score)}</td>` +
      `<td><span class="badge badge-${esc(prio)}">${esc(prio)}</span>${r.escalated ? ' <small class="hint">(+1)</small>' : ""}</td>` +
      `<td>${esc(r.issue_type || "-")}</td>` +
      `<td>${esc(r.text_raw)}</td>`;
    tbody.appendChild(tr);
  });
}

async function loadAdminReview() {
  const host = document.getElementById("admin-review-list");
  const countEl = document.getElementById("admin-review-count");
  const res = await fetch("/admin-review");
  const items = await res.json();
  countEl.textContent = items.length;
  if (!items.length) {
    host.innerHTML = '<p class="hint">No complaints currently held for admin review.</p>';
    return;
  }

  const gazOptions = cachedGazetteer
    .map((g) => `<option value="${esc(g.locality)}">${esc(g.locality)}</option>`)
    .join("");
  const deptOptions = cachedDepartments
    .map((d) => `<option value="${esc(d)}">${esc(d)}</option>`)
    .join("");

  host.innerHTML = items.slice(0, 12).map((item) => {
    const cands = ((item.location_resolution || {}).candidates || [])
      .map((c) => `<button type="button" class="sample-btn cand-pick" data-post="${esc(item.post_id)}" data-loc="${esc(c.locality)}">${esc(c.locality)} (${c.score})</button>`)
      .join("");
    const reasons = (item.admin_review_reasons || []).join(" · ");
    return `<div class="review-item" data-post="${esc(item.post_id)}">` +
      `<div class="review-head"><strong>${esc(item.post_id)}</strong> · <span class="badge badge-${esc(item.priority || item.urgency)}">${esc(item.priority || item.urgency)}</span>` +
      ` <span class="hint">${esc(reasons)}</span></div>` +
      `<p class="review-text">${esc(item.text_raw)}</p>` +
      (cands ? `<div class="review-cands"><span class="hint">Nearest (BERT/spell-check):</span> ${cands}</div>` : "") +
      `<div class="review-actions">` +
      `<select class="rev-loc" data-post="${esc(item.post_id)}"><option value="">Select locality...</option>${gazOptions}</select>` +
      `<select class="rev-dept" data-post="${esc(item.post_id)}">${deptOptions}</select>` +
      `<button type="button" class="primary-btn rev-approve" data-post="${esc(item.post_id)}">Approve &amp; Mark on Map</button>` +
      `</div></div>`;
  }).join("");

  items.slice(0, 12).forEach((item) => {
    const locSel = host.querySelector(`.rev-loc[data-post="${item.post_id}"]`);
    const deptSel = host.querySelector(`.rev-dept[data-post="${item.post_id}"]`);
    const topCand = ((item.location_resolution || {}).candidates || [])[0];
    if (locSel) locSel.value = item.location || (topCand ? topCand.locality : "");
    if (deptSel) deptSel.value = item.department || "";
  });

  host.querySelectorAll(".cand-pick").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sel = host.querySelector(`.rev-loc[data-post="${btn.dataset.post}"]`);
      if (sel) sel.value = btn.dataset.loc;
    });
  });

  host.querySelectorAll(".rev-approve").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pid = btn.dataset.post;
      const loc = host.querySelector(`.rev-loc[data-post="${pid}"]`).value;
      const dept = host.querySelector(`.rev-dept[data-post="${pid}"]`).value;
      if (!loc) return;
      btn.disabled = true;
      await fetch(`/complaints/${encodeURIComponent(pid)}/resolve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ location: loc, department: dept, approve_map: true }),
      });
      await loadMapData();
    });
  });
}

async function loadPriorityHierarchy(params) {
  const bar = document.getElementById("dept-hierarchy-bar");
  const list = document.getElementById("issue-hierarchy-list");
  const res = await fetch(`/priority-hierarchy?${params.toString()}`);
  const data = await res.json();

  bar.innerHTML = (data.department_hierarchy || []).map((d) =>
    `<span class="hier-pill" title="${esc(d.rationale)}"><b>#${d.rank}</b> ${esc(d.department)}</span>`
  ).join("");

  const groups = data.issue_type_hierarchy || [];
  list.innerHTML = groups.slice(0, 8).map((g) => {
    const rows = (g.items || []).slice(0, 4).map((it) =>
      `<li><span class="mono">${esc(it.post_id)}</span> · ${esc(it.location || "Unlocated")} · ` +
      `<span class="badge badge-${esc(it.priority)}">${esc(it.priority)}</span>` +
      `${it.escalated ? " <b>(Escalated)</b>" : ""}</li>`
    ).join("");
    return `<div class="hotspot-item">` +
      `<strong>${esc(g.issue_type)} <small class="hint">(Rank #${g.department_priority_rank})</small></strong>` +
      `<span>${g.count} reports · ${g.high_count} high · ${g.escalated_count} escalated</span>` +
      `<small>${esc(g.top_department)}</small>` +
      `<ul class="issue-sublist">${rows}</ul>` +
      `</div>`;
  }).join("") || '<p class="hint">No issues in this filtered view.</p>';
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
    document.getElementById("triage-output").appendChild(panel);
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
    host.innerHTML = rows.length ? rows.slice(0, 8).map((r) =>
      `<div class="hotspot-item${r.high_count > 0 ? " hotspot-high" : ""}">` +
      `<div class="hotspot-head"><strong>${esc(r.location)}</strong><span class="count-pill">${r.complaint_count} reports</span></div>` +
      `<span><span class="badge badge-${r.high_count > 0 ? "High" : "Low"}">${r.high_count} high</span> · ${r.medium_count} med · ${r.low_count} low</span>` +
      `<small>${esc(r.top_department)} · ${esc(r.top_issue)}</small></div>`).join("") :
      '<p class="hint">No locality-linked complaints in this filtered view.</p>';
  } catch { host.textContent = "Hotspot summary unavailable."; }
}
