// AI-Rig Realtime Silicon, 6-Lane Trajectory & Autopilot Dashboard (XSS-safe DOM + 60fps Canvas)

const state = {
  airigOnline: false,
  airigMode: "connecting",
  status: null,
  hwHistory: [],
  trajectories: [],
  currentTraj: null,
  diffResult: null,
  events: [],
  autopilotLog: [],
  experiments: [],
  modelWatch: { candidates: [], lastScanTimestamp: null },
  workloadShapes: null,
  zoom: { startFrac: 0, endFrac: 1, dragging: false, dragX: 0 },
  waterfallBoxes: [],
};

const CORE_ROLES = {
  0: "Host HIP",
  1: "AVX-512", 2: "AVX-512", 3: "AVX-512", 4: "AVX-512", 5: "AVX-512", 6: "AVX-512", 7: "AVX-512",
  8: "GPU IRQ",
  9: "SMT", 10: "SMT", 11: "SMT", 12: "SMT", 13: "SMT",
  14: "Packer", 15: "Packer",
};

const LANE_ORDER = ["gateway_sched", "gpu_compute", "pcie_sdma", "host_core0", "cpu_avx512", "nvme_io"];
const LANE_LABELS = {
  gateway_sched: "Gateway / KV",
  gpu_compute: "GPU gfx1201",
  pcie_sdma: "PCIe SDMA",
  host_core0: "Host Core 0",
  cpu_avx512: "Zen 4 AVX-512",
  nvme_io: "Dual-NVMe I/O",
};
const LANE_COLORS = {
  gateway_sched: "#94a3b8",
  gpu_compute: "#22c55e",
  pcie_sdma: "#a855f7",
  host_core0: "#38bdf8",
  cpu_avx512: "#f59e0b",
  nvme_io: "#ef4444",
};

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = String(text);
  return node;
}

async function apiJson(path, init) {
  const res = await fetch(path, init);
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return res.json();
}

// Tabs
for (const btn of document.querySelectorAll(".tab")) {
  btn.addEventListener("click", () => {
    for (const b of document.querySelectorAll(".tab")) b.classList.remove("active");
    for (const p of document.querySelectorAll(".tab-panel")) p.classList.remove("active");
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "trajectories") drawWaterfall();
  });
}

function renderStatus() {
  const st = state.status;
  const bEng = $("badge-engine");
  if (state.airigOnline && st) {
    bEng.className = "badge ok";
    bEng.textContent = `:8091 ONLINE · ${st.arch || "engine"}`;
  } else {
    bEng.className = "badge warn";
    bEng.textContent = `:8091 ${state.airigMode.toUpperCase()}`;
  }
  if (!st) return;

  $("active-model-id").textContent = st.model || "--";
  if (st.trace_level && $("select-trace-level").value !== st.trace_level) {
    $("select-trace-level").value = st.trace_level;
  }

  const q = st.quant_integrity || {};
  const bQuant = $("badge-quant");
  const denseMb = q.dense_vram_mb ?? st.gpu?.dense_vram_mb ?? 0;
  const bankA = q.bank_a_mxfp4_experts ?? (denseMb >= 7500 && (st.gpu?.moe_gpu_experts ?? 0) >= 1600 ? 380 : 0);
  const denseOk = q.dense_q8_intact ?? (denseMb >= 7500);
  const qOk = st.arch !== "deepseek41" || (denseOk && bankA >= 380);
  bQuant.className = `badge ${qOk ? "ok" : "err"}`;
  bQuant.textContent = st.arch === "deepseek41"
    ? `Q8_0 Dense + ${bankA} MXFP4 Bank A`
    : `${st.arch} (${st.gpu?.moe_gpu_experts ?? 0} GPU exp)`;

  const swapKb = q.vm_swap_kb ?? 0;
  const bSwap = $("badge-swap");
  bSwap.className = `badge ${swapKb === 0 ? "ok" : "err"}`;
  bSwap.textContent = `VmSwap ${swapKb} KiB`;

  const sc = st.scheduler || {};
  $("kv-usage").textContent = `${sc.kv_pages_used ?? 0} / ${sc.kv_pages_total ?? 0}`;
  $("decode-slots").textContent = `${sc.active_decode_slots ?? 0} / ${sc.max_active_slots ?? 4}`;
  $("moe-hit").textContent = `${((st.moe?.hit_rate ?? 0) * 100).toFixed(1)}%`;
  $("spec-accept").textContent = `${((st.speculative?.accept_rate ?? 0) * 100).toFixed(1)}%`;

  // Stacked VRAM bar
  const g = st.gpu || {};
  const tot = Math.max(1, g.total_vram_mb || 32624);
  const segs = [
    { label: "Dense Q8_0", mb: g.dense_vram_mb || 0, color: "#38bdf8" },
    { label: "MoE Bank A+B", mb: g.moe_vram_mb || 0, color: "#22c55e" },
    { label: "DSpark / MTP", mb: g.mtp_vram_mb || 0, color: "#a855f7" },
    { label: "KV + Scratch", mb: g.kv_state_vram_mb || 0, color: "#f59e0b" },
    { label: "Free", mb: g.free_vram_mb || 0, color: "#334155" },
  ];
  const bar = $("vram-bar");
  const leg = $("vram-legend");
  bar.replaceChildren();
  leg.replaceChildren();
  for (const s of segs) {
    const d = document.createElement("div");
    d.style.width = `${Math.max(0.5, (s.mb / tot) * 100)}%`;
    d.style.background = s.color;
    d.title = `${s.label}: ${s.mb} MiB`;
    bar.appendChild(d);

    const item = el("span");
    const dot = el("span", "legend-dot");
    dot.style.background = s.color;
    item.appendChild(dot);
    item.appendChild(document.createTextNode(`${s.label} ${s.mb}M`));
    leg.appendChild(item);
  }
}

function renderHwSample(hw) {
  if (!hw) return;
  $("gpu-busy").textContent = `${hw.gpu.busy_pct}%`;
  $("gpu-power").textContent = `${hw.gpu.power_w} W`;
  $("gpu-temp").textContent = `${hw.gpu.edge_temp_c} / ${hw.gpu.vram_temp_c} °C`;
  $("gpu-gtt").textContent = `${hw.gpu.gtt_used_mb} MiB`;
  $("gpu-clocks").textContent = `SCLK ${hw.gpu.sclk_mhz} · MCLK ${hw.gpu.mclk_mhz} MHz`;

  const usedRamGb = ((hw.mem.mem_total_mb - hw.mem.mem_available_mb) / 1024).toFixed(1);
  const totRamGb = (hw.mem.mem_total_mb / 1024).toFixed(1);
  $("ddr5-stat").textContent = `DDR5 ${usedRamGb} / ${totRamGb} GiB`;

  const cg = $("core-grid");
  cg.replaceChildren();
  for (const c of (hw.cores || []).slice(0, 16)) {
    const cell = el("div", "core-cell");
    const top = el("div", "c-top");
    top.appendChild(el("span", "mono", `C${c.core_id}`));
    top.appendChild(el("span", "mono", `${Math.round(c.busy_pct)}%`));
    const role = el("div", "c-role", `${CORE_ROLES[c.core_id] || "Core"}${c.irq_pct >= 1 ? ` · IRQ ${c.irq_pct.toFixed(0)}%` : ""}`);
    const meter = el("div", "core-meter");
    const fill = el("div", "core-fill");
    fill.style.width = `${Math.min(100, c.busy_pct)}%`;
    fill.style.background = c.core_id === 8 && c.irq_pct > 2 ? "#a855f7" : c.busy_pct > 80 ? "#22c55e" : "#38bdf8";
    meter.appendChild(fill);
    cell.append(top, role, meter);
    cg.appendChild(cell);
  }

  const nl = $("nvme-list");
  nl.replaceChildren();
  for (const d of hw.nvme || []) {
    const row = el("div", "nvme-item");
    row.appendChild(el("span", "mono", d.dev));
    row.appendChild(el("span", "mono", `R ${d.read_mb_s.toFixed(1)} MB/s · W ${d.write_mb_s.toFixed(1)} MB/s · QD ${d.in_flight}`));
    nl.appendChild(row);
  }

  drawSparkline();
}

function drawSparkline() {
  const cv = $("spark-canvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const hist = state.hwHistory.slice(-120);
  if (hist.length < 2) return;

  // Grid
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (const y of [h * 0.25, h * 0.5, h * 0.75]) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  const plot = (fn, maxVal, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    hist.forEach((pt, idx) => {
      const x = (idx / (hist.length - 1)) * w;
      const v = Math.min(maxVal, Math.max(0, fn(pt)));
      const y = h - 6 - (v / maxVal) * (h - 12);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  plot((p) => p.gpu.busy_pct, 100, "#22c55e");
  plot((p) => (p.nvme || []).reduce((s, x) => s + x.read_mb_s, 0), 6000, "#ef4444");
}

function renderWorkloadShapes() {
  const ws = state.workloadShapes;
  if (!ws || !ws.sample_count) return;
  const topB = Object.entries(ws.top_bottlenecks || {})
    .map(([k, v]) => `${k}:${v}`)
    .join(", ") || "none";
  $("workload-shapes").textContent =
    `Workload shapes (n=${ws.sample_count}, text-free): prompt avg=${ws.mean_prompt_tokens} (p95=${ws.p95_prompt_tokens}), ` +
    `prefix_cache=${(ws.mean_cached_ratio * 100).toFixed(1)}%, gen avg=${ws.mean_generated_tokens}, bottlenecks=[${topB}]`;
}

function populateTrajectorySelectors() {
  const sel = $("traj-select");
  const baseSel = $("traj-diff-base");
  const prevCur = sel.value;
  const prevBase = baseSel.value;
  sel.replaceChildren();
  baseSel.replaceChildren(el("option", "", "(none)"));
  baseSel.firstChild.value = "";

  for (const t of state.trajectories) {
    const label = `[${t.tag}] ${t.id.slice(-14)} · P:${t.prompt_tokens} G:${t.generated_tokens} · ${t.decode_tok_s.toFixed(1)} tok/s · ${t.top_bottleneck || "OK"}`;
    const o1 = el("option", "", label);
    o1.value = t.id;
    sel.appendChild(o1);

    const o2 = el("option", "", label);
    o2.value = t.id;
    baseSel.appendChild(o2);
  }
  if (prevCur && state.trajectories.some((t) => t.id === prevCur)) sel.value = prevCur;
  if (prevBase && state.trajectories.some((t) => t.id === prevBase)) baseSel.value = prevBase;
}

async function loadSelectedTrajectory() {
  const id = $("traj-select").value;
  if (!id) return;
  try {
    state.currentTraj = await apiJson(`/api/trajectories/${encodeURIComponent(id)}`);
    state.zoom = { startFrac: 0, endFrac: 1, dragging: false, dragX: 0 };
    renderTrajectoryDetails();
    await updateDiffIfSelected();
  } catch (err) {
    console.error(err);
  }
}

async function updateDiffIfSelected() {
  const baseId = $("traj-diff-base").value;
  const candId = $("traj-select").value;
  const banner = $("diff-banner");
  if (!baseId || !candId || baseId === candId) {
    banner.classList.add("hidden");
    return;
  }
  try {
    const d = await apiJson(`/api/trajectories/compare?a=${encodeURIComponent(baseId)}&b=${encodeURIComponent(candId)}`);
    state.diffResult = d;
    banner.classList.remove("hidden");
    banner.replaceChildren();
    const hdr = el("div", "mono");
    hdr.textContent =
      `DIFF ${d.baseline_id} -> ${d.candidate_id} | Wall Speedup: ${d.wall_speedup_pct >= 0 ? "+" : ""}${d.wall_speedup_pct.toFixed(2)}% | ` +
      `Decode tok/s: ${d.decode_tok_s_delta_pct >= 0 ? "+" : ""}${d.decode_tok_s_delta_pct.toFixed(2)}% | ` +
      `Prefill tok/s: ${d.prefill_tok_s_delta_pct >= 0 ? "+" : ""}${d.prefill_tok_s_delta_pct.toFixed(2)}% | ` +
      `Quant Preserved: ${d.quant_preserved ? "YES" : "NO"} (Bank A MXFP4 delta: ${d.bank_a_mxfp4_delta >= 0 ? "+" : ""}${d.bank_a_mxfp4_delta})`;
    banner.appendChild(hdr);
  } catch {
    banner.classList.add("hidden");
  }
}

function renderTrajectoryDetails() {
  const tr = state.currentTraj;
  if (!tr) return;
  const s = tr.summary;
  $("traj-headline").textContent =
    `Wall ${s.wall_ms.toFixed(1)} ms (Prefill ${s.prefill_ms.toFixed(1)} ms @ ${s.prefill_tok_s.toFixed(1)} tok/s · ` +
    `Decode ${s.decode_ms.toFixed(1)} ms @ ${s.decode_tok_s.toFixed(2)} tok/s) · Critical Lane: ${s.critical_lane}`;

  const tbody = $("comp-table").querySelector("tbody");
  tbody.replaceChildren();
  for (const c of tr.components || []) {
    const row = el("tr");
    row.append(
      el("td", "mono", LANE_LABELS[c.lane] || c.lane),
      el("td", "mono", c.active_ms.toFixed(2)),
      el("td", "mono", c.overlapped_ms.toFixed(2)),
      el("td", "mono", `${c.exposed_critical_ms.toFixed(2)} (${c.exposed_critical_pct.toFixed(0)}%)`),
      el("td", "mono", `${(100 - c.utilization_pct).toFixed(1)}%`),
      el("td", "mono", c.effective_gb_s > 0 ? c.effective_gb_s.toFixed(2) : "--"),
      el("td", "mono", c.sol_pct > 0 ? `${c.sol_pct.toFixed(1)}%` : "--"),
    );
    tbody.appendChild(row);
  }

  const fl = $("bottleneck-list");
  fl.replaceChildren();
  if (!tr.bottlenecks || tr.bottlenecks.length === 0) {
    fl.appendChild(el("div", "finding", "No severe stall anomalies detected on this trajectory."));
  } else {
    for (const b of tr.bottlenecks) {
      const card = el("div", `finding ${b.severity}`);
      const h = el("div", "f-hdr");
      h.append(el("span", "mono", b.code), el("span", "mono", `${b.impact_ms.toFixed(2)} ms (${b.impact_pct.toFixed(1)}%)`));
      card.append(h, el("div", "f-sub", b.summary), el("div", "f-sub mono", `Anchor: ${b.code_anchor}`));
      fl.appendChild(card);
    }
  }

  const sb = $("core-skew-bars");
  sb.replaceChildren();
  const maxCoreNs = Math.max(1, ...(tr.cores || []).map((c) => c.busy_ns + c.barrier_skew_ns));
  for (const c of tr.cores || []) {
    const r = el("div", "skew-row");
    r.appendChild(el("span", "mono", `Core ${c.core_id}`));
    const bar = el("div", "stacked-bar");
    bar.style.height = "10px";
    const b1 = el("div");
    b1.style.width = `${(c.busy_ns / maxCoreNs) * 100}%`;
    b1.style.background = "#22c55e";
    const b2 = el("div");
    b2.style.width = `${(c.barrier_skew_ns / maxCoreNs) * 100}%`;
    b2.style.background = "#ef4444";
    bar.append(b1, b2);
    r.appendChild(bar);
    r.appendChild(el("span", "mono", `${(c.busy_ns / 1e6).toFixed(1)}m / ${(c.barrier_skew_ns / 1e6).toFixed(1)}m`));
    sb.appendChild(r);
  }

  drawWaterfall();
  drawLayerHeatmap();
}

function drawWaterfall() {
  const cv = $("waterfall-canvas");
  const tr = state.currentTraj;
  if (!cv || !tr) return;
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);

  const labelW = 128;
  const plotW = w - labelW - 16;
  const laneH = Math.floor((h - 28) / LANE_ORDER.length);
  const totalNs = Math.max(1000, tr.summary.wall_ms * 1e6);
  const winStartNs = state.zoom.startFrac * totalNs;
  const winEndNs = Math.max(winStartNs + 1000, state.zoom.endFrac * totalNs);
  const winDurNs = winEndNs - winStartNs;

  ctx.font = "11px JetBrains Mono, monospace";
  LANE_ORDER.forEach((lane, idx) => {
    const y = 20 + idx * laneH;
    ctx.fillStyle = idx % 2 === 0 ? "#0d121c" : "#111826";
    ctx.fillRect(0, y, w, laneH - 2);
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(LANE_LABELS[lane], 8, y + laneH * 0.62);
  });

  // Time ruler
  ctx.fillStyle = "#64748b";
  for (let tick = 0; tick <= 5; tick++) {
    const frac = tick / 5;
    const x = labelW + frac * plotW;
    const ms = (winStartNs + frac * winDurNs) / 1e6;
    ctx.fillText(`${ms.toFixed(2)} ms`, x - 18, 13);
  }

  const boxes = [];
  for (const sp of tr.spans || []) {
    if (sp.end_ns < winStartNs || sp.start_ns > winEndNs) continue;
    const laneIdx = LANE_ORDER.indexOf(sp.lane);
    if (laneIdx < 0) continue;
    const x0 = labelW + Math.max(0, ((sp.start_ns - winStartNs) / winDurNs) * plotW);
    const x1 = labelW + Math.min(plotW, ((sp.end_ns - winStartNs) / winDurNs) * plotW);
    const bw = Math.max(1.5, x1 - x0);
    const y = 23 + laneIdx * laneH;
    const bh = laneH - 8;
    ctx.fillStyle = LANE_COLORS[sp.lane] || "#38bdf8";
    ctx.fillRect(x0, y, bw, bh);
    boxes.push({ x: x0, y, w: bw, h: bh, sp });
  }
  state.waterfallBoxes = boxes;
}

function drawLayerHeatmap() {
  const cv = $("layer-canvas");
  const tr = state.currentTraj;
  if (!cv || !tr || !tr.layers) return;
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);

  const layers = tr.layers;
  if (layers.length === 0) return;
  const cols = 10;
  const rows = Math.ceil(layers.length / cols);
  const cw = w / cols;
  const ch = h / rows;

  const totals = layers.map((l) => l.gpu_ns + l.cpu_phase1a_ns + l.nvme_wait_ns + l.cpu_phase1b_ns + l.sync_stall_ns);
  const maxNs = Math.max(1, ...totals);

  ctx.font = "11px JetBrains Mono, monospace";
  layers.forEach((lp, idx) => {
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    const x = c * cw + 2;
    const y = r * ch + 2;
    const intensity = Math.min(1, totals[idx] / maxNs);
    const coldFrac = lp.nvme_cold_misses > 0 ? Math.min(1, lp.nvme_cold_misses / 12) : 0;
    const red = Math.round(30 + 210 * Math.max(intensity * 0.7, coldFrac));
    const green = Math.round(60 + 130 * (1 - coldFrac) * intensity);
    ctx.fillStyle = `rgb(${red}, ${green}, 70)`;
    ctx.fillRect(x, y, cw - 4, ch - 4);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(`L${String(lp.layer).padStart(2, "0")}`, x + 5, y + 15);
    const ms = (totals[idx] / 1e6).toFixed(1);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(`${ms}m`, x + 5, y + 30);
  });
}

// Waterfall zoom/pan & hover
const wf = $("waterfall-canvas");
wf.addEventListener("wheel", (e) => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 0.8 : 1.25;
  const span = (state.zoom.endFrac - state.zoom.startFrac) * factor;
  const mid = (state.zoom.startFrac + state.zoom.endFrac) / 2;
  state.zoom.startFrac = Math.max(0, mid - span / 2);
  state.zoom.endFrac = Math.min(1, Math.max(state.zoom.startFrac + 0.002, mid + span / 2));
  drawWaterfall();
});
wf.addEventListener("dblclick", () => {
  state.zoom.startFrac = 0; state.zoom.endFrac = 1; drawWaterfall();
});
wf.addEventListener("mousemove", (e) => {
  const rect = wf.getBoundingClientRect();
  const sx = ((e.clientX - rect.left) / rect.width) * wf.width;
  const sy = ((e.clientY - rect.top) / rect.height) * wf.height;
  const hit = state.waterfallBoxes.find((b) => sx >= b.x && sx <= b.x + b.w && sy >= b.y && sy <= b.y + b.h);
  if (hit) {
    const durUs = ((hit.sp.end_ns - hit.sp.start_ns) / 1000).toFixed(1);
    $("waterfall-hover").textContent =
      `${hit.sp.lane} :: ${hit.sp.phase} | dur=${durUs} us` +
      (hit.sp.layer !== undefined ? ` | L${hit.sp.layer}` : "") +
      (hit.sp.step !== undefined ? ` | step=${hit.sp.step}` : "") +
      (hit.sp.bytes ? ` | ${(hit.sp.bytes / 1024).toFixed(1)} KiB` : "");
  }
});

function renderExperiments() {
  const tbody = $("exp-table").querySelector("tbody");
  tbody.replaceChildren();
  for (const ex of [...state.experiments].reverse()) {
    const row = el("tr");
    const vBadge = el("span", `badge ${ex.verdict === "PROMOTED" || ex.verdict === "BASELINE" ? "ok" : "err"}`, ex.verdict);
    const vTd = el("td");
    vTd.appendChild(vBadge);
    row.append(
      el("td", "mono", ex.id),
      el("td", "mono", `${ex.category}${ex.stage ? ` (${ex.stage})` : ""}`),
      el("td", "", ex.hypothesis),
      vTd,
      el("td", "", ex.lesson),
    );
    tbody.appendChild(row);
  }
}

function renderModelWatch() {
  const mw = state.modelWatch;
  $("scout-last-scan").textContent = mw.lastScanTimestamp ? `Last scan: ${mw.lastScanTimestamp}` : "Not scanned yet";
  const grid = $("model-cards");
  grid.replaceChildren();
  if (!mw.candidates || mw.candidates.length === 0) {
    grid.appendChild(el("div", "mono", "No advisory model candidates cached yet. Click 'Scan Watched Orgs Now'."));
    return;
  }
  for (const c of mw.candidates) {
    const card = el("div", `model-card ${c.userState === "dismissed" ? "dismissed" : ""}`);
    const top = el("div");
    const title = el("div", "mono");
    const link = el("a", "mono", c.modelId);
    if (typeof c.url === "string" && c.url.startsWith("https://huggingface.co/")) {
      link.href = c.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.style.color = "#38bdf8";
    }
    title.appendChild(link);
    top.append(
      title,
      el("div", "subtitle", `Fit Score: ${c.recommendationScore}/100 · Likes: ${c.likes} · Downloads: ${c.downloads}`),
      el("div", "workload-box", c.rationale),
    );
    const actions = el("div", "action-bar");
    const bBook = el("button", "btn", c.userState === "bookmarked" ? "Bookmarked ★" : "Bookmark");
    bBook.onclick = async () => {
      state.modelWatch = await apiJson("/api/model-watch/status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ modelId: c.modelId, userState: "bookmarked" }),
      });
      renderModelWatch();
    };
    const bDis = el("button", "btn", "Dismiss");
    bDis.onclick = async () => {
      state.modelWatch = await apiJson("/api/model-watch/status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ modelId: c.modelId, userState: "dismissed" }),
      });
      renderModelWatch();
    };
    actions.append(bBook, bDis);
    card.append(top, actions);
    grid.appendChild(card);
  }
}

function pushEventLine(kind, text) {
  const feed = $("event-feed");
  const line = el("div", "event-item", `[${new Date().toLocaleTimeString()}] [${kind}] ${text}`);
  feed.prepend(line);
  while (feed.children.length > 200) feed.removeChild(feed.lastChild);
}

// Wire interactive controls
$("select-trace-level").addEventListener("change", async (e) => {
  await apiJson("/api/trace/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ level: e.target.value }),
  });
});
$("traj-select").addEventListener("change", loadSelectedTrajectory);
$("traj-diff-base").addEventListener("change", updateDiffIfSelected);
$("btn-refresh-traj").addEventListener("click", async () => {
  const r = await apiJson("/api/trajectories");
  state.trajectories = r.trajectories || [];
  populateTrajectorySelectors();
  await loadSelectedTrajectory();
});
$("btn-perfetto").addEventListener("click", () => {
  const id = $("traj-select").value;
  if (id) window.open(`/api/trajectories/${encodeURIComponent(id)}/perfetto`, "_blank");
});
$("btn-clear-events").addEventListener("click", () => $("event-feed").replaceChildren());

$("btn-save-goals").addEventListener("click", async () => {
  const updated = await apiJson("/api/goals", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      activeProfile: $("goal-profile-select").value,
      promotion: { mode: $("goal-promo-mode").value },
      schedule: {
        enabled: $("goal-sched-enabled").value === "true",
        windowStartLocal: $("goal-win-start").value,
        windowCutoffLocal: $("goal-win-cutoff").value,
      },
    }),
  });
  pushEventLine("goals", `Updated activeProfile=${updated.activeProfile}, mode=${updated.promotion.mode}`);
});

$("btn-run-once").addEventListener("click", async () => {
  await apiJson("/api/autopilot/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mockGpu: false }),
  });
});
$("btn-run-mock").addEventListener("click", async () => {
  await apiJson("/api/autopilot/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mockGpu: true }),
  });
});
$("btn-abort-loop").addEventListener("click", async () => {
  await apiJson("/api/autopilot/abort", { method: "POST" });
});
$("btn-rollback-prod").addEventListener("click", async () => {
  const res = await apiJson("/api/autopilot/rollback", { method: "POST" });
  $("binary-lineage").textContent = `Rollback status: ${JSON.stringify(res)}`;
});
$("btn-scan-models").addEventListener("click", async () => {
  $("scout-last-scan").textContent = "Scanning HuggingFace watched orgs...";
  state.modelWatch = await apiJson("/api/model-watch/scan", { method: "POST" });
  renderModelWatch();
});

async function bootstrap() {
  const data = await apiJson("/api/bootstrap");
  state.airigOnline = Boolean(data.airigOnline);
  state.airigMode = data.airigMode || "offline";
  state.status = data.status;
  state.hwHistory = data.hwSamples || [];
  state.trajectories = data.trajectories || [];
  state.experiments = data.experiments || [];
  state.modelWatch = data.modelWatch || { candidates: [] };
  state.workloadShapes = data.workloadShapes || null;

  if (data.goals) {
    $("goal-profile-select").value = data.goals.activeProfile;
    $("goal-promo-mode").value = data.goals.promotion.mode;
    $("goal-win-start").value = data.goals.schedule.windowStartLocal;
    $("goal-win-cutoff").value = data.goals.schedule.windowCutoffLocal;
    $("goal-sched-enabled").value = String(data.goals.schedule.enabled);
  }
  if (data.autopilotState) {
    $("autopilot-phase-badge").textContent = data.autopilotState.phase;
    $("binary-lineage").textContent =
      `Promoted binary: ${data.autopilotState.currentBinary || "repo default"} | Fallback: ${data.autopilotState.lastKnownGoodBinary || "ready"}`;
    if (Array.isArray(data.autopilotState.recentLogs)) {
      $("autopilot-log").textContent = data.autopilotState.recentLogs.join("\n") || "Idle.";
    }
  }

  renderStatus();
  if (state.hwHistory.length > 0) renderHwSample(state.hwHistory[state.hwHistory.length - 1]);
  renderWorkloadShapes();
  populateTrajectorySelectors();
  if (state.trajectories.length > 0) await loadSelectedTrajectory();
  renderExperiments();
  renderModelWatch();

  // Connect live SSE feed from Control Plane (:8092)
  const es = new EventSource("/api/stream");
  es.addEventListener("hw_sample", (e) => {
    const hw = JSON.parse(e.data);
    state.hwHistory.push(hw);
    if (state.hwHistory.length > 240) state.hwHistory.shift();
    renderHwSample(hw);
  });
  es.addEventListener("airig_status", (e) => {
    const payload = JSON.parse(e.data);
    state.airigOnline = payload.online;
    state.airigMode = payload.mode || "offline";
    if (payload.status) state.status = payload.status;
    renderStatus();
  });
  es.addEventListener("engine_event", (e) => {
    const ev = JSON.parse(e.data);
    pushEventLine(ev.kind, JSON.stringify(ev.detail));
  });
  es.addEventListener("trajectory_complete", (e) => {
    const sum = JSON.parse(e.data);
    state.trajectories.unshift(sum);
    populateTrajectorySelectors();
    pushEventLine("trajectory", `${sum.id} · ${sum.decode_tok_s.toFixed(2)} tok/s · crit=${sum.critical_lane}`);
  });
  es.addEventListener("autopilot_event", (e) => {
    const ev = JSON.parse(e.data);
    if (ev.phase) $("autopilot-phase-badge").textContent = ev.phase;
    if (ev.iterationLabel) $("autopilot-iter-lbl").textContent = ev.iterationLabel;
    if (ev.message) {
      const box = $("autopilot-log");
      box.textContent = `${box.textContent}\n${ev.message}`.slice(-24000);
      box.scrollTop = box.scrollHeight;
      pushEventLine("autopilot", ev.message);
    }
    if (ev.experimentsUpdated) {
      apiJson("/api/bootstrap").then((b) => {
        state.experiments = b.experiments || [];
        renderExperiments();
      });
    }
  });
}

bootstrap().catch((err) => console.error("Dashboard bootstrap error:", err));
