// AI-Rig Unified Silicon, 6-Lane Trajectory & Autopilot Dashboard Module
// Integrated directly into the Passkey-authenticated AI-Rig Chat Studio PWA.

const CORE_ROLES = {
  0: 'Host HIP',
  1: 'AVX-512',
  2: 'AVX-512',
  3: 'AVX-512',
  4: 'AVX-512',
  5: 'AVX-512',
  6: 'AVX-512',
  7: 'AVX-512',
  8: 'Stage/IRQ',
  9: 'SMT',
  10: 'SMT',
  11: 'SMT',
  12: 'SMT',
  13: 'SMT',
  14: 'Packer',
  15: 'Packer',
};

const LANE_ORDER = [
  'gateway_sched',
  'gpu_compute',
  'pcie_sdma',
  'host_core0',
  'cpu_avx512',
  'nvme_io',
];

const LANE_LABELS = {
  gateway_sched: 'Gateway / KV',
  gpu_compute: 'GPU gfx1201',
  pcie_sdma: 'PCIe SDMA',
  host_core0: 'Host Core 0',
  cpu_avx512: 'Zen 4 AVX-512',
  nvme_io: 'Dual-NVMe I/O',
};

const DASH_TABS = ['overview', 'trajectories', 'autopilot', 'events', 'models'];

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = String(text);
  return node;
}

function cssVar(name, fallback) {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

function isLightSurface() {
  const raw = cssVar('--bg', '#090c12');
  const hex = /^#([0-9a-f]{6})$/i.exec(raw);
  if (hex) {
    const n = parseInt(hex[1], 16);
    const r = (n >> 16) & 255;
    const g = (n >> 8) & 255;
    const b = n & 255;
    return 0.299 * r + 0.587 * g + 0.114 * b > 140;
  }
  const rgb = /rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(raw);
  if (rgb) {
    return 0.299 * Number(rgb[1]) + 0.587 * Number(rgb[2]) + 0.114 * Number(rgb[3]) > 140;
  }
  return document.documentElement.getAttribute('data-theme') === 'light';
}

function getLaneColors() {
  return {
    gateway_sched: cssVar('--muted', '#94a3b8'),
    gpu_compute: cssVar('--green', '#22c55e'),
    pcie_sdma: cssVar('--purple', '#a855f7'),
    host_core0: cssVar('--accent', '#38bdf8'),
    cpu_avx512: cssVar('--amber', '#f59e0b'),
    nvme_io: cssVar('--red', '#ef4444'),
  };
}

async function apiJson(path, init) {
  const res = await fetch(path, { cache: 'no-store', ...init });
  const text = await res.text();
  let parsed = null;
  try {
    parsed = text ? JSON.parse(text) : {};
  } catch {
    parsed = null;
  }
  if (!res.ok) {
    const msg = parsed?.error || text || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return parsed ?? {};
}

export function createDashboardController({ toast }) {
  const dState = {
    initialized: false,
    authenticated: false,
    visible: false,
    activeTab: 'overview',
    airigOnline: false,
    airigMode: 'connecting',
    controlPlaneOnline: false,
    status: null,
    hwHistory: [],
    trajectories: [],
    currentTraj: null,
    diffResult: null,
    experiments: [],
    modelWatch: { candidates: [], lastScanTimestamp: null },
    workloadShapes: null,
    learningStatus: null,
    autopilotState: null,
    eventsPaused: false,
    telemetryEs: null,
    controlEs: null,
    zoom: { startFrac: 0, endFrac: 1, dragging: false, dragStartX: 0, dragStartFrac: 0 },
    waterfallBoxes: [],
    layerBoxes: [],
  };

  function notify(msg, kind = 'info') {
    if (typeof toast === 'function') toast(msg, kind);
  }

  function pushEventLine(kind, text) {
    if (dState.eventsPaused) return;
    const feed = $('dash-event-feed');
    if (!feed) return;
    const ts = new Date().toLocaleTimeString();
    const row = el('div', 'dash-event-item');
    const tag = el('span', 'dash-ev-tag mono', `[${ts}] [${kind}]`);
    const body = el('span', 'dash-ev-body mono', ` ${text}`);
    row.append(tag, body);
    feed.prepend(row);
    while (feed.children.length > 200) feed.removeChild(feed.lastChild);
  }

  function setActiveSubTab(tab, updateHash = true) {
    const target = DASH_TABS.includes(tab) ? tab : 'overview';
    dState.activeTab = target;
    document.querySelectorAll('[data-dash-tab]').forEach((btn) => {
      const active = btn.dataset.dashTab === target;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    DASH_TABS.forEach((t) => {
      const panel = $(`dash-tab-${t}`);
      if (panel) panel.classList.toggle('active', t === target);
    });
    if (updateHash && dState.visible) {
      const nextUrl = target === 'overview' ? '/dashboard' : `/dashboard#${target}`;
      if (`${location.pathname}${location.hash}` !== nextUrl) {
        history.replaceState({}, '', nextUrl);
      }
    }
    if (dState.visible) {
      requestAnimationFrame(() => redrawCanvases());
    }
  }

  function renderControlPlaneStatus() {
    const cpBadge = $('dash-badge-cp');
    if (cpBadge) {
      cpBadge.className = `dash-badge ${dState.controlPlaneOnline ? 'ok' : 'warn'}`;
      cpBadge.textContent = dState.controlPlaneOnline
        ? 'Autopilot :8092 ONLINE'
        : 'Autopilot Offline · Direct :8091';
    }

    const mutatingBtns = [
      'dash-btn-save-goals',
      'dash-btn-run-once',
      'dash-btn-run-mock',
      'dash-btn-consolidate-skills',
      'dash-btn-abort-loop',
      'dash-btn-rollback-prod',
      'dash-btn-scan-models',
    ];
    for (const id of mutatingBtns) {
      const btn = $(id);
      if (btn) {
        btn.disabled = !dState.controlPlaneOnline;
        btn.title = dState.controlPlaneOnline
          ? ''
          : 'Requires ai-rig-dashboard.service (:8092) running on host';
      }
    }
  }

  function renderStatus() {
    const st = dState.status;
    const bEng = $('dash-badge-engine');
    if (bEng) {
      if (dState.airigOnline && st) {
        bEng.className = 'dash-badge ok';
        bEng.textContent = `Engine ONLINE · ${st.arch || 'ai-rig'}`;
      } else {
        bEng.className = 'dash-badge warn';
        bEng.textContent = `Engine ${(dState.airigMode || 'offline').toUpperCase()}`;
      }
    }
    renderControlPlaneStatus();
    if (!st) return;

    const modelEl = $('dash-active-model');
    if (modelEl) modelEl.textContent = st.model || '--';

    const traceSel = $('dash-trace-level');
    if (traceSel && st.trace_level && traceSel.value !== st.trace_level) {
      traceSel.value = st.trace_level;
    }

    const q = st.quant_integrity || {};
    const bQuant = $('dash-badge-quant');
    if (bQuant) {
      const denseMb = q.dense_vram_mb ?? st.gpu?.dense_vram_mb ?? 0;
      const bankA =
        q.bank_a_mxfp4_experts ??
        (denseMb >= 7500 && (st.gpu?.moe_gpu_experts ?? 0) >= 1600 ? 380 : 0);
      const denseOk = q.dense_q8_intact ?? denseMb >= 7500;
      const qOk = st.arch !== 'deepseek41' || (denseOk && bankA >= 380);
      bQuant.className = `dash-badge ${qOk ? 'ok' : 'err'}`;
      bQuant.textContent =
        st.arch === 'deepseek41'
          ? `Q8_0 Dense + ${bankA} MXFP4 Bank A`
          : `${st.arch || 'model'} (${st.gpu?.moe_gpu_experts ?? 0} GPU exp)`;
    }

    const swapKb = q.vm_swap_kb ?? 0;
    const bSwap = $('dash-badge-swap');
    if (bSwap) {
      bSwap.className = `dash-badge ${swapKb === 0 ? 'ok' : 'err'}`;
      bSwap.textContent = `VmSwap ${swapKb} KiB`;
    }

    const sc = st.scheduler || {};
    if ($('dash-kv-usage')) {
      $('dash-kv-usage').textContent = `${sc.kv_pages_used ?? 0} / ${sc.kv_pages_total ?? 0}`;
    }
    if ($('dash-decode-slots')) {
      $('dash-decode-slots').textContent = `${sc.active_decode_slots ?? 0} / ${sc.max_active_slots ?? 4}`;
    }
    if ($('dash-moe-hit')) {
      $('dash-moe-hit').textContent = st.moe?.lookups
        ? `${((st.moe?.hit_rate ?? 0) * 100).toFixed(1)}%`
        : '--%';
    }
    if ($('dash-spec-accept')) {
      $('dash-spec-accept').textContent = st.speculative?.drafts_proposed
        ? `${((st.speculative?.accept_rate ?? 0) * 100).toFixed(1)}%`
        : '--%';
    }

    const g = st.gpu || {};
    const tot = Math.max(1, g.total_vram_mb || 32624);
    const segs = [
      { label: 'Dense Q8_0', mb: g.dense_vram_mb || 0, color: cssVar('--accent', '#38bdf8') },
      { label: 'MoE Bank A+B', mb: g.moe_vram_mb || 0, color: cssVar('--green', '#22c55e') },
      { label: 'DSpark / MTP', mb: g.mtp_vram_mb || 0, color: cssVar('--purple', '#a855f7') },
      { label: 'KV + Scratch', mb: g.kv_state_vram_mb || 0, color: cssVar('--amber', '#f59e0b') },
      { label: 'Free', mb: g.free_vram_mb || 0, color: 'rgba(148, 163, 184, 0.25)' },
    ];
    const bar = $('dash-vram-bar');
    const leg = $('dash-vram-legend');
    if (bar && leg) {
      bar.replaceChildren();
      leg.replaceChildren();
      for (const s of segs) {
        const d = document.createElement('div');
        d.style.width = `${Math.max(0.5, (s.mb / tot) * 100)}%`;
        d.style.background = s.color;
        d.title = `${s.label}: ${s.mb} MiB`;
        bar.appendChild(d);

        const item = el('span', 'dash-legend-item');
        const dot = el('span', 'dash-legend-dot');
        dot.style.background = s.color;
        item.appendChild(dot);
        item.appendChild(document.createTextNode(`${s.label} ${s.mb}M`));
        leg.appendChild(item);
      }
    }
  }

  function renderHwSample(hw) {
    if (!hw || !hw.gpu) return;
    if ($('dash-gpu-busy')) $('dash-gpu-busy').textContent = `${hw.gpu.busy_pct ?? 0}%`;
    if ($('dash-gpu-power')) $('dash-gpu-power').textContent = `${hw.gpu.power_w ?? 0} W`;
    if ($('dash-gpu-temp')) {
      $('dash-gpu-temp').textContent = `${hw.gpu.edge_temp_c ?? 0} / ${hw.gpu.vram_temp_c ?? 0} °C`;
    }
    if ($('dash-gpu-gtt')) $('dash-gpu-gtt').textContent = `${hw.gpu.gtt_used_mb ?? 0} MiB`;
    if ($('dash-gpu-clocks')) {
      $('dash-gpu-clocks').textContent = `SCLK ${hw.gpu.sclk_mhz ?? 0} · MCLK ${hw.gpu.mclk_mhz ?? 0} MHz`;
    }

    if (hw.mem && $('dash-ddr5-stat')) {
      const usedRamGb = ((hw.mem.mem_total_mb - hw.mem.mem_available_mb) / 1024).toFixed(1);
      const totRamGb = (hw.mem.mem_total_mb / 1024).toFixed(1);
      $('dash-ddr5-stat').textContent = `DDR5 ${usedRamGb} / ${totRamGb} GiB`;
    }

    const cg = $('dash-core-grid');
    if (cg) {
      cg.replaceChildren();
      const cGreen = cssVar('--green', '#22c55e');
      const cPurple = cssVar('--purple', '#a855f7');
      const cAccent = cssVar('--accent', '#38bdf8');
      for (const c of (hw.cores || []).slice(0, 16)) {
        const cell = el('div', 'dash-core-cell');
        const top = el('div', 'dash-core-top');
        top.appendChild(el('span', 'mono', `C${c.core_id}`));
        top.appendChild(el('span', 'mono', `${Math.round(c.busy_pct)}%`));
        const irqText = c.irq_pct >= 1 ? ` · IRQ ${c.irq_pct.toFixed(0)}%` : '';
        const role = el('div', 'dash-core-role', `${CORE_ROLES[c.core_id] || 'Core'}${irqText}`);
        const meter = el('div', 'dash-core-meter');
        const fill = el('div', 'dash-core-fill');
        fill.style.width = `${Math.min(100, c.busy_pct)}%`;
        fill.style.background =
          c.core_id === 8 && c.irq_pct > 2 ? cPurple : c.busy_pct > 80 ? cGreen : cAccent;
        meter.appendChild(fill);
        cell.append(top, role, meter);
        cg.appendChild(cell);
      }
    }

    const nl = $('dash-nvme-list');
    if (nl) {
      nl.replaceChildren();
      for (const d of hw.nvme || []) {
        const row = el('div', 'dash-nvme-item');
        row.appendChild(el('span', 'mono', d.dev));
        row.appendChild(
          el(
            'span',
            'mono',
            `R ${(d.read_mb_s || 0).toFixed(1)} MB/s · W ${(d.write_mb_s || 0).toFixed(1)} MB/s · QD ${d.in_flight ?? 0}`
          )
        );
        nl.appendChild(row);
      }
    }

    if (dState.visible && dState.activeTab === 'overview') {
      drawSparkline();
    }
  }

  function drawSparkline() {
    const cv = $('dash-spark-canvas');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    const w = cv.width;
    const h = cv.height;
    ctx.clearRect(0, 0, w, h);
    const hist = dState.hwHistory.slice(-120);
    if (hist.length < 2) return;

    ctx.strokeStyle = cssVar('--border-strong', 'rgba(148, 163, 184, 0.22)');
    ctx.lineWidth = 1;
    for (const y of [h * 0.25, h * 0.5, h * 0.75]) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    const plot = (fn, maxVal, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      hist.forEach((pt, idx) => {
        const x = (idx / (hist.length - 1)) * w;
        const v = Math.min(maxVal, Math.max(0, fn(pt)));
        const y = h - 6 - (v / maxVal) * (h - 12);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    plot((p) => p.gpu?.busy_pct ?? 0, 100, cssVar('--green', '#22c55e'));
    plot(
      (p) => (p.nvme || []).reduce((s, x) => s + (x.read_mb_s || 0), 0),
      6000,
      cssVar('--red', '#ef4444')
    );
  }

  function renderWorkloadShapes() {
    const box = $('dash-workload-shapes');
    if (!box) return;
    const ws = dState.workloadShapes;
    if (!ws || !ws.sample_count) {
      box.textContent = 'Daytime workload capture: waiting for trajectory samples…';
      return;
    }
    const topB =
      Object.entries(ws.top_bottlenecks || {})
        .map(([k, v]) => `${k}:${v}`)
        .join(', ') || 'none';
    box.textContent =
      `Workload shapes (n=${ws.sample_count}, text-free): prompt avg=${ws.mean_prompt_tokens} (p95=${ws.p95_prompt_tokens}), ` +
      `prefix_cache=${((ws.mean_cached_ratio || 0) * 100).toFixed(1)}%, gen avg=${ws.mean_generated_tokens}, bottlenecks=[${topB}]`;
  }

  function populateTrajectorySelectors() {
    const sel = $('dash-traj-select');
    const baseSel = $('dash-traj-diff-base');
    if (!sel || !baseSel) return;
    const prevCur = sel.value;
    const prevBase = baseSel.value;
    sel.replaceChildren();
    const noneOpt = el('option', '', '(none)');
    noneOpt.value = '';
    baseSel.replaceChildren(noneOpt);

    for (const t of dState.trajectories) {
      const label = `[${t.tag}] ${String(t.id).slice(-14)} · P:${t.prompt_tokens} G:${t.generated_tokens} · ${(t.decode_tok_s || 0).toFixed(1)} tok/s · ${t.top_bottleneck || 'OK'}`;
      const o1 = el('option', '', label);
      o1.value = t.id;
      sel.appendChild(o1);

      const o2 = el('option', '', label);
      o2.value = t.id;
      baseSel.appendChild(o2);
    }
    if (prevCur && dState.trajectories.some((t) => t.id === prevCur)) sel.value = prevCur;
    if (prevBase && dState.trajectories.some((t) => t.id === prevBase)) baseSel.value = prevBase;
  }

  async function loadSelectedTrajectory() {
    const sel = $('dash-traj-select');
    const id = sel?.value;
    if (!id) return;
    try {
      dState.currentTraj = await apiJson(`/v1/trajectories/${encodeURIComponent(id)}`);
      dState.zoom = { startFrac: 0, endFrac: 1, dragging: false, dragStartX: 0, dragStartFrac: 0 };
      renderTrajectoryDetails();
      await updateDiffIfSelected();
    } catch (err) {
      notify(`Trajectory load failed: ${err.message}`, 'error');
    }
  }

  async function updateDiffIfSelected() {
    const baseId = $('dash-traj-diff-base')?.value;
    const candId = $('dash-traj-select')?.value;
    const banner = $('dash-diff-banner');
    if (!banner) return;
    if (!baseId || !candId || baseId === candId) {
      banner.classList.add('hidden');
      return;
    }
    try {
      const d = await apiJson(
        `/v1/trajectories/compare?a=${encodeURIComponent(baseId)}&b=${encodeURIComponent(candId)}`
      );
      dState.diffResult = d;
      banner.classList.remove('hidden');
      banner.replaceChildren();
      const hdr = el('div', 'mono');
      hdr.textContent =
        `DIFF ${d.baseline_id} -> ${d.candidate_id} | Wall Speedup: ${d.wall_speedup_pct >= 0 ? '+' : ''}${d.wall_speedup_pct.toFixed(2)}% | ` +
        `Decode tok/s: ${d.decode_tok_s_delta_pct >= 0 ? '+' : ''}${d.decode_tok_s_delta_pct.toFixed(2)}% | ` +
        `Prefill tok/s: ${d.prefill_tok_s_delta_pct >= 0 ? '+' : ''}${d.prefill_tok_s_delta_pct.toFixed(2)}% | ` +
        `Quant Preserved: ${d.quant_preserved ? 'YES' : 'NO'} (Bank A MXFP4 delta: ${d.bank_a_mxfp4_delta >= 0 ? '+' : ''}${d.bank_a_mxfp4_delta})`;
      banner.appendChild(hdr);
    } catch {
      banner.classList.add('hidden');
    }
  }

  function renderTrajectoryDetails() {
    const tr = dState.currentTraj;
    if (!tr || !tr.summary) return;
    const s = tr.summary;
    const headline = $('dash-traj-headline');
    if (headline) {
      headline.textContent =
        `Wall ${(s.wall_ms || 0).toFixed(1)} ms (Prefill ${(s.prefill_ms || 0).toFixed(1)} ms @ ${(s.prefill_tok_s || 0).toFixed(1)} tok/s · ` +
        `Decode ${(s.decode_ms || 0).toFixed(1)} ms @ ${(s.decode_tok_s || 0).toFixed(2)} tok/s) · Critical Lane: ${s.critical_lane || '--'}`;
    }

    const tbody = $('dash-comp-table')?.querySelector('tbody');
    if (tbody) {
      tbody.replaceChildren();
      for (const c of tr.components || []) {
        const row = el('tr');
        row.append(
          el('td', 'mono', LANE_LABELS[c.lane] || c.lane),
          el('td', 'mono', (c.active_ms || 0).toFixed(2)),
          el('td', 'mono', (c.overlapped_ms || 0).toFixed(2)),
          el(
            'td',
            'mono',
            `${(c.exposed_critical_ms || 0).toFixed(2)} (${(c.exposed_critical_pct || 0).toFixed(0)}%)`
          ),
          el('td', 'mono', `${(100 - (c.utilization_pct || 0)).toFixed(1)}%`),
          el('td', 'mono', c.effective_gb_s > 0 ? c.effective_gb_s.toFixed(2) : '--'),
          el('td', 'mono', c.sol_pct > 0 ? `${c.sol_pct.toFixed(1)}%` : '--')
        );
        tbody.appendChild(row);
      }
    }

    const fl = $('dash-bottleneck-list');
    if (fl) {
      fl.replaceChildren();
      if (!tr.bottlenecks || tr.bottlenecks.length === 0) {
        fl.appendChild(
          el('div', 'dash-finding', 'No severe stall anomalies detected on this trajectory.')
        );
      } else {
        for (const b of tr.bottlenecks) {
          const card = el('div', `dash-finding ${b.severity || ''}`);
          const h = el('div', 'dash-finding-hdr');
          h.append(
            el('span', 'mono', b.code),
            el('span', 'mono', `${(b.impact_ms || 0).toFixed(2)} ms (${(b.impact_pct || 0).toFixed(1)}%)`)
          );
          card.append(
            h,
            el('div', 'dash-finding-sub', b.summary),
            el('div', 'dash-finding-sub mono', `Anchor: ${b.code_anchor}`)
          );
          fl.appendChild(card);
        }
      }
    }

    const sb = $('dash-core-skew-bars');
    if (sb) {
      sb.replaceChildren();
      const cGreen = cssVar('--green', '#22c55e');
      const cRed = cssVar('--red', '#ef4444');
      const maxCoreNs = Math.max(
        1,
        ...(tr.cores || []).map((c) => (c.busy_ns || 0) + (c.barrier_skew_ns || 0))
      );
      for (const c of tr.cores || []) {
        const r = el('div', 'dash-skew-row');
        r.appendChild(el('span', 'mono', `Core ${c.core_id}`));
        const bar = el('div', 'dash-stacked-bar');
        bar.style.height = '10px';
        const b1 = el('div');
        b1.style.width = `${((c.busy_ns || 0) / maxCoreNs) * 100}%`;
        b1.style.background = cGreen;
        const b2 = el('div');
        b2.style.width = `${((c.barrier_skew_ns || 0) / maxCoreNs) * 100}%`;
        b2.style.background = cRed;
        bar.append(b1, b2);
        r.appendChild(bar);
        r.appendChild(
          el(
            'span',
            'mono',
            `${((c.busy_ns || 0) / 1e6).toFixed(1)}m / ${((c.barrier_skew_ns || 0) / 1e6).toFixed(1)}m`
          )
        );
        sb.appendChild(r);
      }
    }

    drawWaterfall();
    drawLayerHeatmap();
  }

  function drawWaterfall() {
    const cv = $('dash-waterfall-canvas');
    const tr = dState.currentTraj;
    if (!cv || !tr || !tr.summary) return;
    const ctx = cv.getContext('2d');
    const w = cv.width;
    const h = cv.height;
    ctx.clearRect(0, 0, w, h);

    const isLight = isLightSurface();
    const rowEven = isLight ? '#f1f5f9' : 'rgba(13, 18, 28, 0.85)';
    const rowOdd = isLight ? '#e2e8f0' : 'rgba(19, 27, 42, 0.85)';
    const textCol = cssVar('--text-2', '#94a3b8');
    const mutedCol = cssVar('--muted', '#64748b');
    const laneColors = getLaneColors();

    const labelW = 132;
    const plotW = w - labelW - 16;
    const laneH = Math.floor((h - 28) / LANE_ORDER.length);
    const totalNs = Math.max(1000, (tr.summary.wall_ms || 0.001) * 1e6);
    const winStartNs = dState.zoom.startFrac * totalNs;
    const winEndNs = Math.max(winStartNs + 1000, dState.zoom.endFrac * totalNs);
    const winDurNs = winEndNs - winStartNs;

    ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
    LANE_ORDER.forEach((lane, idx) => {
      const y = 20 + idx * laneH;
      ctx.fillStyle = idx % 2 === 0 ? rowEven : rowOdd;
      ctx.fillRect(0, y, w, laneH - 2);
      ctx.fillStyle = textCol;
      ctx.fillText(LANE_LABELS[lane], 8, y + laneH * 0.62);
    });

    ctx.fillStyle = mutedCol;
    for (let tick = 0; tick <= 5; tick += 1) {
      const frac = tick / 5;
      const x = labelW + frac * plotW;
      const ms = (winStartNs + frac * winDurNs) / 1e6;
      ctx.fillText(`${ms.toFixed(2)} ms`, Math.min(w - 64, Math.max(labelW, x - 20)), 13);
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
      ctx.fillStyle = laneColors[sp.lane] || '#38bdf8';
      ctx.fillRect(x0, y, bw, bh);
      boxes.push({ x: x0, y, w: bw, h: bh, sp });
    }
    dState.waterfallBoxes = boxes;
  }

  function drawLayerHeatmap() {
    const cv = $('dash-layer-canvas');
    const tr = dState.currentTraj;
    if (!cv || !tr || !Array.isArray(tr.layers)) return;
    const ctx = cv.getContext('2d');
    const w = cv.width;
    const h = cv.height;
    ctx.clearRect(0, 0, w, h);

    const layers = tr.layers;
    if (layers.length === 0) return;
    const cols = 10;
    const rows = Math.ceil(layers.length / cols);
    const cw = w / cols;
    const ch = h / rows;

    const totals = layers.map(
      (l) =>
        (l.gpu_ns || 0) +
        (l.cpu_phase1a_ns || 0) +
        (l.nvme_wait_ns || 0) +
        (l.cpu_phase1b_ns || 0) +
        (l.sync_stall_ns || 0)
    );
    const maxNs = Math.max(1, ...totals);

    const boxes = [];
    ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
    layers.forEach((lp, idx) => {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = c * cw + 2;
      const y = r * ch + 2;
      const bw = cw - 4;
      const bh = ch - 4;
      const intensity = Math.min(1, totals[idx] / maxNs);
      const coldFrac = lp.nvme_cold_misses > 0 ? Math.min(1, lp.nvme_cold_misses / 12) : 0;
      const red = Math.round(28 + 212 * Math.max(intensity * 0.68, coldFrac));
      const green = Math.round(58 + 135 * (1 - coldFrac) * intensity);
      ctx.fillStyle = `rgb(${red}, ${green}, 68)`;
      ctx.fillRect(x, y, bw, bh);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(`L${String(lp.layer).padStart(2, '0')}`, x + 5, y + 15);
      const ms = (totals[idx] / 1e6).toFixed(1);
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(`${ms}m`, x + 5, y + 30);
      boxes.push({ x, y, w: bw, h: bh, lp, totalNs: totals[idx] });
    });
    dState.layerBoxes = boxes;
  }

  function renderAutopilotAndLineage() {
    const ap = dState.autopilotState;
    if (ap) {
      if ($('dash-autopilot-phase')) {
        $('dash-autopilot-phase').textContent = ap.phase || 'IDLE';
      }
      if ($('dash-binary-lineage')) {
        const learnPart = dState.learningStatus?.skillFiles?.length
          ? ` | Consolidated skills: ${dState.learningStatus.skillFiles.length}`
          : '';
        $('dash-binary-lineage').textContent =
          `Promoted binary: ${ap.currentBinary || 'repo default'} | Fallback: ${ap.lastKnownGoodBinary || 'ready'}${learnPart}`;
      }
      if (Array.isArray(ap.recentLogs) && $('dash-autopilot-log')) {
        $('dash-autopilot-log').textContent = ap.recentLogs.join('\n') || 'Idle.';
      }
    }
  }

  function renderExperiments() {
    const tbody = $('dash-exp-table')?.querySelector('tbody');
    if (!tbody) return;
    tbody.replaceChildren();
    if (!dState.experiments.length) {
      const row = el('tr');
      const td = el('td', 'muted', 'No recorded experiments in knowledge/experiments.jsonl yet.');
      td.colSpan = 5;
      row.appendChild(td);
      tbody.appendChild(row);
      return;
    }
    for (const ex of [...dState.experiments].reverse()) {
      const row = el('tr');
      const ok = ex.verdict === 'PROMOTED' || ex.verdict === 'BASELINE';
      const vBadge = el('span', `dash-badge ${ok ? 'ok' : 'err'}`, ex.verdict || '--');
      const vTd = el('td');
      vTd.appendChild(vBadge);
      row.append(
        el('td', 'mono', ex.id || '--'),
        el('td', 'mono', `${ex.category || '--'}${ex.stage ? ` (${ex.stage})` : ''}`),
        el('td', '', ex.hypothesis || ''),
        vTd,
        el('td', '', ex.lesson || '')
      );
      tbody.appendChild(row);
    }
  }

  function renderModelWatch() {
    const mw = dState.modelWatch || { candidates: [] };
    if ($('dash-scout-last-scan')) {
      $('dash-scout-last-scan').textContent = mw.lastScanTimestamp
        ? `Last scan: ${mw.lastScanTimestamp}`
        : 'Not scanned yet';
    }
    const grid = $('dash-model-cards');
    if (!grid) return;
    grid.replaceChildren();
    if (!mw.candidates || mw.candidates.length === 0) {
      grid.appendChild(
        el(
          'div',
          'dash-info-box mono',
          'No advisory model candidates cached yet. Click "Scan Watched Orgs Now".'
        )
      );
      return;
    }
    for (const c of mw.candidates) {
      const card = el(
        'div',
        `dash-model-card ${c.userState === 'dismissed' ? 'dismissed' : ''}`
      );
      const top = el('div');
      const title = el('div', 'mono dash-model-title');
      if (typeof c.url === 'string' && c.url.startsWith('https://huggingface.co/')) {
        const link = el('a', 'mono dash-ext-link', c.modelId);
        link.href = c.url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        title.appendChild(link);
      } else {
        title.textContent = c.modelId;
      }
      top.append(
        title,
        el(
          'div',
          'dash-sub-meta',
          `Fit Score: ${c.recommendationScore}/100 · Likes: ${c.likes} · Downloads: ${c.downloads}`
        ),
        el('div', 'dash-info-box', c.rationale || '')
      );
      const actions = el('div', 'dash-action-bar');
      const bBook = el(
        'button',
        'btn-subtle btn-xs',
        c.userState === 'bookmarked' ? 'Bookmarked ★' : 'Bookmark'
      );
      bBook.disabled = !dState.controlPlaneOnline;
      bBook.onclick = async () => {
        try {
          dState.modelWatch = await apiJson('/v1/control/model-watch/status', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ modelId: c.modelId, userState: 'bookmarked' }),
          });
          renderModelWatch();
        } catch (err) {
          notify(err.message, 'error');
        }
      };
      const bDis = el('button', 'btn-subtle btn-xs', 'Dismiss');
      bDis.disabled = !dState.controlPlaneOnline;
      bDis.onclick = async () => {
        try {
          dState.modelWatch = await apiJson('/v1/control/model-watch/status', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ modelId: c.modelId, userState: 'dismissed' }),
          });
          renderModelWatch();
        } catch (err) {
          notify(err.message, 'error');
        }
      };
      actions.append(bBook, bDis);
      card.append(top, actions);
      grid.appendChild(card);
    }
  }

  function closeStreams() {
    if (dState.telemetryEs) {
      dState.telemetryEs.close();
      dState.telemetryEs = null;
    }
    if (dState.controlEs) {
      dState.controlEs.close();
      dState.controlEs = null;
    }
  }

  function connectStreams() {
    if (!dState.authenticated) return;
    if (!dState.telemetryEs) {
      const es = new EventSource('/v1/telemetry/stream');
      es.addEventListener('hw_sample', (e) => {
        try {
          const hw = JSON.parse(e.data);
          dState.hwHistory.push(hw);
          if (dState.hwHistory.length > 240) dState.hwHistory.shift();
          if (dState.visible) renderHwSample(hw);
        } catch {
          // ignore malformed frame
        }
      });
      es.addEventListener('engine_event', (e) => {
        try {
          const ev = JSON.parse(e.data);
          pushEventLine(ev.kind || 'engine', JSON.stringify(ev.detail ?? ev));
        } catch {
          // ignore
        }
      });
      es.addEventListener('trajectory_complete', (e) => {
        try {
          const sum = JSON.parse(e.data);
          dState.trajectories.unshift(sum);
          populateTrajectorySelectors();
          pushEventLine(
            'trajectory',
            `${sum.id} · ${(sum.decode_tok_s || 0).toFixed(2)} tok/s · crit=${sum.critical_lane}`
          );
          if (!dState.currentTraj) loadSelectedTrajectory();
        } catch {
          // ignore
        }
      });
      dState.telemetryEs = es;
    }

    if (dState.controlPlaneOnline && !dState.controlEs) {
      const ces = new EventSource('/v1/control/stream');
      ces.addEventListener('control_plane_status', (e) => {
        try {
          const st = JSON.parse(e.data);
          dState.controlPlaneOnline = Boolean(st.online);
          renderControlPlaneStatus();
        } catch {
          // ignore
        }
      });
      ces.addEventListener('autopilot_event', (e) => {
        try {
          const ev = JSON.parse(e.data);
          if (ev.phase && $('dash-autopilot-phase')) {
            $('dash-autopilot-phase').textContent = ev.phase;
          }
          if (ev.iterationLabel && $('dash-autopilot-iter-lbl')) {
            $('dash-autopilot-iter-lbl').textContent = ev.iterationLabel;
          }
          if (ev.message) {
            const box = $('dash-autopilot-log');
            if (box) {
              box.textContent = `${box.textContent}\n${ev.message}`.slice(-24000);
              box.scrollTop = box.scrollHeight;
            }
            pushEventLine('autopilot', ev.message);
          }
          if (ev.experimentsUpdated) {
            apiJson('/v1/control/bootstrap')
              .then((b) => {
                dState.experiments = b.experiments || [];
                renderExperiments();
              })
              .catch(() => {});
          }
        } catch {
          // ignore
        }
      });
      dState.controlEs = ces;
    }
  }

  async function refreshBootstrap() {
    if (!dState.authenticated) return;
    try {
      const data = await apiJson('/v1/control/bootstrap');
      dState.controlPlaneOnline = Boolean(data.controlPlaneOnline);
      dState.airigOnline = Boolean(data.airigOnline ?? true);
      dState.airigMode = data.airigMode || 'online';
      if (data.status) dState.status = data.status;
      if (Array.isArray(data.hwSamples) && data.hwSamples.length > 0) {
        dState.hwHistory = data.hwSamples;
      }
      if (Array.isArray(data.trajectories)) {
        dState.trajectories = data.trajectories;
      }
      dState.experiments = Array.isArray(data.experiments) ? data.experiments : [];
      dState.modelWatch = data.modelWatch || { candidates: [] };
      dState.workloadShapes = data.workloadShapes || dState.workloadShapes;
      dState.learningStatus = data.learningStatus || dState.learningStatus;
      dState.autopilotState = data.autopilotState || null;

      if (data.goals) {
        if ($('dash-goal-profile')) $('dash-goal-profile').value = data.goals.activeProfile;
        if ($('dash-goal-promo')) $('dash-goal-promo').value = data.goals.promotion?.mode || 'auto_promote';
        if ($('dash-goal-win-start')) $('dash-goal-win-start').value = data.goals.schedule?.windowStartLocal || '01:00';
        if ($('dash-goal-win-cutoff')) $('dash-goal-win-cutoff').value = data.goals.schedule?.windowCutoffLocal || '05:30';
        if ($('dash-goal-sched-enabled')) {
          $('dash-goal-sched-enabled').value = String(Boolean(data.goals.schedule?.enabled));
        }
      }

      // Also pull fresh direct engine telemetry & recent events from :8091 if hwHistory was empty
      if (dState.hwHistory.length === 0) {
        const rec = await apiJson('/v1/telemetry/recent?hw_limit=120').catch(() => null);
        if (rec && Array.isArray(rec.hw_samples)) {
          dState.hwHistory = rec.hw_samples;
        }
      }

      renderStatus();
      if (dState.hwHistory.length > 0) {
        renderHwSample(dState.hwHistory[dState.hwHistory.length - 1]);
      }
      renderWorkloadShapes();
      populateTrajectorySelectors();
      if (dState.trajectories.length > 0 && !dState.currentTraj) {
        await loadSelectedTrajectory();
      }
      renderAutopilotAndLineage();
      renderExperiments();
      renderModelWatch();
      connectStreams();
    } catch (err) {
      notify(`Dashboard hydration failed: ${err.message}`, 'error');
    }
  }

  function wireControlsOnce() {
    if (dState.initialized) return;
    dState.initialized = true;

    document.querySelectorAll('[data-dash-tab]').forEach((btn) => {
      btn.addEventListener('click', () => setActiveSubTab(btn.dataset.dashTab));
    });

    $('dash-trace-level')?.addEventListener('change', async (e) => {
      try {
        const res = await apiJson('/v1/trace/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ level: e.target.value }),
        });
        notify(`Trace level set to ${res.level}`, 'ok');
      } catch (err) {
        notify(`Trace update failed: ${err.message}`, 'error');
      }
    });

    $('dash-traj-select')?.addEventListener('change', loadSelectedTrajectory);
    $('dash-traj-diff-base')?.addEventListener('change', updateDiffIfSelected);
    $('dash-btn-refresh-traj')?.addEventListener('click', async () => {
      try {
        const [trRes, wsRes] = await Promise.all([
          apiJson('/v1/trajectories'),
          apiJson('/v1/workload/shapes').catch(() => null),
        ]);
        dState.trajectories = trRes.trajectories || [];
        if (wsRes) {
          dState.workloadShapes = wsRes;
          renderWorkloadShapes();
        }
        populateTrajectorySelectors();
        await loadSelectedTrajectory();
        notify('Refreshed trajectories', 'ok');
      } catch (err) {
        notify(err.message, 'error');
      }
    });

    $('dash-btn-perfetto')?.addEventListener('click', async () => {
      const id = $('dash-traj-select')?.value;
      if (!id) return;
      try {
        const pf = await apiJson(`/v1/trajectories/${encodeURIComponent(id)}/perfetto`);
        const blob = new Blob([JSON.stringify(pf, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${id}.perfetto.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        notify(`Exported ${id}.perfetto.json`, 'ok');
      } catch (err) {
        notify(`Perfetto export failed: ${err.message}`, 'error');
      }
    });

    // Waterfall zoom, drag-to-pan, double-click reset & hover attribution
    const wf = $('dash-waterfall-canvas');
    if (wf) {
      wf.addEventListener(
        'wheel',
        (e) => {
          e.preventDefault();
          const rect = wf.getBoundingClientRect();
          const labelFrac = 132 / wf.width;
          const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          const plotFrac = Math.max(0, Math.min(1, (relX - labelFrac) / (1 - labelFrac)));
          const curSpan = dState.zoom.endFrac - dState.zoom.startFrac;
          const anchor = dState.zoom.startFrac + plotFrac * curSpan;
          const factor = e.deltaY < 0 ? 0.78 : 1.28;
          const nextSpan = Math.min(1, Math.max(0.002, curSpan * factor));
          let nextStart = anchor - plotFrac * nextSpan;
          let nextEnd = nextStart + nextSpan;
          if (nextStart < 0) {
            nextEnd -= nextStart;
            nextStart = 0;
          }
          if (nextEnd > 1) {
            nextStart = Math.max(0, nextStart - (nextEnd - 1));
            nextEnd = 1;
          }
          dState.zoom.startFrac = nextStart;
          dState.zoom.endFrac = nextEnd;
          drawWaterfall();
        },
        { passive: false }
      );

      wf.addEventListener('mousedown', (e) => {
        dState.zoom.dragging = true;
        dState.zoom.dragStartX = e.clientX;
        dState.zoom.dragStartFrac = dState.zoom.startFrac;
      });
      window.addEventListener('mouseup', () => {
        dState.zoom.dragging = false;
      });
      wf.addEventListener('dblclick', () => {
        dState.zoom.startFrac = 0;
        dState.zoom.endFrac = 1;
        drawWaterfall();
      });
      wf.addEventListener('mousemove', (e) => {
        const rect = wf.getBoundingClientRect();
        if (dState.zoom.dragging) {
          const span = dState.zoom.endFrac - dState.zoom.startFrac;
          if (span < 0.999) {
            const dxFrac = ((e.clientX - dState.zoom.dragStartX) / Math.max(1, rect.width - 132)) * span;
            const nextStart = Math.max(0, Math.min(1 - span, dState.zoom.dragStartFrac - dxFrac));
            dState.zoom.startFrac = nextStart;
            dState.zoom.endFrac = nextStart + span;
            drawWaterfall();
          }
          return;
        }
        const sx = ((e.clientX - rect.left) / rect.width) * wf.width;
        const sy = ((e.clientY - rect.top) / rect.height) * wf.height;
        const hit = dState.waterfallBoxes.find(
          (b) => sx >= b.x && sx <= b.x + b.w && sy >= b.y && sy <= b.y + b.h
        );
        if (hit && $('dash-waterfall-hover')) {
          const durUs = (((hit.sp.end_ns || 0) - (hit.sp.start_ns || 0)) / 1000).toFixed(1);
          $('dash-waterfall-hover').textContent =
            `${hit.sp.lane} :: ${hit.sp.phase} | dur=${durUs} µs` +
            (hit.sp.layer !== undefined ? ` | L${hit.sp.layer}` : '') +
            (hit.sp.step !== undefined ? ` | step=${hit.sp.step}` : '') +
            (hit.sp.bytes ? ` | ${(hit.sp.bytes / 1024).toFixed(1)} KiB` : '');
        }
      });
    }

    // 40-Layer Heatmap hover/click attribution
    const lc = $('dash-layer-canvas');
    if (lc) {
      const inspectLayer = (e) => {
        const rect = lc.getBoundingClientRect();
        const sx = ((e.clientX - rect.left) / rect.width) * lc.width;
        const sy = ((e.clientY - rect.top) / rect.height) * lc.height;
        const hit = dState.layerBoxes.find(
          (b) => sx >= b.x && sx <= b.x + b.w && sy >= b.y && sy <= b.y + b.h
        );
        if (hit && $('dash-layer-detail-lbl')) {
          const lp = hit.lp;
          const m = (ns) => ((ns || 0) / 1e6).toFixed(2);
          $('dash-layer-detail-lbl').textContent =
            `L${String(lp.layer).padStart(2, '0')}: ${m(hit.totalNs)} ms ` +
            `(GPU ${m(lp.gpu_ns)}m · CPU1a ${m(lp.cpu_phase1a_ns)}m · NVMe ${m(lp.nvme_wait_ns)}m · ` +
            `CPU1b ${m(lp.cpu_phase1b_ns)}m · Stall ${m(lp.sync_stall_ns)}m · Cold: ${lp.nvme_cold_misses ?? 0})`;
        }
      };
      lc.addEventListener('mousemove', inspectLayer);
      lc.addEventListener('click', inspectLayer);
    }

    $('dash-btn-pause-events')?.addEventListener('click', () => {
      dState.eventsPaused = !dState.eventsPaused;
      const btn = $('dash-btn-pause-events');
      if (btn) btn.textContent = dState.eventsPaused ? 'Resume Stream' : 'Pause Stream';
    });
    $('dash-btn-clear-events')?.addEventListener('click', () => {
      $('dash-event-feed')?.replaceChildren();
    });

    $('dash-btn-save-goals')?.addEventListener('click', async () => {
      try {
        const updated = await apiJson('/v1/control/goals', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            activeProfile: $('dash-goal-profile')?.value,
            promotion: { mode: $('dash-goal-promo')?.value },
            schedule: {
              enabled: $('dash-goal-sched-enabled')?.value === 'true',
              windowStartLocal: $('dash-goal-win-start')?.value,
              windowCutoffLocal: $('dash-goal-win-cutoff')?.value,
            },
          }),
        });
        pushEventLine('goals', `Updated activeProfile=${updated.activeProfile}, mode=${updated.promotion?.mode}`);
        notify('Saved Autopilot goal contract', 'ok');
      } catch (err) {
        notify(`Save failed: ${err.message}`, 'error');
      }
    });

    $('dash-btn-run-once')?.addEventListener('click', async () => {
      try {
        await apiJson('/v1/control/autopilot/trigger', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mockGpu: false }),
        });
        notify('Triggered 1 live Autopilot iteration', 'ok');
      } catch (err) {
        notify(err.message, 'error');
      }
    });

    $('dash-btn-run-mock')?.addEventListener('click', async () => {
      try {
        await apiJson('/v1/control/autopilot/trigger', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mockGpu: true }),
        });
        notify('Triggered zero-GPU mock gauntlet', 'ok');
      } catch (err) {
        notify(err.message, 'error');
      }
    });

    $('dash-btn-consolidate-skills')?.addEventListener('click', async () => {
      const btn = $('dash-btn-consolidate-skills');
      if (btn) btn.disabled = true;
      try {
        notify('Consolidating Pi sessions & git history into learned skills…', 'info');
        const out = await apiJson('/v1/control/learning/consolidate', { method: 'POST' });
        const count = out?.report?.skills_written?.length ?? out?.report?.repos_updated ?? 'ok';
        pushEventLine('learning', `Consolidated learned skills (${JSON.stringify(count)})`);
        notify('Learned skills consolidated cleanly', 'ok');
      } catch (err) {
        notify(`Consolidation failed: ${err.message}`, 'error');
      } finally {
        renderControlPlaneStatus();
      }
    });

    $('dash-btn-abort-loop')?.addEventListener('click', async () => {
      try {
        await apiJson('/v1/control/autopilot/abort', { method: 'POST' });
        notify('Sent abort signal to active Autopilot run', 'info');
      } catch (err) {
        notify(err.message, 'error');
      }
    });

    $('dash-btn-rollback-prod')?.addEventListener('click', async () => {
      if (!confirm('Roll back live airig-serve binary to last_known_good?')) return;
      try {
        const res = await apiJson('/v1/control/autopilot/rollback', { method: 'POST' });
        if ($('dash-binary-lineage')) {
          $('dash-binary-lineage').textContent = `Rollback status: ${JSON.stringify(res)}`;
        }
        notify('Rolled back to last_known_good', 'ok');
      } catch (err) {
        notify(`Rollback failed: ${err.message}`, 'error');
      }
    });

    $('dash-btn-scan-models')?.addEventListener('click', async () => {
      if ($('dash-scout-last-scan')) {
        $('dash-scout-last-scan').textContent = 'Scanning HuggingFace watched orgs…';
      }
      try {
        dState.modelWatch = await apiJson('/v1/control/model-watch/scan', { method: 'POST' });
        renderModelWatch();
        notify(`Scanned ${dState.modelWatch?.candidates?.length ?? 0} model candidate(s)`, 'ok');
      } catch (err) {
        notify(`Model scan failed: ${err.message}`, 'error');
        renderModelWatch();
      }
    });
  }

  function redrawCanvases() {
    if (!dState.visible) return;
    renderStatus();
    if (dState.hwHistory.length > 0) {
      renderHwSample(dState.hwHistory[dState.hwHistory.length - 1]);
    }
    if (dState.activeTab === 'overview') drawSparkline();
    if (dState.activeTab === 'trajectories') {
      drawWaterfall();
      drawLayerHeatmap();
    }
  }

  return {
    init() {
      wireControlsOnce();
    },
    setAuthenticated(authed) {
      dState.authenticated = Boolean(authed);
      if (!dState.authenticated) {
        closeStreams();
      } else if (dState.visible) {
        refreshBootstrap();
      }
    },
    setVisible(visible, subTab = null) {
      wireControlsOnce();
      dState.visible = Boolean(visible);
      if (subTab) setActiveSubTab(subTab, false);
      if (dState.visible && dState.authenticated) {
        refreshBootstrap();
        requestAnimationFrame(() => redrawCanvases());
      }
    },
    setSubTab(subTab) {
      wireControlsOnce();
      setActiveSubTab(subTab, true);
    },
    getActiveSubTab() {
      return dState.activeTab;
    },
    syncEngineStatus(status, online) {
      dState.airigOnline = Boolean(online);
      dState.airigMode = online ? 'online' : 'offline';
      if (status) dState.status = status;
      if (dState.visible) renderStatus();
    },
    redrawCanvases,
  };
}
