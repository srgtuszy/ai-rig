import { escapeHtml, renderMarkdown } from './markdown.js?v=__AIRIG_UI_VERSION__';
import { createDashboardController } from './dashboard.js?v=__AIRIG_UI_VERSION__';
import { cleanMarkdownForSpeech, createLiveController } from './live.js?v=__AIRIG_UI_VERSION__';

const BOOT_UI_VERSION =
  document.getElementById('meta-ui-version')?.getAttribute('content') || '__AIRIG_UI_VERSION__';

const LS_CONVS_KEY = 'airig_chat_convs_v1';
const LS_PREFS_KEY = 'airig_chat_prefs_v1';

const DEFAULT_SYSTEM_PROMPT =
  'You are a helpful, accurate, and concise AI assistant running locally on AI-Rig. Always respond in the same language as the user\'s message (default: English).';

const DEFAULT_SETTINGS = {
  temperature: 0.6,
  max_tokens: 4096,
  top_p: 0.95,
  top_k: 20,
  min_p: 0.0,
  presence_penalty: 0.0,
  frequency_penalty: 0.0,
  repetition_penalty: 1.0,
  enable_thinking: true,
  reasoning_effort: 'medium',
  thinking_budget_tokens: 0,
  spec_k: '',
  stateful_kv: true,
  stream: true,
  auto_collapse_think: false,
  response_format: 'text',
  json_schema: '',
  tools_json: '',
};

const PRESETS = {
  balanced: {
    temperature: 0.6,
    max_tokens: 4096,
    top_p: 0.95,
    top_k: 20,
    min_p: 0.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    repetition_penalty: 1.0,
    enable_thinking: true,
    reasoning_effort: 'high',
    thinking_budget_tokens: 0,
  },
  coding: {
    temperature: 0.0,
    max_tokens: 4096,
    top_p: 0.95,
    top_k: 20,
    min_p: 0.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    repetition_penalty: 1.0,
    enable_thinking: true,
    reasoning_effort: 'medium',
    thinking_budget_tokens: 0,
  },
  creative: {
    temperature: 0.95,
    max_tokens: 3072,
    top_p: 0.95,
    top_k: 50,
    min_p: 0.05,
    presence_penalty: 0.3,
    frequency_penalty: 0.15,
    repetition_penalty: 1.05,
    enable_thinking: true,
    reasoning_effort: 'low',
    thinking_budget_tokens: 0,
  },
  fast: {
    temperature: 0.2,
    max_tokens: 1024,
    top_p: 0.9,
    top_k: 20,
    min_p: 0.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    repetition_penalty: 1.0,
    enable_thinking: false,
    reasoning_effort: 'off',
    thinking_budget_tokens: 0,
  },
};

const SYSTEM_TEMPLATES = {
  default: DEFAULT_SYSTEM_PROMPT,
  ste100: 'Write in ASD-STE100 Simplified Technical English: use active voice, simple tense, short sentences (<=20-25 words), one meaning per word, explicit subjects and verbs, and lists for 3+ items. Always respond in the same language as the user\'s message (default: English).',
  rust: 'You are a senior Rust and GPU systems engineer. Give precise, idiomatic, warning-free solutions grounded in hardware mechanics and memory safety. Always respond in the same language as the user\'s message.',
  analyst: 'You are a meticulous document and visual analyst. Extract facts accurately, summarize structured tables clearly, and call out any ambiguities. Always respond in the same language as the user\'s message.',
  concise: 'Be direct, concise, and technical. Avoid filler and focus on actionable answers. Always respond in the same language as the user\'s message.',
};

const state = {
  online: false,
  status: null,
  auth: null,
  passkeys: [],
  tools: [],
  toolsSettings: null,
  mcpServers: [],
  mcpConfigPath: '',
  skills: [],
  skillsRoots: [],
  effectiveCwd: '',
  models: [],
  files: [],
  summaries: [],
  activeConv: null,
  stagedAttachments: [],
  streaming: false,
  abortController: null,
  deferredInstallPrompt: null,
  swappingModel: false,
  resetKvNextTurn: false,
  workspaceView: 'chat',
  pendingUiVersion: null,
  reloadingUi: false,
  replayingMsgIndex: null,
  replayAudioEl: null,
  chatFollowBottom: true,
  programmaticScrollUntil: 0,
  lastTouchY: null,
  uiMsgState: new Map(),
  inspectorMsgIndex: null,
  prefs: {
    theme: 'dark',
    sidebarCollapsed: false,
    paramsCollapsed: true,
    defaultSystemPrompt: DEFAULT_SYSTEM_PROMPT,
    defaultSettings: { ...DEFAULT_SETTINGS },
  },
};

const $ = (id) => document.getElementById(id);

function uid(prefix = 'id') {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 16)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

function formatBytes(bytes) {
  const b = Number(bytes) || 0;
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatRelTime(tsMs) {
  const diff = Math.max(0, Date.now() - (Number(tsMs) || 0));
  const sec = Math.floor(diff / 1000);
  if (sec < 45) return 'just now';
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m ago`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h ago`;
  const days = Math.floor(hr / 24);
  if (days < 7) return `${days}d ago`;
  return new Date(tsMs).toLocaleDateString();
}

function isImageFile(mime, filename) {
  const m = String(mime || '').toLowerCase();
  if (m.startsWith('image/')) return true;
  return /\.(png|jpe?g|webp|gif|bmp|tiff?|svg)$/i.test(String(filename || ''));
}

function isPdfFile(mime, filename) {
  const m = String(mime || '').toLowerCase();
  if (m === 'application/pdf') return true;
  return /\.pdf$/i.test(String(filename || ''));
}

function fileBadgeExt(filename, mime) {
  const ext = String(filename || '').split('.').pop();
  if (ext && ext.length <= 5 && ext !== filename) return ext.toUpperCase();
  if (String(mime || '').includes('pdf')) return 'PDF';
  return 'FILE';
}

function toast(message, kind = 'info', durationMs = 3400) {
  const stack = $('toast-stack');
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    el.style.transition = 'opacity 0.2s, transform 0.2s';
    setTimeout(() => el.remove(), 220);
  }, durationMs);
}

// ============================================================
// Preferences, Theme & Responsive Drawers
// ============================================================

const dashboardController = createDashboardController({ toast });
let liveController = null;

function loadPrefs() {
  try {
    const raw = localStorage.getItem(LS_PREFS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      Object.assign(state.prefs, parsed);
      if (typeof state.prefs.defaultSystemPrompt !== 'string') {
        state.prefs.defaultSystemPrompt = DEFAULT_SYSTEM_PROMPT;
      }
      state.prefs.defaultSettings = {
        ...DEFAULT_SETTINGS,
        ...(parsed.defaultSettings || {}),
      };
    }
  } catch {
    // ignore storage errors
  }
  applyTheme(state.prefs.theme || 'dark', false);
  const shell = $('app-shell');
  if (state.prefs.sidebarCollapsed) shell.classList.add('sidebar-collapsed');
  if (state.prefs.paramsCollapsed) shell.classList.add('params-collapsed');
}

function savePrefs() {
  try {
    localStorage.setItem(LS_PREFS_KEY, JSON.stringify(state.prefs));
  } catch {
    // ignore
  }
}

function applyTheme(theme, persist = true) {
  const resolved = theme === 'light' ? 'light' : 'dark';
  state.prefs.theme = resolved;
  document.documentElement.setAttribute('data-theme', resolved);
  const meta = $('meta-theme-color');
  if (meta) meta.setAttribute('content', resolved === 'light' ? '#f6f8fb' : '#090c12');
  $('icon-sun').classList.toggle('hidden', resolved !== 'dark');
  $('icon-moon').classList.toggle('hidden', resolved !== 'light');
  if (persist) savePrefs();
  dashboardController.redrawCanvases();
}

function setWorkspaceView(view, subTab = null, updateHistory = true) {
  const isDash = view === 'dashboard';
  state.workspaceView = isDash ? 'dashboard' : 'chat';
  $('chat-stage')?.classList.toggle('hidden', isDash);
  $('dashboard-stage')?.classList.toggle('hidden', !isDash);
  for (const id of ['btn-view-chat', 'btn-mview-chat']) {
    $(id)?.classList.toggle('active', !isDash);
    $(id)?.setAttribute('aria-selected', String(!isDash));
  }
  for (const id of ['btn-view-dashboard', 'btn-mview-dashboard']) {
    $(id)?.classList.toggle('active', isDash);
    $(id)?.setAttribute('aria-selected', String(isDash));
  }
  $('btn-sidebar-dashboard')?.classList.toggle('active', isDash);
  dashboardController.setVisible(isDash, subTab);
  if (isMobileWidth()) closeAllOverlays();
  if (updateHistory) {
    const activeSub = dashboardController.getActiveSubTab();
    const targetUrl = isDash
      ? activeSub && activeSub !== 'overview'
        ? `/dashboard#${activeSub}`
        : '/dashboard'
      : '/';
    if (`${location.pathname}${location.hash}` !== targetUrl && !location.search.includes('invite=')) {
      history.replaceState({}, '', targetUrl);
    }
  }
}

function resolveInitialWorkspaceRoute() {
  const p = location.pathname.toLowerCase();
  const qView = new URLSearchParams(location.search).get('view');
  const rawHash = (location.hash || '').replace(/^#/, '').toLowerCase();
  if (p.startsWith('/dashboard') || qView === 'dashboard' || rawHash.startsWith('dashboard')) {
    const sub = rawHash.startsWith('dashboard:')
      ? rawHash.split(':')[1]
      : rawHash && rawHash !== 'dashboard'
        ? rawHash
        : null;
    return { view: 'dashboard', subTab: sub };
  }
  return { view: 'chat', subTab: null };
}

function isMobileWidth() {
  return window.innerWidth <= 860;
}
function isTabletWidth() {
  return window.innerWidth <= 1160;
}

function updateBackdrop() {
  const shell = $('app-shell');
  const open =
    shell.classList.contains('sidebar-open-mobile') ||
    shell.classList.contains('params-open-mobile');
  $('drawer-backdrop').classList.toggle('hidden', !open);
}

function closeAllOverlays() {
  const shell = $('app-shell');
  shell.classList.remove('sidebar-open-mobile', 'params-open-mobile');
  $('model-popover').classList.add('hidden');
  $('hw-popover').classList.add('hidden');
  $('btn-model-menu').setAttribute('aria-expanded', 'false');
  updateBackdrop();
}

function toggleSidebar() {
  const shell = $('app-shell');
  if (isMobileWidth()) {
    shell.classList.remove('params-open-mobile');
    shell.classList.toggle('sidebar-open-mobile');
    updateBackdrop();
  } else {
    shell.classList.toggle('sidebar-collapsed');
    state.prefs.sidebarCollapsed = shell.classList.contains('sidebar-collapsed');
    savePrefs();
  }
}

function toggleParamsDrawer(forceOpen = null) {
  const shell = $('app-shell');
  if (isTabletWidth()) {
    shell.classList.remove('sidebar-open-mobile');
    if (forceOpen === true) shell.classList.add('params-open-mobile');
    else if (forceOpen === false) shell.classList.remove('params-open-mobile');
    else shell.classList.toggle('params-open-mobile');
    updateBackdrop();
  } else {
    if (forceOpen === true) shell.classList.remove('params-collapsed');
    else if (forceOpen === false) shell.classList.add('params-collapsed');
    else shell.classList.toggle('params-collapsed');
    state.prefs.paramsCollapsed = shell.classList.contains('params-collapsed');
    savePrefs();
  }
}

// ============================================================
// Local Cache + Server Sync for Conversations
// ============================================================

function readLocalConvCache() {
  try {
    return JSON.parse(localStorage.getItem(LS_CONVS_KEY) || '{}');
  } catch {
    return {};
  }
}

function writeLocalConvCache(map) {
  try {
    // Keep at most 120 recent conversations in localStorage to stay well below quota.
    const entries = Object.values(map).sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
    const trimmed = {};
    for (const c of entries.slice(0, 120)) {
      trimmed[c.id] = c;
    }
    localStorage.setItem(LS_CONVS_KEY, JSON.stringify(trimmed));
  } catch {
    // ignore quota errors
  }
}

function activeConversationCwd(conv = state.activeConv) {
  const c = (conv?.cwd || '').trim();
  if (c) return c;
  const d = (state.toolsSettings?.default_cwd || '').trim();
  if (d) return d;
  return (state.effectiveCwd || state.toolsSettings?.effective_cwd || '').trim();
}

function makeFreshConversation(modelId = null) {
  const id = uid('conv');
  const now = Date.now();
  return {
    id,
    title: 'New Conversation',
    model: modelId || state.status?.model || null,
    cwd: (state.toolsSettings?.default_cwd || '').trim() || undefined,
    loaded_mcp_tools: [],
    session_id: `chat-${id}`,
    pinned: false,
    created_at: now,
    updated_at: now,
    system_prompt:
      typeof state.prefs.defaultSystemPrompt === 'string'
        ? state.prefs.defaultSystemPrompt
        : DEFAULT_SYSTEM_PROMPT,
    settings: { ...DEFAULT_SETTINGS, ...(state.prefs.defaultSettings || {}) },
    messages: [],
  };
}

function summarizeConversation(conv) {
  let preview = '';
  for (let i = (conv.messages || []).length - 1; i >= 0; i -= 1) {
    const m = conv.messages[i];
    if (m.content && m.content.trim()) {
      preview = m.content.trim().replace(/\s+/g, ' ').slice(0, 140);
      break;
    }
    if (m.attachments && m.attachments.length) {
      preview = `[Attachment: ${m.attachments.map((a) => a.filename).join(', ')}]`;
      break;
    }
  }
  return {
    id: conv.id,
    title: conv.title || 'New Conversation',
    model: conv.model || null,
    session_id: conv.session_id || `chat-${conv.id}`,
    pinned: Boolean(conv.pinned),
    created_at: conv.created_at || Date.now(),
    updated_at: conv.updated_at || Date.now(),
    message_count: (conv.messages || []).length,
    preview,
  };
}

async function fetchConversationList() {
  try {
    const res = await fetch('/v1/conversations');
    if (res.ok) {
      const json = await res.json();
      state.summaries = Array.isArray(json.data) ? json.data : [];
      renderConversationList();
      return;
    }
  } catch {
    // fallback to localStorage cache
  }
  const cache = readLocalConvCache();
  state.summaries = Object.values(cache)
    .map(summarizeConversation)
    .sort((a, b) => Number(b.pinned) - Number(a.pinned) || b.updated_at - a.updated_at);
  renderConversationList();
}

async function loadConversationById(id) {
  let conv = null;
  try {
    const res = await fetch(`/v1/conversations/${encodeURIComponent(id)}`);
    if (res.ok) conv = await res.json();
  } catch {
    // offline fallback
  }
  if (!conv) {
    const cache = readLocalConvCache();
    conv = cache[id] || null;
  }
  if (!conv) {
    toast('Conversation not found', 'error');
    return;
  }
  conv.settings = { ...DEFAULT_SETTINGS, ...(conv.settings || {}) };
  conv.messages = Array.isArray(conv.messages) ? conv.messages : [];
  healConversationMessages(conv);
  state.activeConv = conv;
  state.resetKvNextTurn = false;
  if (state.workspaceView !== 'chat') setWorkspaceView('chat');
  syncParamsUiFromConv();
  fetchTools();
  renderChatView();
  renderConversationList();
  if (isMobileWidth()) closeAllOverlays();
  if (conv.turn_active && !state.streaming) {
    delete conv.turn_active;
    attachToRunningServerTurn(conv);
  }
}

async function saveConversation(conv, opts = {}) {
  if (!conv) return;
  conv.updated_at = Date.now();
  const cache = readLocalConvCache();
  cache[conv.id] = conv;
  writeLocalConvCache(cache);

  // Optimistically update summary list
  const sum = summarizeConversation(conv);
  const idx = state.summaries.findIndex((s) => s.id === conv.id);
  if (idx >= 0) state.summaries[idx] = sum;
  else state.summaries.unshift(sum);
  state.summaries.sort(
    (a, b) => Number(b.pinned) - Number(a.pinned) || b.updated_at - a.updated_at
  );
  renderConversationList();

  try {
    const qs = opts.allowTruncate ? '?truncate=true' : '';
    const res = await fetch(`/v1/conversations/${encodeURIComponent(conv.id)}${qs}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(conv),
    });
    if (res.ok && !opts.allowTruncate) {
      const saved = await res.json().catch(() => null);
      if (
        saved &&
        Array.isArray(saved.messages) &&
        saved.messages.length > (conv.messages || []).length
      ) {
        conv.messages = saved.messages;
        healConversationMessages(conv);
        const latestCache = readLocalConvCache();
        latestCache[conv.id] = conv;
        writeLocalConvCache(latestCache);
        if (state.activeConv === conv && !state.streaming) {
          renderChatView(false);
        }
      }
    }
  } catch {
    // cached locally; will remain available offline
  }
}

async function deleteConversation(id) {
  const cache = readLocalConvCache();
  delete cache[id];
  writeLocalConvCache(cache);
  state.summaries = state.summaries.filter((s) => s.id !== id);

  try {
    await fetch(`/v1/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' });
  } catch {
    // ignore offline delete error
  }

  if (state.activeConv && state.activeConv.id === id) {
    startNewChat();
  } else {
    renderConversationList();
  }
  toast('Conversation deleted', 'info', 2200);
}

function startNewChat() {
  if (state.streaming) stopGeneration();
  if (state.workspaceView !== 'chat') setWorkspaceView('chat');
  state.activeConv = makeFreshConversation(state.status?.model || null);
  state.stagedAttachments = [];
  state.resetKvNextTurn = false;
  syncParamsUiFromConv();
  renderAttachmentsTray();
  renderChatView();
  renderConversationList();
  $('chat-input').focus();
  if (isMobileWidth()) closeAllOverlays();
}

// ============================================================
// Server Status, Telemetry & Model Selection / Hot-Swap
// ============================================================

function isSafeToAutoReloadNow() {
  if (state.streaming || state.swappingModel) return false;
  if (liveController && liveController.isActive()) return false;
  const draft = $('chat-input')?.value?.trim() || '';
  if (draft.length > 0) return false;
  if (state.stagedAttachments.some((a) => a.uploading)) return false;
  return true;
}

async function performCleanUiReload(targetVersion = 'next') {
  if (state.reloadingUi) return;
  try {
    const guardKey = 'airig_reloaded_ui_ver';
    if (targetVersion && sessionStorage.getItem(guardKey) === targetVersion) {
      return;
    }
    if (targetVersion) sessionStorage.setItem(guardKey, targetVersion);
  } catch {
    // ignore sessionStorage restrictions
  }
  state.reloadingUi = true;
  try {
    if ('serviceWorker' in navigator) {
      const reg = await navigator.serviceWorker.getRegistration('/');
      if (reg) await reg.update().catch(() => {});
    }
    if ('caches' in window) {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((k) => k !== `airig-studio-shell-${targetVersion}`)
          .map((k) => caches.delete(k))
      );
    }
  } catch {
    // ignore cache cleanup errors
  }
  location.reload();
}

function observeServerUiVersion(serverUiVersion) {
  if (
    !serverUiVersion ||
    !BOOT_UI_VERSION ||
    BOOT_UI_VERSION === '__AIRIG_UI_VERSION__' ||
    serverUiVersion === BOOT_UI_VERSION
  ) {
    return;
  }
  state.pendingUiVersion = serverUiVersion;
  if (isSafeToAutoReloadNow()) {
    performCleanUiReload(serverUiVersion);
    return;
  }
  const banner = $('status-banner');
  if (banner && !banner.dataset.uiUpdateBound) {
    banner.textContent = 'New AI-Rig Studio update deployed — click to reload now (or auto-reloads when idle).';
    banner.className = 'status-banner';
    banner.style.cursor = 'pointer';
    banner.dataset.uiUpdateBound = '1';
    banner.onclick = () => performCleanUiReload(state.pendingUiVersion || serverUiVersion);
  }
}

async function pollStatus() {
  if (state.auth && state.auth.enabled && !state.auth.authenticated) {
    await refreshAuthStatus();
    return;
  }
  try {
    const res = await fetch('/v1/status', { cache: 'no-store' });
    if (res.status === 401) {
      await refreshAuthStatus();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.online = true;
    state.status = data;
    state.models = Array.isArray(data.available_models) ? data.available_models : [];
    state.swappingModel = Boolean(data.swapping_to);
    observeServerUiVersion(data.ui_version);
    if (state.pendingUiVersion && isSafeToAutoReloadNow()) {
      performCleanUiReload(state.pendingUiVersion);
      return;
    }
  } catch {
    state.online = false;
  }
  dashboardController.syncEngineStatus(state.status, state.online);
  liveController?.syncStatus();
  renderStatusUi();
}

function renderStatusUi() {
  const dot = $('conn-dot');
  const lbl = $('conn-label');
  const banner = $('status-banner');
  const mDot = $('model-status-dot');
  const mName = $('active-model-name');
  const mMeta = $('active-model-meta');

  if (!state.online || !state.status) {
    dot.className = 'status-dot err';
    lbl.textContent = 'Offline · Cached Mode';
    mDot.className = 'model-dot swapping';
    mName.textContent = state.activeConv?.model || 'Disconnected';
    mMeta.textContent = 'Waiting for local airig-serve…';
    banner.textContent = 'Cannot reach local AI-Rig server. Cached conversations remain readable offline.';
    banner.className = 'status-banner error';
    return;
  }

  const s = state.status;
  dot.className = 'status-dot ok';
  lbl.textContent = `Connected · ${location.host}`;

  if (s.swapping_to) {
    mDot.className = 'model-dot swapping';
    mName.textContent = `Swapping → ${s.swapping_to}`;
    mMeta.textContent = 'Draining slots & loading weights…';
    banner.textContent = `Hot-swapping GPU model to ${s.swapping_to}…`;
    banner.className = 'status-banner';
  } else {
    mDot.className = 'model-dot';
    mName.textContent = s.model || 'Unknown model';
    const ctxK = s.scheduler?.max_context_tokens
      ? `${Math.round(s.scheduler.max_context_tokens / 1024)}K ctx`
      : '';
    const vis = s.vision?.enabled ? 'Vision' : 'Text';
    const spec = s.speculative?.mtp_enabled ? `Spec K=${s.speculative.default_spec_k}` : 'No Spec';
    mMeta.textContent = [s.arch, ctxK, vis, spec].filter(Boolean).join(' · ');
    if (!state.pendingUiVersion) {
      banner.className = 'status-banner hidden';
    }
  }

  // Hardware pill
  const g = s.gpu || {};
  const usedMb = Math.max(0, (g.total_vram_mb || 0) - (g.free_vram_mb || 0));
  const usedGb = (usedMb / 1024).toFixed(1);
  const totGb = ((g.total_vram_mb || 0) / 1024).toFixed(0);
  $('hw-vram-text').textContent = `VRAM ${usedGb}/${totGb}G`;

  const kvUsed = s.scheduler?.kv_pages_used || 0;
  const kvTot = s.scheduler?.kv_pages_total || 1;
  const kvPct = Math.round((kvUsed / kvTot) * 100);
  $('hw-kv-text').textContent = `KV ${kvPct}%`;
  $('hw-vision-chip').classList.toggle('hidden', !s.vision?.enabled);

  // Hardware popover detail
  $('hw-arch-lbl').textContent = s.arch || '--';
  $('hw-device-name').textContent = g.device || 'AMD RDNA 4';
  const moePct = s.moe?.lookups ? `${(s.moe.hit_rate * 100).toFixed(1)}%` : '--';
  const specPct = s.speculative?.drafts_proposed
    ? `${(s.speculative.accept_rate * 100).toFixed(1)}%`
    : '--';
  $('hw-detail-grid').innerHTML = `
    <div class="hw-kpi"><span class="hw-kpi-lbl">GPU Experts</span><span class="hw-kpi-val">${g.moe_gpu_experts ?? 0} / ${g.moe_total_experts ?? 0}</span></div>
    <div class="hw-kpi"><span class="hw-kpi-lbl">MoE VRAM Hit</span><span class="hw-kpi-val">${moePct}</span></div>
    <div class="hw-kpi"><span class="hw-kpi-lbl">Draft Accept</span><span class="hw-kpi-val">${specPct}</span></div>
    <div class="hw-kpi"><span class="hw-kpi-lbl">KV / Sessions</span><span class="hw-kpi-val">${kvUsed}/${kvTot} · ${s.scheduler?.active_sessions ?? 0}</span></div>
  `;

  const total = Math.max(1, g.total_vram_mb || 1);
  const segs = [
    { v: g.dense_vram_mb || 0, c: '#38bdf8', lbl: 'Dense' },
    { v: g.moe_vram_mb || 0, c: '#6366f1', lbl: 'MoE' },
    { v: g.mtp_vram_mb || 0, c: '#f59e0b', lbl: 'Draft' },
    { v: g.kv_state_vram_mb || 0, c: '#22c55e', lbl: 'KV' },
  ];
  $('hw-vram-summary').textContent = `${usedMb} / ${g.total_vram_mb || 0} MiB (${g.free_vram_mb || 0} free)`;
  $('hw-vram-bar').innerHTML = segs
    .map((x) => `<div class="hw-seg" style="width:${((x.v / total) * 100).toFixed(2)}%;background:${x.c}" title="${x.lbl}: ${x.v} MiB"></div>`)
    .join('');

  // Welcome capabilities pills
  const caps = [];
  if (s.model) caps.push(s.model);
  if (s.scheduler?.max_context_tokens) {
    caps.push(`${Math.round(s.scheduler.max_context_tokens / 1024)}K Context`);
  }
  if (s.vision?.enabled) caps.push(`Vision (${s.vision.projector_type || 'mmproj'})`);
  if (s.audio?.stt_enabled) caps.push(`Live Voice (${s.audio.stt_model || 'Whisper'})`);
  caps.push('PDF · Office · Images');
  if (s.speculative?.mtp_enabled) caps.push(`Speculative K=${s.speculative.default_spec_k}`);
  $('welcome-caps').innerHTML = caps.map((c) => `<span class="cap-pill">${escapeHtml(c)}</span>`).join('');

  renderModelOptions();
}

function renderModelOptions() {
  const box = $('model-options');
  if (!state.models.length) {
    box.innerHTML = `<div class="empty-list-msg">No models reported by server.</div>`;
    return;
  }
  box.innerHTML = state.models
    .map((m) => {
      const loaded = Boolean(m.loaded);
      const aliases = (m.aliases || []).join(', ');
      return `
        <button type="button" class="model-opt ${loaded ? 'loaded' : ''}" data-model-id="${escapeHtml(m.id)}">
          <div>
            <div class="model-opt-id">${escapeHtml(m.id)}</div>
            ${aliases ? `<div class="model-opt-aliases">Aliases: ${escapeHtml(aliases)}</div>` : ''}
          </div>
          <span class="model-badge ${loaded ? 'live' : 'swap'}">${loaded ? 'Loaded' : 'Load'}</span>
        </button>
      `;
    })
    .join('');
}

async function hotSwapModel(modelId) {
  if (state.streaming) {
    toast('Stop active generation before swapping models.', 'error');
    return;
  }
  closeAllOverlays();
  if (state.status?.model === modelId) {
    if (state.activeConv) state.activeConv.model = modelId;
    return;
  }

  state.swappingModel = true;
  const banner = $('status-banner');
  banner.textContent = `Hot-swapping GPU model to ${modelId}… this may take 10–30 seconds.`;
  banner.className = 'status-banner';
  $('model-status-dot').className = 'model-dot swapping';
  $('active-model-name').textContent = `Loading ${modelId}…`;
  toast(`Loading ${modelId}…`, 'info', 4000);

  try {
    const res = await fetch('/v1/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelId }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (state.activeConv) {
      state.activeConv.model = data.loaded_model || modelId;
      state.resetKvNextTurn = true;
      await saveConversation(state.activeConv);
    }
    toast(
      `Loaded ${data.loaded_model} in ${((data.swap_ms || 0) / 1000).toFixed(1)}s`,
      'ok',
      3800
    );
  } catch (err) {
    toast(`Model swap failed: ${err.message}`, 'error', 5000);
  } finally {
    state.swappingModel = false;
    await pollStatus();
  }
}

// ============================================================
// Files Library & Attachment Staging
// ============================================================

async function refreshFileLibrary() {
  try {
    const res = await fetch('/v1/files');
    if (!res.ok) return;
    const json = await res.json();
    state.files = Array.isArray(json.data) ? json.data : [];
    renderFileLibrary();
  } catch {
    // offline
  }
}

function renderFileLibrary() {
  $('file-count-badge').textContent = String(state.files.length);
  const el = $('file-library-list');
  if (!state.files.length) {
    el.innerHTML = `<div class="empty-list-msg">No uploaded files yet.<br/>Attach or drop images, PDFs, Office docs, or code files.</div>`;
    return;
  }
  el.innerHTML = state.files
    .map((f) => {
      const img = isImageFile(f.mime_type, f.filename);
      const url = `/v1/files/${encodeURIComponent(f.id)}/content`;
      return `
        <div class="file-lib-item" data-file-id="${escapeHtml(f.id)}">
          ${
            img
              ? `<img src="${url}" class="file-thumb" data-lightbox-src="${url}" data-lightbox-name="${escapeHtml(f.filename)}" alt="" loading="lazy"/>`
              : `<div class="file-icon-box">${escapeHtml(fileBadgeExt(f.filename, f.mime_type))}</div>`
          }
          <div class="file-lib-info">
            <div class="file-lib-name" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}</div>
            <div class="file-lib-meta">${formatBytes(f.bytes)}</div>
          </div>
          <div class="file-lib-acts">
            <button type="button" class="conv-act-btn" data-attach-stored="${escapeHtml(f.id)}" title="Attach to message">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
            </button>
            <button type="button" class="conv-act-btn danger" data-delete-stored="${escapeHtml(f.id)}" title="Delete from local store">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>
            </button>
          </div>
        </div>
      `;
    })
    .join('');
}

async function uploadAndStageFiles(fileList, attachToComposer = true) {
  const files = Array.from(fileList || []);
  if (!files.length) return;

  for (const file of files) {
    const tempId = uid('att');
    const isImg = isImageFile(file.type, file.name);
    const isPdf = isPdfFile(file.type, file.name);

    if (isImg && state.status && !state.status.vision?.enabled) {
      toast(
        `Heads up: loaded model (${state.status.model}) has no vision mmproj enabled.`,
        'info',
        4200
      );
    }

    const staged = {
      tempId,
      file_id: null,
      filename: file.name || 'attachment.bin',
      mime_type: file.type || '',
      bytes: file.size || 0,
      isImage: isImg,
      isPdf,
      pdf_mode: state.status?.vision?.enabled ? 'hybrid' : 'text',
      pages: '',
      max_visual_pages: 16,
      previewUrl: isImg ? URL.createObjectURL(file) : null,
      uploading: true,
      error: null,
    };

    if (attachToComposer) {
      state.stagedAttachments.push(staged);
      renderAttachmentsTray();
    }

    try {
      const form = new FormData();
      form.append('file', file, staged.filename);
      form.append('purpose', 'user_data');
      const res = await fetch('/v1/files', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Upload failed (${res.status})`);
      staged.file_id = data.id;
      staged.bytes = data.bytes || staged.bytes;
      staged.mime_type = data.mime_type || staged.mime_type;
      staged.uploading = false;
      if (staged.previewUrl) {
        URL.revokeObjectURL(staged.previewUrl);
        staged.previewUrl = `/v1/files/${encodeURIComponent(data.id)}/content`;
      }
      if (!attachToComposer) toast(`Uploaded ${staged.filename}`, 'ok', 2200);
    } catch (err) {
      staged.uploading = false;
      staged.error = err.message;
      toast(`Failed to upload ${staged.filename}: ${err.message}`, 'error', 4500);
    }
    if (attachToComposer) renderAttachmentsTray();
  }
  await refreshFileLibrary();
}

function stageExistingStoredFile(fileId) {
  const f = state.files.find((x) => x.id === fileId);
  if (!f) return;
  if (state.stagedAttachments.some((a) => a.file_id === f.id)) {
    toast(`${f.filename} is already attached`, 'info', 2000);
    return;
  }
  const isImg = isImageFile(f.mime_type, f.filename);
  const isPdf = isPdfFile(f.mime_type, f.filename);
  state.stagedAttachments.push({
    tempId: uid('att'),
    file_id: f.id,
    filename: f.filename,
    mime_type: f.mime_type || '',
    bytes: f.bytes || 0,
    isImage: isImg,
    isPdf,
    pdf_mode: state.status?.vision?.enabled ? 'hybrid' : 'text',
    pages: '',
    max_visual_pages: 16,
    previewUrl: isImg ? `/v1/files/${encodeURIComponent(f.id)}/content` : null,
    uploading: false,
    error: null,
  });
  renderAttachmentsTray();
  toast(`Attached ${f.filename}`, 'ok', 1800);
  if (isMobileWidth()) closeAllOverlays();
}

function renderAttachmentsTray() {
  const tray = $('attachments-tray');
  if (!state.stagedAttachments.length) {
    tray.classList.add('hidden');
    tray.innerHTML = '';
    return;
  }
  tray.classList.remove('hidden');
  tray.innerHTML = state.stagedAttachments
    .map((att) => {
      const cls = `att-chip ${att.uploading ? 'uploading' : ''} ${att.error ? 'error' : ''}`;
      const thumb = att.isImage && att.previewUrl
        ? `<img src="${escapeHtml(att.previewUrl)}" class="att-chip-thumb" data-lightbox-src="${escapeHtml(att.previewUrl)}" data-lightbox-name="${escapeHtml(att.filename)}" alt=""/>`
        : `<div class="file-icon-box">${escapeHtml(fileBadgeExt(att.filename, att.mime_type))}</div>`;
      const statusText = att.uploading
        ? 'Uploading…'
        : att.error
          ? att.error
          : formatBytes(att.bytes);
      const pdfControls = att.isPdf
        ? `
          <div class="att-pdf-opts">
            <select data-att-pdf-mode="${att.tempId}" title="PDF ingestion mode">
              <option value="hybrid" ${att.pdf_mode === 'hybrid' ? 'selected' : ''}>Hybrid</option>
              <option value="vision" ${att.pdf_mode === 'vision' ? 'selected' : ''}>Vision</option>
              <option value="text" ${att.pdf_mode === 'text' ? 'selected' : ''}>Text</option>
            </select>
            <input type="text" data-att-pages="${att.tempId}" value="${escapeHtml(att.pages)}" placeholder="Pages 1-8" title="Optional page range (e.g. 1-6,12)" />
          </div>
        `
        : '';
      return `
        <div class="${cls}">
          ${thumb}
          <div class="att-chip-body">
            <div class="att-chip-top">
              <span class="att-chip-name" title="${escapeHtml(att.filename)}">${escapeHtml(att.filename)}</span>
              <span class="att-chip-size">${escapeHtml(statusText)}</span>
            </div>
            ${pdfControls}
          </div>
          <button type="button" class="att-rm-btn" data-att-remove="${att.tempId}" title="Remove attachment" aria-label="Remove attachment">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
          </button>
        </div>
      `;
    })
    .join('');
}

// ============================================================
// Conversation Sidebar Rendering
// ============================================================

function groupSummaries(list) {
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startYest = startToday - 86400 * 1000;
  const start7d = startToday - 7 * 86400 * 1000;

  const groups = [
    { label: 'Pinned', items: [] },
    { label: 'Today', items: [] },
    { label: 'Yesterday', items: [] },
    { label: 'Previous 7 Days', items: [] },
    { label: 'Older', items: [] },
  ];

  for (const item of list) {
    if (item.pinned) groups[0].items.push(item);
    else if (item.updated_at >= startToday) groups[1].items.push(item);
    else if (item.updated_at >= startYest) groups[2].items.push(item);
    else if (item.updated_at >= start7d) groups[3].items.push(item);
    else groups[4].items.push(item);
  }
  return groups.filter((g) => g.items.length > 0);
}

function renderConversationList() {
  const q = ($('chat-search').value || '').trim().toLowerCase();
  const filtered = q
    ? state.summaries.filter(
        (s) =>
          (s.title || '').toLowerCase().includes(q) ||
          (s.preview || '').toLowerCase().includes(q) ||
          (s.model || '').toLowerCase().includes(q)
      )
    : state.summaries;

  $('chat-count-badge').textContent = String(state.summaries.length);
  const el = $('conv-list');

  if (!filtered.length) {
    el.innerHTML = `<div class="empty-list-msg">${q ? 'No matching conversations.' : 'Your recent local conversations will appear here.'}</div>`;
    return;
  }

  const activeId = state.activeConv?.id;
  const groups = groupSummaries(filtered);
  el.innerHTML = groups
    .map(
      (g) => `
      <div class="conv-group-lbl">${g.label}</div>
      ${g.items
        .map(
          (c) => `
        <div class="conv-item ${c.id === activeId ? 'active' : ''}" data-conv-id="${escapeHtml(c.id)}" role="listitem" tabindex="0">
          <div class="conv-item-top">
            ${c.pinned ? '<span class="conv-pin-ic" title="Pinned">★</span>' : ''}
            <span class="conv-title">${escapeHtml(c.title || 'New Conversation')}</span>
          </div>
          <div class="conv-meta">
            <span class="conv-preview">${escapeHtml(c.preview || 'Empty conversation')}</span>
            <span>${formatRelTime(c.updated_at)}</span>
          </div>
          <div class="conv-actions">
            <button type="button" class="conv-act-btn" data-conv-pin="${escapeHtml(c.id)}" title="${c.pinned ? 'Unpin' : 'Pin'}">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="${c.pinned ? 'currentColor' : 'none'}" stroke="currentColor" stroke-width="2"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>
            </button>
            <button type="button" class="conv-act-btn" data-conv-rename="${escapeHtml(c.id)}" title="Rename">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>
            </button>
            <button type="button" class="conv-act-btn danger" data-conv-del="${escapeHtml(c.id)}" title="Delete">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/></svg>
            </button>
          </div>
        </div>
      `
        )
        .join('')}
    `
    )
    .join('');
}

// ============================================================
// Parameter Controls Sync
// ============================================================

function getSettings() {
  if (!state.activeConv) state.activeConv = makeFreshConversation();
  state.activeConv.settings = { ...DEFAULT_SETTINGS, ...(state.activeConv.settings || {}) };
  return state.activeConv.settings;
}

function bindSliderPair(rangeId, numId, key, parseFn = parseFloat) {
  const range = $(rangeId);
  const num = $(numId);
  const apply = (val) => {
    const parsed = parseFn(val);
    if (Number.isNaN(parsed)) return;
    const s = getSettings();
    s[key] = parsed;
    range.value = String(parsed);
    num.value = String(parsed);
    if (state.activeConv.messages.length) saveConversation(state.activeConv);
  };
  range.addEventListener('input', () => apply(range.value));
  num.addEventListener('change', () => apply(num.value));
}

function syncParamsUiFromConv() {
  const s = getSettings();
  $('param-system').value = state.activeConv.system_prompt || '';
  $('param-temp').value = String(s.temperature);
  $('num-temp').value = String(s.temperature);
  $('param-max-tokens').value = String(Math.min(16384, s.max_tokens));
  $('num-max-tokens').value = String(s.max_tokens);
  $('param-top-p').value = String(s.top_p);
  $('num-top-p').value = String(s.top_p);
  $('param-top-k').value = String(s.top_k);
  $('num-top-k').value = String(s.top_k);
  $('param-min-p').value = String(s.min_p);
  $('num-min-p').value = String(s.min_p);
  $('param-presence').value = String(s.presence_penalty);
  $('num-presence').value = String(s.presence_penalty);
  $('param-frequency').value = String(s.frequency_penalty);
  $('num-frequency').value = String(s.frequency_penalty);
  $('param-repetition').value = String(s.repetition_penalty);
  $('num-repetition').value = String(s.repetition_penalty);
  $('param-enable-thinking').checked = Boolean(s.enable_thinking);
  $('param-effort').value = s.enable_thinking ? s.reasoning_effort || 'high' : 'off';
  $('quick-effort').value = s.enable_thinking
    ? ['minimal', 'low', 'medium', 'high', 'max'].includes(s.reasoning_effort)
      ? s.reasoning_effort
      : 'high'
    : 'off';
  $('param-think-budget').value = String(s.thinking_budget_tokens || 0);
  $('param-spec-k').value = s.spec_k === '' || s.spec_k == null ? '' : String(s.spec_k);
  $('param-stateful-kv').checked = Boolean(s.stateful_kv);
  $('param-stream').checked = Boolean(s.stream);
  $('param-autocollapse-think').checked = Boolean(s.auto_collapse_think);
  $('param-resp-format').value = s.response_format || 'text';
  $('param-json-schema').value = s.json_schema || '';
  $('param-tools-json').value = s.tools_json || '';
  $('json-schema-wrap').classList.toggle('hidden', s.response_format !== 'json_schema');
  updateComposerPills();
}

function updateComposerPills() {
  const s = getSettings();
  const fmtPill = $('pill-format-active');
  if (s.response_format && s.response_format !== 'text') {
    const labels = {
      json_object: 'JSON Object',
      json_schema: 'JSON Schema',
      compact_v1: 'Compact V1',
    };
    fmtPill.textContent = labels[s.response_format] || s.response_format;
    fmtPill.classList.remove('hidden');
  } else {
    fmtPill.classList.add('hidden');
  }

  const toolsPill = $('pill-tools-active');
  const trimmedTools = (s.tools_json || '').trim();
  if (trimmedTools) {
    try {
      const arr = JSON.parse(trimmedTools);
      if (Array.isArray(arr) && arr.length) {
        toolsPill.textContent = `Tools (${arr.length})`;
        toolsPill.classList.remove('hidden');
      } else {
        toolsPill.classList.add('hidden');
      }
    } catch {
      toolsPill.textContent = 'Tools (invalid JSON)';
      toolsPill.classList.remove('hidden');
    }
  } else {
    toolsPill.classList.add('hidden');
  }

  const enabledRegistryTools = (state.tools || []).filter((t) => t.enabled).length;
  const mcpCount = (state.mcpServers || []).filter((m) => m.enabled).length;
  const compToolsLbl = $('composer-tools-label');
  if (compToolsLbl) {
    const mcpSuffix = mcpCount > 0 ? ` + ${mcpCount} MCP` : '';
    compToolsLbl.textContent =
      enabledRegistryTools > 0 ? `Tools · ${enabledRegistryTools}${mcpSuffix}` : 'Tools';
  }
  const compToolsBtn = $('btn-composer-tools');
  if (compToolsBtn) {
    compToolsBtn.classList.toggle('active', enabledRegistryTools > 0);
  }

  const cwdLbl = $('composer-cwd-label');
  const cwdBtn = $('btn-composer-cwd');
  if (cwdLbl && cwdBtn) {
    const fullCwd = activeConversationCwd();
    if (fullCwd) {
      const parts = fullCwd.replace(/\/+$/, '').split('/').filter(Boolean);
      const shortCwd = parts.length > 1 ? `${parts[parts.length - 2]}/${parts[parts.length - 1]}` : fullCwd;
      cwdLbl.textContent = shortCwd;
      cwdBtn.title = `Workspace cwd: ${fullCwd} (click to change)`;
    } else {
      cwdLbl.textContent = 'cwd';
    }
  }

  $('composer-session-badge').textContent = s.stateful_kv
    ? `KV: ${(state.activeConv?.session_id || 'chat').slice(-8)}`
    : 'KV: Ephemeral';
}

// ============================================================
// Chat Rendering
// ============================================================

function renderMessageAttachmentsHtml(attachments) {
  if (!attachments || !attachments.length) return '';
  return `<div class="msg-attachments">${attachments
    .map((att) => {
      const url = `/v1/files/${encodeURIComponent(att.file_id)}/content`;
      if (isImageFile(att.mime_type, att.filename)) {
        return `<img src="${url}" class="msg-att-img" data-lightbox-src="${url}" data-lightbox-name="${escapeHtml(att.filename)}" alt="${escapeHtml(att.filename)}" loading="lazy"/>`;
      }
      const extra =
        isPdfFile(att.mime_type, att.filename)
          ? `<span class="att-badge">${escapeHtml(att.pdf_mode || 'hybrid')}${att.pages ? ` p.${escapeHtml(att.pages)}` : ''}</span>`
          : '';
      return `<a href="${url}" target="_blank" rel="noopener noreferrer" class="msg-att-file"><span>${escapeHtml(att.filename)}</span>${extra}<span class="muted">${formatBytes(att.bytes)}</span></a>`;
    })
    .join('')}</div>`;
}

function renderUnifiedDiffHtml(diffText) {
  if (!diffText || typeof diffText !== 'string') return '';
  return `<pre class="tool-step-pre tool-diff-pre">${diffText
    .split('\n')
    .map((line) => {
      const esc = escapeHtml(line);
      if (line.startsWith('@@')) return `<span class="diff-line-hunk">${esc}</span>`;
      if (line.startsWith('+') && !line.startsWith('+++')) return `<span class="diff-line-add">${esc}</span>`;
      if (line.startsWith('-') && !line.startsWith('---')) return `<span class="diff-line-del">${esc}</span>`;
      return esc;
    })
    .join('\n')}</pre>`;
}

const COLLAPSE_TOOL_STEPS_THRESHOLD = 4;
const RECENT_VISIBLE_TOOL_STEPS = 3;

function getUiMsgKey(msg, index) {
  return msg?.id || `msg_idx_${index}`;
}

function getUiMsgState(msg, index) {
  const key = getUiMsgKey(msg, index);
  let entry = state.uiMsgState.get(key);
  if (!entry) {
    entry = {
      thinkOpen: undefined,
      thinkManual: false,
      thinkExpanded: false,
      showAllTools: false,
      openStepKeys: new Set(),
      closedRunningStepKeys: new Set(),
      thinkFollowBottom: true,
    };
    state.uiMsgState.set(key, entry);
  }
  return entry;
}

function summarizeToolStepsCounts(toolSteps, toolRounds) {
  const total = Array.isArray(toolSteps) ? toolSteps.length : 0;
  let running = 0;
  let errors = 0;
  let maxRound = Array.isArray(toolRounds) ? toolRounds.length : 0;
  for (const s of toolSteps || []) {
    if (s?.status === 'running') running += 1;
    else if (s?.status === 'error') errors += 1;
    if (typeof s?.round === 'number' && s.round > maxRound) maxRound = s.round;
  }
  return { total, running, errors, rounds: maxRound };
}

function formatToolStepSummary(step, idx) {
  const rawName = String(step?.name || 'tool').replace(/^tools\./, '');
  const isMcp = rawName.startsWith('mcp__');
  let mcpBadge = '';
  if (isMcp) {
    const segs = rawName.slice(5).split('__');
    if (segs.length >= 2) {
      mcpBadge = `<span class="kind-badge mcp">MCP · ${escapeHtml(segs[0])}</span>`;
    }
  }
  let prettyArgs = step?.arguments_raw || '';
  if (step?.arguments && typeof step.arguments === 'object') {
    prettyArgs = JSON.stringify(step.arguments, null, 2);
  } else if (typeof prettyArgs === 'string' && prettyArgs.trim()) {
    try {
      prettyArgs = JSON.stringify(JSON.parse(prettyArgs), null, 2);
    } catch {
      // keep raw
    }
  }
  let argPreview = '';
  if (step?.arguments && typeof step.arguments === 'object') {
    if (rawName === 'bash' && step.arguments.command) {
      argPreview = `$ ${step.arguments.command}`;
    } else if (step.arguments.path) {
      argPreview = String(step.arguments.path);
    } else if (
      step.arguments.target ||
      step.arguments.query ||
      step.arguments.pattern ||
      step.arguments.url
    ) {
      argPreview = String(
        step.arguments.target ||
          step.arguments.query ||
          step.arguments.pattern ||
          step.arguments.url,
      );
    } else {
      const firstVal = Object.values(step.arguments)[0];
      if (firstVal != null) {
        argPreview = typeof firstVal === 'string' ? firstVal : JSON.stringify(firstVal);
      }
    }
  } else if (typeof step?.arguments_raw === 'string') {
    argPreview = step.arguments_raw;
  }
  const st = step?.status || 'ok';
  const exitCode = step?.metadata?.exit_code;
  const exitNote =
    rawName === 'bash' && typeof exitCode === 'number' && exitCode !== 0 ? ` (exit ${exitCode})` : '';
  const badgeText =
    st === 'running'
      ? 'Running…'
      : st === 'skipped'
        ? 'Skipped'
        : st === 'error'
          ? `Error${exitNote}${step?.duration_ms ? ` · ${step.duration_ms}ms` : ''}`
          : `Done${step?.duration_ms ? ` · ${step.duration_ms}ms` : ''}`;
  const outputText = step?.output || (st === 'running' ? 'Executing tool…' : '(empty output)');
  const stepKey = String(step?.id || `step_${idx}`);
  const sig = `${st}:${step?.duration_ms || 0}:${step?.truncated ? 1 : 0}:${outputText.length}:${outputText.slice(-48)}`;
  return {
    rawName,
    mcpBadge,
    prettyArgs,
    argPreview,
    st,
    badgeText,
    outputText,
    stepKey,
    sig,
    round: step?.round || null,
  };
}

function renderSingleToolStepCardHtml(step, idx, uiState) {
      const info = formatToolStepSummary(step, idx);
      const { rawName, mcpBadge, prettyArgs, argPreview, st, badgeText, outputText, stepKey, sig } = info;
      const diffHtml =
        rawName === 'edit' && step.metadata?.diff ? renderUnifiedDiffHtml(step.metadata.diff) : '';
      const imgHtml =
        step.metadata?.kind === 'image' && step.metadata?.data_base64 && step.metadata?.mime_type
          ? `<div style="margin-top:6px"><img src="data:${escapeHtml(step.metadata.mime_type)};base64,${step.metadata.data_base64}" style="max-width:340px;max-height:240px;border-radius:8px;border:1px solid var(--border)" alt="Tool image result"/></div>`
          : '';
      const shouldOpen = uiState
        ? uiState.openStepKeys.has(stepKey) ||
          (st === 'running' && !uiState.closedRunningStepKeys.has(stepKey))
        : st === 'running';
      const roundBadge = info.round
        ? `<span class="muted mono" style="font-size:10.5px">R${escapeHtml(String(info.round))}</span>`
        : '';
      return `
        <details class="tool-step-card" data-step-key="${escapeHtml(stepKey)}" data-step-sig="${escapeHtml(sig)}" ${shouldOpen ? 'open' : ''}>
          <summary>
            <span class="tool-step-left">
              ${roundBadge}
              <span class="tool-step-name">${escapeHtml(rawName)}</span>
              ${mcpBadge}
              ${argPreview ? `<span class="tool-step-arg-preview">${escapeHtml(argPreview)}</span>` : ''}
            </span>
            <span class="tool-step-status ${escapeHtml(st)}">${escapeHtml(badgeText)}</span>
          </summary>
          <div class="tool-step-body">
            <div>
              <div class="sub-lbl">Arguments</div>
              <pre class="tool-step-pre">${escapeHtml(prettyArgs || '{}')}</pre>
            </div>
            <div>
              <div class="sub-lbl">Result${step.truncated ? ' (truncated)' : ''}</div>
              ${diffHtml || `<pre class="tool-step-pre">${escapeHtml(outputText)}</pre>`}
              ${imgHtml}
            </div>
          </div>
        </details>
      `;
}

function renderToolStepsHtml(toolSteps, msg = null, msgIndex = 0) {
  if (!toolSteps || !toolSteps.length) return '';
  const ui = msg ? getUiMsgState(msg, msgIndex) : null;
  const hasMany = toolSteps.length > COLLAPSE_TOOL_STEPS_THRESHOLD;
  const showAll = Boolean(ui?.showAllTools);
  const splitIdx = hasMany ? Math.max(0, toolSteps.length - RECENT_VISIBLE_TOOL_STEPS) : 0;
  const earlierSteps = hasMany ? toolSteps.slice(0, splitIdx) : [];
  const recentSteps = hasMany ? toolSteps.slice(splitIdx) : toolSteps;
  const counts = summarizeToolStepsCounts(toolSteps, msg?.tool_rounds);
  const hasThink = Boolean(msg?.reasoning && msg.reasoning.length > 0);

  const barHtml = hasMany
    ? `
      <div class="tool-group-bar" data-tool-group-bar="${msgIndex}">
        <div class="tool-group-summary">
          <span><strong>${counts.total}</strong> tool calls${counts.rounds > 0 ? ` · ${counts.rounds} round${counts.rounds === 1 ? '' : 's'}` : ''}</span>
          ${counts.running > 0 ? `<span class="tool-step-status running">${counts.running} running</span>` : ''}
          ${counts.errors > 0 ? `<span class="tool-step-status error">${counts.errors} error${counts.errors === 1 ? '' : 's'}</span>` : ''}
          ${!showAll ? `<span class="muted">(${earlierSteps.length} earlier collapsed)</span>` : ''}
        </div>
        <div class="tool-group-actions">
          ${hasThink ? `<button type="button" class="think-mini-btn" data-open-think-inspector="${msgIndex}" title="Inspect per-round thinking paired with tool calls">Reasoning Timeline</button>` : ''}
          <button type="button" class="think-mini-btn" data-toggle-all-tools="${msgIndex}">${showAll ? `Collapse earlier (${earlierSteps.length})` : `Show all ${counts.total}`}</button>
        </div>
      </div>
    `
    : '';

  const earlierHtml = hasMany
    ? `<div class="tool-steps-list tool-steps-earlier ${showAll ? '' : 'hidden'}">${earlierSteps
        .map((st, i) => renderSingleToolStepCardHtml(st, i, ui))
        .join('')}</div>`
    : '';
  const recentHtml = `<div class="tool-steps-list tool-steps-recent">${recentSteps
    .map((st, i) => renderSingleToolStepCardHtml(st, splitIdx + i, ui))
    .join('')}</div>`;

  return `<div class="tool-steps-wrap">${barHtml}${earlierHtml}${recentHtml}</div>`;
}

function getPendingToolCalls(toolCalls, toolSteps) {
  if (!Array.isArray(toolCalls) || !toolCalls.length) return [];
  const executedIds = new Set(
    (Array.isArray(toolSteps) ? toolSteps : []).map((s) => s && s.id).filter(Boolean),
  );
  return toolCalls.filter((tc) => !tc?.id || !executedIds.has(tc.id));
}

function renderPendingToolCallsList(pendingCalls, label = '') {
  if (!pendingCalls || !pendingCalls.length) return '';
  return `<div class="tool-calls-list">${pendingCalls
    .map((tc) => {
      const name = tc.function?.name || tc.name || 'tool_call';
      let args = tc.function?.arguments ?? tc.arguments ?? '';
      if (typeof args === 'string') {
        try {
          args = JSON.stringify(JSON.parse(args), null, 2);
        } catch {
          // keep raw
        }
      } else {
        args = JSON.stringify(args, null, 2);
      }
      return `
        <div class="tool-call-card">
          <div class="tool-call-hdr">
            <span>fn ${escapeHtml(name)}</span>
            <span class="muted">${escapeHtml(label ? `${label}${tc.id ? ` · ${tc.id}` : ''}` : tc.id || '')}</span>
          </div>
          <pre class="tool-call-args">${escapeHtml(args)}</pre>
        </div>
      `;
    })
    .join('')}</div>`;
}

function renderToolCallsHtml(toolCalls, toolSteps, msg = null, msgIndex = 0) {
  const hasSteps = Array.isArray(toolSteps) && toolSteps.length > 0;
  const stepsHtml = hasSteps ? renderToolStepsHtml(toolSteps, msg, msgIndex) : '';
  const pending = getPendingToolCalls(toolCalls, toolSteps);
  const pendingHtml = pending.length
    ? renderPendingToolCallsList(pending, hasSteps ? 'Not executed' : '')
    : '';
  return stepsHtml + pendingHtml;
}

function isUiStopBannerLine(s) {
  const t = String(s || '').trim();
  return (
    t === '*Generation stopped.*' ||
    t === '*Generation stopped. Click **Resume** to continue from the completed tool steps.*' ||
    (t.startsWith('*Reached the tool round limit (') && t.endsWith('*'))
  );
}

function extractUiErrorBannerLine(s) {
  const t = String(s || '').trim();
  if (!t || t.includes('\n')) return null;
  if (t.startsWith('**Error:**')) {
    const msg = t.slice('**Error:**'.length).trim();
    if (msg && msg.length <= 320) return msg;
  }
  if (t.startsWith('[airig error:') && t.endsWith(']')) {
    return t.slice('[airig error:'.length, -1).trim();
  }
  return null;
}

function stripLeakedToolCallMarkup(raw) {
  const text = String(raw || '');
  const trimmedEnd = text.trimEnd();
  if (!trimmedEnd) return { cleaned: text, changed: false };
  const fenceCount = (text.match(/```/g) || []).length;
  if (fenceCount % 2 !== 0) return { cleaned: text, changed: false };
  const lastFence = trimmedEnd.lastIndexOf('```');
  const searchStart = lastFence >= 0 ? lastFence + 3 : 0;
  const unfenced = trimmedEnd.slice(searchStart);
  const closers = [
    '</｜DSML｜ calls>',
    '</｜DSML｜calls>',
    '</｜DSML｜ function_calls>',
    '</｜DSML｜function_calls>',
    '</｜DSML｜ invoke>',
    '</｜DSML｜invoke>',
    '</｜DSML｜ parameter>',
    '</｜DSML｜parameter>',
    '</function_calls>',
    '</tool_call>',
  ];
  if (!closers.some((c) => unfenced.endsWith(c))) {
    return { cleaned: text, changed: false };
  }
  let earliest = -1;
  for (const op of ['<｜DSML｜', '<function_calls>', '<tool_call>', '<invoke ', '<function=']) {
    const idx = unfenced.indexOf(op);
    if (idx >= 0) {
      const abs = searchStart + idx;
      if (earliest < 0 || abs < earliest) earliest = abs;
    }
  }
  const directMatch = /<[A-Za-z_][A-Za-z0-9_.:-]{0,63}>\s*(?:<parameter|<｜DSML｜|<\/｜DSML｜)/.exec(
    unfenced,
  );
  if (directMatch) {
    const abs = searchStart + directMatch.index;
    if (earliest < 0 || abs < earliest) earliest = abs;
  }
  if (earliest >= 0) {
    return { cleaned: trimmedEnd.slice(0, earliest).trimEnd(), changed: true };
  }
  return { cleaned: text, changed: false };
}

function stripUiArtifactsFromContent(raw) {
  const text = String(raw || '');
  const trimmed = text.trim();
  if (!trimmed) return { cleaned: '', error: null, stopped: false, changed: false };
  const wholeErr = extractUiErrorBannerLine(trimmed);
  if (wholeErr) return { cleaned: '', error: wholeErr, stopped: false, changed: true };
  if (isUiStopBannerLine(trimmed)) {
    return { cleaned: '', error: null, stopped: true, changed: true };
  }
  const leaked0 = stripLeakedToolCallMarkup(text);
  let cur = leaked0.cleaned;
  let foundErr = null;
  let foundStop = leaked0.changed && !cur.trim();
  let changed = leaked0.changed;
  if (foundStop) {
    return { cleaned: '', error: null, stopped: true, changed: true };
  }
  while (true) {
    const t = cur.trimEnd();
    const pos = t.lastIndexOf('\n\n');
    if (pos < 0) break;
    const tail = t.slice(pos + 2).trim();
    const tailErr = extractUiErrorBannerLine(tail);
    if (tailErr) {
      if (!foundErr) foundErr = tailErr;
      cur = t.slice(0, pos);
      changed = true;
      continue;
    }
    if (isUiStopBannerLine(tail)) {
      foundStop = true;
      cur = t.slice(0, pos);
      changed = true;
      continue;
    }
    break;
  }
  const leaked1 = stripLeakedToolCallMarkup(cur);
  if (leaked1.changed) {
    cur = leaked1.cleaned;
    changed = true;
    if (!cur.trim()) foundStop = true;
  }
  return {
    cleaned: changed ? cur.trimEnd() : text,
    error: foundErr,
    stopped: foundStop,
    changed,
  };
}

function healConversationMessages(conv) {
  if (!conv || !Array.isArray(conv.messages)) return false;
  let mutated = false;
  for (const m of conv.messages) {
    if (!m || m.role !== 'assistant') continue;
    const res = stripUiArtifactsFromContent(m.content || '');
    if (res.changed) {
      m.content = res.cleaned;
      if (res.error && !m.error) m.error = res.error;
      if (res.stopped || res.error) m.incomplete = true;
      mutated = true;
    }
  }
  return mutated;
}

function isAssistantResumable(msg, index) {
  if (!msg || msg.role !== 'assistant') return false;
  const msgs = state.activeConv?.messages || [];
  if (index !== msgs.length - 1) return false;
  if (msg.incomplete || msg.error) return true;
  const c = String(msg.content || '');
  if (c.includes('**Error:**') || c.includes('*Generation stopped')) return true;
  return getPendingToolCalls(msg.tool_calls, msg.tool_steps).length > 0;
}

function renderStatsHtml(msg) {
  const parts = [];
  const st = msg.stats;
  const u = msg.usage;
  if (st?.decode_tok_s > 0) {
    parts.push(`<span class="stat-accent">${st.decode_tok_s.toFixed(1)} tok/s</span>`);
  }
  if (st?.prefill_ms > 0) {
    parts.push(`<span>TTFT ${st.prefill_ms >= 1000 ? `${(st.prefill_ms / 1000).toFixed(2)}s` : `${Math.round(st.prefill_ms)}ms`}</span>`);
  }
  if (u?.prompt_tokens != null) {
    const cached = u.prompt_tokens_details?.cached_tokens || 0;
    parts.push(
      cached > 0
        ? `<span>${u.prompt_tokens} in (<span class="stat-cache">${cached} cached</span>)</span>`
        : `<span>${u.prompt_tokens} in</span>`
    );
  }
  if (u?.completion_tokens != null) {
    parts.push(`<span>${u.completion_tokens} out</span>`);
  }
  if (st?.drafts_proposed > 0) {
    parts.push(`<span>draft ${(st.draft_accept_rate * 100).toFixed(0)}%</span>`);
  }
  if (st?.moe_lookups > 0) {
    parts.push(`<span>MoE ${(st.moe_hit_rate * 100).toFixed(0)}%</span>`);
  }
  return parts.join('');
}

function summarizeRoundToolNames(toolCalls) {
  if (!Array.isArray(toolCalls) || !toolCalls.length) return '';
  const counts = new Map();
  for (const tc of toolCalls) {
    const raw = String(tc?.function?.name || tc?.name || 'tool').replace(/^tools\./, '');
    counts.set(raw, (counts.get(raw) || 0) + 1);
  }
  return Array.from(counts.entries())
    .map(([n, c]) => (c > 1 ? `${n} ×${c}` : n))
    .join(', ');
}

function buildThinkingSegments(msg, isStreamingThis = false) {
  const full = String(msg?.reasoning || '');
  if (!full.trim()) return [];
  const rounds = Array.isArray(msg?.tool_rounds) ? msg.tool_rounds : [];
  const hasRoundReasoning = rounds.some((r) => typeof r?.reasoning === 'string' && r.reasoning.trim());
  if (!hasRoundReasoning) {
    const stepsCount = Array.isArray(msg?.tool_steps) ? msg.tool_steps.length : 0;
    return [
      {
        roundNum: 1,
        label: rounds.length > 1 ? `All Rounds (1–${rounds.length})` : 'Reasoning',
        toolsSummary: stepsCount ? `${stepsCount} tool call${stepsCount === 1 ? '' : 's'}` : '',
        tools: msg?.tool_steps || [],
        text: full.trim(),
        isActive: isStreamingThis,
      },
    ];
  }

  const stepsById = new Map();
  for (const st of msg?.tool_steps || []) {
    if (st?.id) stepsById.set(st.id, st);
  }

  const segments = [];
  let cursor = 0;
  rounds.forEach((r, idx) => {
    const rText = String(r?.reasoning || '');
    if (rText) {
      if (full.startsWith(rText, cursor)) {
        cursor += rText.length;
      } else {
        const foundAt = full.indexOf(rText, cursor);
        if (foundAt >= 0 && foundAt - cursor <= 8) {
          cursor = foundAt + rText.length;
        }
      }
      while (cursor < full.length && (full[cursor] === '\n' || full[cursor] === '\r')) {
        cursor += 1;
      }
    }
    const roundSteps = (r?.tool_calls || [])
      .map((tc) => stepsById.get(tc?.id) || { name: tc?.function?.name || 'tool', status: 'ok' })
      .filter(Boolean);
    if (rText.trim() || roundSteps.length) {
      segments.push({
        roundNum: idx + 1,
        label: `Round ${idx + 1}`,
        toolsSummary: summarizeRoundToolNames(r?.tool_calls),
        tools: roundSteps,
        text: rText.trim() || '(no separate reasoning text on this round)',
        isActive: false,
      });
    }
  });

  const trailing = full.slice(cursor).trim();
  if (trailing) {
    const nextRoundNum = rounds.length + 1;
    const runningSteps = (msg?.tool_steps || []).filter((s) => s?.round === nextRoundNum || s?.status === 'running');
    segments.push({
      roundNum: nextRoundNum,
      label: isStreamingThis && !msg?.content ? `Round ${nextRoundNum} · Live` : msg?.content ? 'Final Synthesis' : `Round ${nextRoundNum}`,
      toolsSummary: runningSteps.length
        ? runningSteps.map((s) => String(s.name || 'tool').replace(/^tools\./, '')).join(', ')
        : '',
      tools: runningSteps,
      text: trailing,
      isActive: isStreamingThis,
    });
  }

  return segments;
}

function computeThinkState(msg, index, isStreamingThis) {
  const thinkText = msg?.reasoning || '';
  const hasThink = thinkText.trim().length > 0;
  const ui = getUiMsgState(msg, index);
  const autoCollapse = Boolean(getSettings().auto_collapse_think);
  let isOpen;
  if (ui.thinkManual && typeof ui.thinkOpen === 'boolean') {
    isOpen = ui.thinkOpen;
  } else if (isStreamingThis && !msg?.content) {
    isOpen = true;
    ui.thinkOpen = true;
  } else if (autoCollapse) {
    isOpen = false;
  } else if (typeof ui.thinkOpen === 'boolean') {
    isOpen = ui.thinkOpen;
  } else {
    isOpen = isStreamingThis;
  }

  const segments = hasThink ? buildThinkingSegments(msg, isStreamingThis) : [];
  const counts = summarizeToolStepsCounts(msg?.tool_steps, msg?.tool_rounds);
  const activeRound = Math.max(counts.rounds, segments.length);
  const durStr = msg?.think_ms ? `${(msg.think_ms / 1000).toFixed(1)}s` : '';
  const roundSuffix = activeRound > 1 ? ` · ${activeRound} rounds` : '';
  const thinkLabel =
    isStreamingThis && !msg?.content
      ? `Thinking${activeRound > 1 ? ` · Round ${activeRound}` : ''}…${durStr ? ` (${durStr})` : ''}`
      : durStr
        ? `Thought for ${durStr}${roundSuffix}`
        : `Reasoning${roundSuffix}`;

  return { hasThink, isOpen, isExpanded: Boolean(ui.thinkExpanded), segments, thinkLabel, counts, ui };
}

function renderThinkSegmentsInnerHtml(segments) {
  if (!segments.length) return '';
  if (segments.length === 1 && !segments[0].toolsSummary && segments[0].roundNum === 1) {
    return `<div class="think-round-seg" data-seg-idx="0"><div class="think-seg-text">${escapeHtml(segments[0].text)}</div></div>`;
  }
  return segments
    .map(
      (seg, sIdx) => `
      <div class="think-round-seg" data-seg-idx="${sIdx}">
        <div class="think-seg-hdr">
          <span>${escapeHtml(seg.label)}</span>
          ${seg.toolsSummary ? `<span class="think-seg-tools">→ ${escapeHtml(seg.toolsSummary)}</span>` : ''}
        </div>
        <div class="think-seg-text">${escapeHtml(seg.text)}</div>
      </div>
    `,
    )
    .join('');
}

function renderThinkBoxHtml(msg, index, isStreamingThis) {
  const ts = computeThinkState(msg, index, isStreamingThis);
  if (!ts.hasThink) return '';
  const showTimelineBtn = ts.segments.length > 1 || ts.counts.total >= 2;
  return `
    <details class="think-box ${ts.isExpanded ? 'expanded' : ''}" data-msg-think="${index}" ${ts.isOpen ? 'open' : ''}>
      <summary>
        <span class="think-summary-left">
          <span class="think-pulse ${isStreamingThis && !msg.content ? '' : 'hidden'}"></span>
          <span class="think-label-text">${escapeHtml(ts.thinkLabel)}</span>
        </span>
        <span class="think-toolbar">
          ${ts.segments.length > 1 ? `<button type="button" class="think-mini-btn" data-think-latest="${index}" title="Scroll thinking box to latest round">Latest</button>` : ''}
          <button type="button" class="think-mini-btn" data-think-expand="${index}" title="Toggle tall inline thinking view">${ts.isExpanded ? 'Compact' : 'Expand'}</button>
          ${showTimelineBtn ? `<button type="button" class="think-mini-btn" data-open-think-inspector="${index}" title="Open full per-round Reasoning & Tool Timeline">Timeline</button>` : ''}
          <span class="think-chev" aria-hidden="true">▸</span>
        </span>
      </summary>
      <div class="think-body" data-think-body="${index}">${renderThinkSegmentsInnerHtml(ts.segments)}</div>
    </details>
  `;
}

function renderAssistantContentSlotHtml(msg, isStreamingThis, hasThink) {
  const contentHtml = msg.content
    ? renderMarkdown(msg.content) + (isStreamingThis ? '<span class="stream-cursor"></span>' : '')
    : isStreamingThis && !hasThink && !(msg.tool_steps && msg.tool_steps.length)
      ? '<span class="muted">Prefilling prompt…</span><span class="stream-cursor"></span>'
      : '';
  return contentHtml ? `<div class="md-body">${contentHtml}</div>` : '';
}

function renderAssistantBannersHtml(msg, index, isStreamingThis) {
  if (isStreamingThis) return '';
  const showResume = isAssistantResumable(msg, index);
  const stepCount = Array.isArray(msg.tool_steps) ? msg.tool_steps.length : 0;
  let stoppedBannerHtml = '';
  if (msg.incomplete && !msg.error) {
    if (msg.halt_reason === 'max_rounds' || msg.halt_reason === 'safety_ceiling') {
      stoppedBannerHtml = `<div class="msg-stopped-note">Paused at automatic tool-round checkpoint (${stepCount} tool step${stepCount === 1 ? '' : 's'} completed).${showResume ? ' Click <strong>Resume</strong> to continue autonomous execution.' : ''}</div>`;
    } else if (msg.halt_reason === 'loop_guard') {
      stoppedBannerHtml = `<div class="msg-stopped-note">Paused repeated duplicate tool loop after ${stepCount} step${stepCount === 1 ? '' : 's'}.${showResume ? ' Click <strong>Resume</strong> to continue.' : ''}</div>`;
    } else if (!msg.content) {
      stoppedBannerHtml = `<div class="msg-stopped-note">Generation stopped.${showResume ? ' Click <strong>Resume</strong> to continue.' : ''}</div>`;
    }
  }
  const errorBannerHtml = msg.error
    ? `
      <div class="msg-error-banner">
        <div class="msg-error-text"><strong>Connection / Turn Error:</strong> ${escapeHtml(msg.error)}</div>
        ${showResume ? `<button type="button" class="btn-secondary btn-xs" data-msg-resume="${index}">Resume Turn</button>` : `<button type="button" class="btn-secondary btn-xs" data-msg-regen="${index}">Retry</button>`}
      </div>
    `
    : '';
  return stoppedBannerHtml + errorBannerHtml;
}

function renderAssistantFooterInnerHtml(msg, index, isStreamingThis) {
  const statsHtml = renderStatsHtml(msg);
  const showResume = !isStreamingThis && isAssistantResumable(msg, index);
  const isPlayingThis = state.replayingMsgIndex === index;
  const canReplayAsst =
    !isStreamingThis &&
    (Boolean(msg.voice_clip?.file_id) || Boolean(msg.content && msg.content.trim()));
  const hasThink = Boolean(msg.reasoning && msg.reasoning.trim());
  const stepCount = Array.isArray(msg.tool_steps) ? msg.tool_steps.length : 0;
  const showTimelineAction = hasThink && stepCount >= 3;
  return `
    <div class="msg-actions">
      ${canReplayAsst ? `<button type="button" class="msg-act-btn ${isPlayingThis ? 'stat-accent' : ''}" data-msg-replay="${index}">${isPlayingThis ? '■ Stop' : msg.voice_clip?.file_id ? '▶ Replay WAV' : '▶ Speak'}</button>` : ''}
      ${showTimelineAction ? `<button type="button" class="msg-act-btn" data-open-think-inspector="${index}" title="View full per-round thinking and tool timeline">Reasoning</button>` : ''}
      <button type="button" class="msg-act-btn" data-msg-copy="${index}">Copy</button>
      ${showResume ? `<button type="button" class="msg-act-btn msg-act-resume" data-msg-resume="${index}">Resume</button>` : ''}
      <button type="button" class="msg-act-btn" data-msg-regen="${index}">Regenerate</button>
      <button type="button" class="msg-act-btn" data-msg-fork="${index}">Fork</button>
    </div>
    <div class="msg-stats">${statsHtml}</div>
  `;
}

function buildMessageElement(msg, index, isStreamingThis = false) {
  const row = document.createElement('div');
  row.className = `msg-row ${msg.role}`;
  row.dataset.msgIndex = String(index);

  if (msg.role === 'user') {
    const attHtml = renderMessageAttachmentsHtml(msg.attachments);
    const hasVoiceClip = Boolean(msg.voice_clip?.file_id);
    const isPlayingThis = state.replayingMsgIndex === index;
    const durBadge =
      hasVoiceClip && msg.voice_clip.duration_sec
        ? ` (${Number(msg.voice_clip.duration_sec).toFixed(1)}s)`
        : '';
    row.innerHTML = `
      <div class="msg-bubble-user">
        ${attHtml}
        <div class="user-text">${escapeHtml(msg.content || '')}</div>
      </div>
      <div class="msg-footer">
        <div class="msg-actions">
          ${hasVoiceClip ? `<button type="button" class="msg-act-btn ${isPlayingThis ? 'stat-accent' : ''}" data-msg-replay="${index}">${isPlayingThis ? '■ Stop' : `▶ Replay${escapeHtml(durBadge)}`}</button>` : ''}
          ${hasVoiceClip ? `<button type="button" class="msg-act-btn" data-msg-clone="${index}" title="Enroll this recorded voice turn into Voice Profiles">+ Enroll Voice</button>` : ''}
          <button type="button" class="msg-act-btn" data-msg-copy="${index}">Copy</button>
          <button type="button" class="msg-act-btn" data-msg-edit="${index}">Edit</button>
          <button type="button" class="msg-act-btn" data-msg-fork="${index}">Fork</button>
        </div>
      </div>
    `;
    return row;
  }

  const hasThink = Boolean(msg.reasoning && msg.reasoning.trim());
  const thinkHtml = renderThinkBoxHtml(msg, index, isStreamingThis);
  const toolsHtml = renderToolCallsHtml(msg.tool_calls, msg.tool_steps, msg, index);
  const contentSlotHtml = renderAssistantContentSlotHtml(msg, isStreamingThis, hasThink);
  const bannersHtml = renderAssistantBannersHtml(msg, index, isStreamingThis);
  const footerInnerHtml = renderAssistantFooterInnerHtml(msg, index, isStreamingThis);

  row.innerHTML = `
    <div class="msg-asst-card">
      <div class="msg-asst-hdr" data-slot="hdr">
        <span class="asst-avatar"><img src="/icon.svg" alt="" width="15" height="15"/></span>
        <span class="asst-model-lbl">${escapeHtml(msg.model || state.status?.model || 'AI-Rig')}</span>
      </div>
      <div class="msg-slot-think" data-slot="think">${thinkHtml}</div>
      <div class="msg-slot-tools" data-slot="tools">${toolsHtml}</div>
      <div class="msg-slot-content" data-slot="content">${contentSlotHtml}</div>
      <div class="msg-slot-banners" data-slot="banners">${bannersHtml}</div>
      <div class="msg-footer" data-slot="footer">${footerInnerHtml}</div>
    </div>
  `;
  return row;
}

/**
 * Surgically patches an existing assistant `.msg-row` in place without detaching or replacing
 * live DOM containers, preserving mobile touch-scroll capture, desktop wheel/scrollbar drags,
 * inner `.think-body` scroll offsets, and user-opened `<details>` cards at 60 FPS.
 */
function patchAssistantMessageDom(row, msg, index, isStreamingThis) {
  if (!row || !msg || msg.role !== 'assistant') return;
  const slotHdr = row.querySelector('[data-slot="hdr"] .asst-model-lbl');
  if (slotHdr) {
    const modelName = msg.model || state.status?.model || 'AI-Rig';
    if (slotHdr.textContent !== modelName) slotHdr.textContent = modelName;
  }

  // 1. In-place thinking box & per-round segment patching
  const slotThink = row.querySelector('[data-slot="think"]');
  const ts = computeThinkState(msg, index, isStreamingThis);
  if (slotThink) {
    if (!ts.hasThink) {
      if (slotThink.innerHTML !== '') slotThink.innerHTML = '';
    } else {
      let details = slotThink.querySelector('details.think-box');
      if (!details) {
        slotThink.innerHTML = renderThinkBoxHtml(msg, index, isStreamingThis);
        details = slotThink.querySelector('details.think-box');
        const initBody = details?.querySelector('.think-body');
        if (initBody && ts.ui.thinkFollowBottom) {
          initBody.scrollTop = initBody.scrollHeight;
        }
      } else {
        details.classList.toggle('expanded', ts.isExpanded);
        if (details.open !== ts.isOpen) {
          details.dataset.syncingOpen = '1';
          details.open = ts.isOpen;
          delete details.dataset.syncingOpen;
        }
        const pulseEl = details.querySelector('.think-pulse');
        if (pulseEl) pulseEl.classList.toggle('hidden', !(isStreamingThis && !msg.content));
        const lblEl = details.querySelector('.think-label-text');
        if (lblEl && lblEl.textContent !== ts.thinkLabel) lblEl.textContent = ts.thinkLabel;

        const toolbar = details.querySelector('.think-toolbar');
        const showTimelineBtn = ts.segments.length > 1 || ts.counts.total >= 2;
        const toolbarSig = `${ts.segments.length > 1 ? 1 : 0}:${ts.isExpanded ? 1 : 0}:${showTimelineBtn ? 1 : 0}`;
        if (toolbar && toolbar.dataset.sig !== toolbarSig) {
          toolbar.dataset.sig = toolbarSig;
          toolbar.innerHTML = `
            ${ts.segments.length > 1 ? `<button type="button" class="think-mini-btn" data-think-latest="${index}" title="Scroll thinking box to latest round">Latest</button>` : ''}
            <button type="button" class="think-mini-btn" data-think-expand="${index}" title="Toggle tall inline thinking view">${ts.isExpanded ? 'Compact' : 'Expand'}</button>
            ${showTimelineBtn ? `<button type="button" class="think-mini-btn" data-open-think-inspector="${index}" title="Open full per-round Reasoning & Tool Timeline">Timeline</button>` : ''}
            <span class="think-chev" aria-hidden="true">▸</span>
          `;
        }

        const body = details.querySelector('.think-body');
        if (body) {
          const prevScrollTop = body.scrollTop;
          const multiSegMode =
            ts.segments.length > 1 ||
            Boolean(ts.segments[0]?.toolsSummary) ||
            (ts.segments[0]?.roundNum || 1) > 1;
          const curMode = multiSegMode ? 'multi' : 'single';
          if (body.dataset.mode !== curMode || body.children.length > ts.segments.length) {
            body.dataset.mode = curMode;
            body.innerHTML = renderThinkSegmentsInnerHtml(ts.segments);
          } else {
            ts.segments.forEach((seg, sIdx) => {
              let segEl = body.children[sIdx];
              const hdrKey = multiSegMode ? `${seg.label}|${seg.toolsSummary || ''}` : '';
              if (!segEl) {
                const tmp = document.createElement('div');
                tmp.innerHTML = renderThinkSegmentsInnerHtml([seg]);
                segEl = multiSegMode
                  ? (() => {
                      const wrap = document.createElement('div');
                      wrap.className = 'think-round-seg';
                      wrap.dataset.segIdx = String(sIdx);
                      wrap.dataset.hdrKey = hdrKey;
                      wrap.innerHTML = `
                        <div class="think-seg-hdr">
                          <span>${escapeHtml(seg.label)}</span>
                          ${seg.toolsSummary ? `<span class="think-seg-tools">→ ${escapeHtml(seg.toolsSummary)}</span>` : ''}
                        </div>
                        <div class="think-seg-text"></div>
                      `;
                      wrap.querySelector('.think-seg-text').textContent = seg.text;
                      return wrap;
                    })()
                  : tmp.firstElementChild;
                if (segEl) body.appendChild(segEl);
                return;
              }
              if (multiSegMode && segEl.dataset.hdrKey !== hdrKey) {
                segEl.dataset.hdrKey = hdrKey;
                let hdrEl = segEl.querySelector('.think-seg-hdr');
                if (!hdrEl) {
                  hdrEl = document.createElement('div');
                  hdrEl.className = 'think-seg-hdr';
                  segEl.prepend(hdrEl);
                }
                hdrEl.innerHTML = `
                  <span>${escapeHtml(seg.label)}</span>
                  ${seg.toolsSummary ? `<span class="think-seg-tools">→ ${escapeHtml(seg.toolsSummary)}</span>` : ''}
                `;
              }
              const txtEl = segEl.querySelector('.think-seg-text');
              if (txtEl && txtEl.textContent !== seg.text) {
                txtEl.textContent = seg.text;
              }
            });
          }
          if (ts.ui.thinkFollowBottom && isStreamingThis) {
            body.scrollTop = body.scrollHeight;
          } else {
            body.scrollTop = prevScrollTop;
          }
        }
      }
    }
  }

  // 2. Incremental tool-steps patching (only rebuilds when step list/signatures change, preserving open cards)
  const slotTools = row.querySelector('[data-slot="tools"]');
  if (slotTools) {
    const steps = Array.isArray(msg.tool_steps) ? msg.tool_steps : [];
    const pending = getPendingToolCalls(msg.tool_calls, steps);
    const stepsSig = `${ts.ui.showAllTools ? 1 : 0}:${ts.hasThink ? 1 : 0}:${pending.length}:${steps
      .map((s, i) => formatToolStepSummary(s, i).sig)
      .join('|')}`;
    if (slotTools.dataset.sig !== stepsSig) {
      slotTools.dataset.sig = stepsSig;
      slotTools.innerHTML = renderToolCallsHtml(msg.tool_calls, steps, msg, index);
    }
  }

  // 3. Content slot (only re-rendered when markdown content or prefill indicator changes)
  const slotContent = row.querySelector('[data-slot="content"]');
  if (slotContent) {
    const hasSteps = Boolean(msg.tool_steps && msg.tool_steps.length);
    const contentSig = `${isStreamingThis ? 1 : 0}:${ts.hasThink ? 1 : 0}:${hasSteps ? 1 : 0}:${msg.content || ''}`;
    if (slotContent.dataset.sig !== contentSig) {
      slotContent.dataset.sig = contentSig;
      slotContent.innerHTML = renderAssistantContentSlotHtml(msg, isStreamingThis, ts.hasThink);
    }
  }

  // 4. Banners & footer slots
  const slotBanners = row.querySelector('[data-slot="banners"]');
  if (slotBanners) {
    const bannerSig = `${isStreamingThis ? 1 : 0}:${msg.incomplete ? 1 : 0}:${msg.halt_reason || ''}:${msg.error || ''}:${Boolean(msg.content)}`;
    if (slotBanners.dataset.sig !== bannerSig) {
      slotBanners.dataset.sig = bannerSig;
      slotBanners.innerHTML = renderAssistantBannersHtml(msg, index, isStreamingThis);
    }
  }
  const slotFooter = row.querySelector('[data-slot="footer"]');
  if (slotFooter) {
    const footerHtml = renderAssistantFooterInnerHtml(msg, index, isStreamingThis);
    if (slotFooter.dataset.lastHtml !== footerHtml) {
      slotFooter.dataset.lastHtml = footerHtml;
      slotFooter.innerHTML = footerHtml;
    }
  }

  if (state.inspectorMsgIndex === index && !$('think-inspector-modal')?.classList.contains('hidden')) {
    renderThinkInspectorContent(false);
  }
}

function openThinkInspector(index) {
  const msg = state.activeConv?.messages?.[index];
  if (!msg || msg.role !== 'assistant') return;
  state.inspectorMsgIndex = index;
  $('think-inspector-modal')?.classList.remove('hidden');
  renderThinkInspectorContent(true);
}

function closeThinkInspector() {
  state.inspectorMsgIndex = null;
  $('think-inspector-modal')?.classList.add('hidden');
}

function renderThinkInspectorContent(scrollLatest = false) {
  const idx = state.inspectorMsgIndex;
  const msgs = state.activeConv?.messages || [];
  const msg = idx != null ? msgs[idx] : null;
  const modal = $('think-inspector-modal');
  if (!msg || !modal || modal.classList.contains('hidden')) return;

  const isLive = state.streaming && idx === msgs.length - 1;
  const segments = buildThinkingSegments(msg, isLive);
  const counts = summarizeToolStepsCounts(msg.tool_steps, msg.tool_rounds);
  const durStr = msg.think_ms ? `${(msg.think_ms / 1000).toFixed(1)}s total thinking` : 'Reasoning';
  $('think-inspector-title').textContent = isLive
    ? 'Reasoning & Tool Timeline (Live)'
    : 'Reasoning & Tool Timeline';
  $('think-inspector-sub').textContent = [
    durStr,
    `${segments.length} round${segments.length === 1 ? '' : 's'}`,
    counts.total ? `${counts.total} tool call${counts.total === 1 ? '' : 's'}` : '',
  ]
    .filter(Boolean)
    .join(' · ');

  const navEl = $('think-inspector-nav');
  if (navEl) {
    navEl.innerHTML = segments
      .map(
        (seg, sIdx) =>
          `<button type="button" class="think-nav-pill ${sIdx === segments.length - 1 ? 'active' : ''}" data-think-jump-seg="${sIdx}">R${seg.roundNum}${seg.tools?.length ? ` (${seg.tools.length})` : ''}</button>`,
      )
      .join('');
  }

  const bodyEl = $('think-inspector-body');
  if (!bodyEl) return;
  const wasNearBottom =
    bodyEl.scrollHeight - bodyEl.scrollTop - bodyEl.clientHeight < 60;
  const prevTop = bodyEl.scrollTop;

  if (!segments.length) {
    bodyEl.innerHTML = '<div class="muted">No thinking trace recorded for this turn yet.</div>';
    return;
  }

  bodyEl.innerHTML = segments
    .map((seg, sIdx) => {
      const chips = (seg.tools || [])
        .map((st, ti) => {
          const info = formatToolStepSummary(st, ti);
          const shortArg = info.argPreview ? ` ${info.argPreview.slice(0, 44)}` : '';
          return `<span class="think-tool-chip ${escapeHtml(info.st)}" title="${escapeHtml(info.argPreview || info.rawName)}">${escapeHtml(info.rawName + shortArg)} · ${escapeHtml(info.badgeText)}</span>`;
        })
        .join('');
      return `
        <section class="think-round-card" id="think-insp-seg-${sIdx}">
          <div class="think-round-card-hdr">
            <span>${escapeHtml(seg.label)}</span>
            <span class="muted">${seg.text.length.toLocaleString()} chars</span>
          </div>
          ${chips ? `<div class="think-round-chips">${chips}</div>` : ''}
          <pre class="think-round-pre">${escapeHtml(seg.text)}</pre>
        </section>
      `;
    })
    .join('');

  if (scrollLatest || (isLive && wasNearBottom)) {
    bodyEl.scrollTop = bodyEl.scrollHeight;
  } else {
    bodyEl.scrollTop = prevTop;
  }
}

function renderChatView(scrollToEnd = true) {
  const conv = state.activeConv;
  const msgs = conv?.messages || [];
  const welcome = $('welcome-view');
  const container = $('messages-container');

  if (!msgs.length) {
    welcome.classList.remove('hidden');
    container.classList.add('hidden');
    container.innerHTML = '';
    state.chatFollowBottom = true;
    updateScrollBottomBtn();
    return;
  }

  welcome.classList.add('hidden');
  container.classList.remove('hidden');
  container.innerHTML = '';
  msgs.forEach((m, idx) => {
    const isLastStreaming = state.streaming && idx === msgs.length - 1 && m.role === 'assistant';
    container.appendChild(buildMessageElement(m, idx, isLastStreaming));
  });
  if (scrollToEnd) scrollChatToBottom(true);
  else updateScrollBottomBtn();
}

function updateScrollBottomBtn() {
  const sc = $('chat-scroll');
  const btn = $('btn-scroll-bottom');
  if (!sc || !btn) return;
  const dist = Math.max(0, sc.scrollHeight - sc.scrollTop - sc.clientHeight);
  const pausedWhileLive = state.streaming && !state.chatFollowBottom && dist > 32;
  const showBtn = pausedWhileLive || dist >= 200;
  btn.classList.toggle('hidden', !showBtn);
  btn.classList.toggle('live-paused', pausedWhileLive);
  const liveLbl = $('scroll-live-lbl');
  if (liveLbl) liveLbl.classList.toggle('hidden', !pausedWhileLive);
}

function scrollChatToBottom(force = false, smooth = false) {
  const sc = $('chat-scroll');
  if (!sc) return;
  if (force) {
    state.chatFollowBottom = true;
  }
  if (!force && !state.chatFollowBottom) {
    updateScrollBottomBtn();
    return;
  }
  state.programmaticScrollUntil = performance.now() + 96;
  if (smooth) {
    sc.scrollTo({ top: sc.scrollHeight, behavior: 'smooth' });
  } else {
    sc.scrollTop = sc.scrollHeight;
  }
  updateScrollBottomBtn();
}

// ============================================================
// Payload Building & Streaming Inference
// ============================================================

function buildApiMessages(conv, limitCount = null) {
  const out = [];
  const sys = (conv.system_prompt || '').trim();
  if (sys) {
    out.push({ role: 'system', content: sys });
  }
  const sourceMsgs = limitCount == null ? conv.messages : conv.messages.slice(0, limitCount);
  for (const m of sourceMsgs) {
    if (m.role === 'user') {
      if (m.attachments && m.attachments.length) {
        const parts = [];
        for (const att of m.attachments) {
          if (isImageFile(att.mime_type, att.filename)) {
            parts.push({
              type: 'image_url',
              image_url: { file_id: att.file_id },
            });
          } else {
            const fobj = {
              file_id: att.file_id,
              filename: att.filename,
            };
            if (isPdfFile(att.mime_type, att.filename)) {
              if (att.pdf_mode) fobj.pdf_mode = att.pdf_mode;
              if (att.pages && att.pages.trim()) fobj.pages = att.pages.trim();
              if (att.max_visual_pages) fobj.max_visual_pages = Number(att.max_visual_pages);
            }
            parts.push({ type: 'file', file: fobj });
          }
        }
        if (m.content && m.content.trim()) {
          parts.push({ type: 'text', text: m.content });
        }
        out.push({ role: 'user', content: parts });
      } else {
        out.push({ role: 'user', content: m.content || '' });
      }
    } else if (m.role === 'assistant') {
      const hasRounds = Array.isArray(m.tool_rounds) && m.tool_rounds.length > 0;
      const haltedByLoop = m.halt_reason === 'loop_guard';
      if (hasRounds) {
        let emittedRounds = 0;
        for (const round of m.tool_rounds) {
          const results = Array.isArray(round.results) ? round.results : [];
          const allLoopGuardBlocked =
            results.length > 0 &&
            results.every((tr) => String(tr?.content || '').includes('LOOP GUARD]'));
          if (allLoopGuardBlocked) {
            continue;
          }
          const roundMsg = {
            role: 'assistant',
            content: round.content || '',
            tool_calls: round.tool_calls || [],
          };
          if (round.reasoning && !haltedByLoop) {
            roundMsg.reasoning_content = round.reasoning;
          }
          out.push(roundMsg);
          emittedRounds += 1;
          for (const tr of results) {
            out.push({
              role: 'tool',
              tool_call_id: tr.tool_call_id,
              name: tr.name,
              content: tr.content,
            });
          }
        }
        const stripped = stripUiArtifactsFromContent(m.content || '');
        const cleanContent = stripped.cleaned;
        const wasInterrupted = Boolean(m.error || m.incomplete || stripped.changed);
        if (!cleanContent && wasInterrupted) {
          if (emittedRounds > 0) {
            out.push({
              role: 'assistant',
              content: '[Previous turn disconnected before final summary; all tool outputs above completed.]',
            });
          }
          continue;
        }
        const obj = { role: 'assistant', content: cleanContent };
        if (!wasInterrupted && !haltedByLoop) {
          const synthReasoning = extractAssistantFinalReasoning(m);
          if (synthReasoning) {
            obj.reasoning_content = synthReasoning;
          }
        }
        out.push(obj);
        continue;
      }
      const stripped = stripUiArtifactsFromContent(m.content || '');
      const cleanContent = stripped.cleaned;
      const hasDirectCalls = m.tool_calls && m.tool_calls.length && !hasRounds;
      const wasInterrupted = Boolean(m.error || m.incomplete || stripped.changed);
      if (!cleanContent && !hasDirectCalls && wasInterrupted) {
        continue;
      }
      const obj = { role: 'assistant', content: cleanContent };
      if (!wasInterrupted && !haltedByLoop && m.reasoning) {
        obj.reasoning_content = m.reasoning;
      }
      if (hasDirectCalls) {
        obj.tool_calls = m.tool_calls;
      }
      out.push(obj);
    }
  }
  return out;
}

function extractAssistantFinalReasoning(msg) {
  if (!msg || typeof msg !== 'object') return '';
  if (typeof msg.final_reasoning === 'string' && msg.final_reasoning) {
    return msg.final_reasoning;
  }
  const rounds = Array.isArray(msg.tool_rounds) ? msg.tool_rounds : [];
  const full = String(msg.reasoning || '');
  if (!rounds.length || !full) return '';
  let cursor = 0;
  for (const r of rounds) {
    const rText = String(r?.reasoning || '');
    if (rText) {
      if (full.startsWith(rText, cursor)) {
        cursor += rText.length;
      } else {
        const foundAt = full.indexOf(rText, cursor);
        if (foundAt >= 0 && foundAt - cursor <= 8) {
          cursor = foundAt + rText.length;
        } else {
          return '';
        }
      }
      if (full.startsWith('\n\n', cursor)) {
        cursor += 2;
      } else if (full.startsWith('\r\n\r\n', cursor)) {
        cursor += 4;
      }
    }
  }
  return cursor < full.length ? full.slice(cursor) : '';
}

function activeOpenAiTools(settings, conv = state.activeConv) {
  const merged = [];
  const seen = new Set();
  for (const t of state.tools || []) {
    if (!t.enabled) continue;
    seen.add(t.name);
    merged.push({
      type: 'function',
      function: {
        name: t.name,
        description: t.description,
        parameters: t.parameters || { type: 'object', properties: {} },
      },
    });
  }
  // Include deferred MCP tools dynamically loaded during this conversation via `tool_search`
  if (Array.isArray(conv?.loaded_mcp_tools)) {
    for (const item of conv.loaded_mcp_tools) {
      const fnName = item?.function?.name || item?.name;
      if (fnName && !seen.has(fnName)) {
        seen.add(fnName);
        merged.push(item);
      }
    }
  }
  const rawTools = (settings.tools_json || '').trim();
  if (rawTools) {
    let parsedTools;
    try {
      parsedTools = JSON.parse(rawTools);
    } catch (e) {
      throw new Error(`Invalid Custom Tools JSON: ${e.message}`);
    }
    if (!Array.isArray(parsedTools)) {
      throw new Error('Custom Tools JSON must be an array of OpenAI tool definitions.');
    }
    for (const item of parsedTools) {
      const fnName = item?.function?.name || item?.name;
      if (fnName && !seen.has(fnName)) {
        seen.add(fnName);
        merged.push(item);
      }
    }
  }
  return merged;
}

function buildChatPayload(conv, limitCount = null) {
  const s = getSettings();
  const payload = {
    model: conv.model || state.status?.model || 'default',
    messages: buildApiMessages(conv, limitCount),
    stream: Boolean(s.stream),
    temperature: Number(s.temperature),
    max_tokens: Number(s.max_tokens),
    top_p: Number(s.top_p),
    top_k: Number(s.top_k),
    min_p: Number(s.min_p),
    presence_penalty: Number(s.presence_penalty),
    frequency_penalty: Number(s.frequency_penalty),
    repetition_penalty: Number(s.repetition_penalty),
    enable_thinking: Boolean(s.enable_thinking),
  };

  if (s.enable_thinking) {
    payload.reasoning_effort = s.reasoning_effort || 'high';
    if (Number(s.thinking_budget_tokens) > 0) {
      payload.thinking_budget_tokens = Number(s.thinking_budget_tokens);
    }
  } else {
    payload.reasoning_effort = 'off';
    payload.thinking_budget_tokens = 0;
  }

  if (s.spec_k !== '' && s.spec_k != null) {
    payload.spec_k = Number(s.spec_k);
  }

  if (s.stateful_kv) {
    payload.session_id = conv.session_id;
    payload.ephemeral = false;
    if (state.resetKvNextTurn) {
      payload.reset_session = true;
    }
  } else {
    payload.ephemeral = true;
  }

  // Response format / SchemaDfa
  if (s.response_format === 'json_object') {
    payload.response_format = { type: 'json_object' };
  } else if (s.response_format === 'compact_v1') {
    payload.compact_grammar = true;
  } else if (s.response_format === 'json_schema') {
    const raw = (s.json_schema || '').trim();
    if (!raw) throw new Error('JSON Schema response format requires a valid JSON schema.');
    let parsedSchema;
    try {
      parsedSchema = JSON.parse(raw);
    } catch (e) {
      throw new Error(`Invalid JSON Schema: ${e.message}`);
    }
    payload.response_format = {
      type: 'json_schema',
      json_schema: { name: 'response', schema: parsedSchema },
    };
  }

  // Enabled built-in + custom + loaded MCP tools + optional ad-hoc tools JSON
  const toolsList = activeOpenAiTools(s, conv);
  if (toolsList.length) {
    payload.tools = toolsList;
  }
  const convCwd = activeConversationCwd(conv);
  if (convCwd) {
    payload.cwd = convCwd;
  }

  return payload;
}

function setStreamingUi(active) {
  state.streaming = active;
  const btn = $('btn-send');
  btn.classList.toggle('streaming', active);
  btn.title = active ? 'Stop generation' : 'Send message (Enter)';
  btn.setAttribute('aria-label', active ? 'Stop generation' : 'Send message');
  $('icon-send').classList.toggle('hidden', active);
  $('icon-stop').classList.toggle('hidden', !active);
}

function stopGeneration() {
  const activeServerCid = state.activeServerTurnConvId;
  state.activeServerTurnConvId = null;
  if (activeServerCid) {
    fetch(`/v1/conversations/${encodeURIComponent(activeServerCid)}/turn/stop`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    }).catch(() => {});
  }
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
}

async function sendCurrentMessage() {
  if (state.streaming) {
    stopGeneration();
    return;
  }
  if (state.swappingModel) {
    toast('Wait for model hot-swap to finish.', 'info');
    return;
  }

  const input = $('chat-input');
  const text = input.value.trim();
  const pendingUploads = state.stagedAttachments.some((a) => a.uploading);
  if (pendingUploads) {
    toast('Wait for file upload to complete…', 'info');
    return;
  }
  const readyAtts = state.stagedAttachments.filter((a) => a.file_id && !a.error);
  if (!text && !readyAtts.length) return;

  if (!state.activeConv) state.activeConv = makeFreshConversation();
  const conv = state.activeConv;
  conv.model = state.status?.model || conv.model || 'default';

  const userMsg = {
    id: uid('msg'),
    role: 'user',
    content: text,
    attachments: readyAtts.map((a) => ({
      file_id: a.file_id,
      filename: a.filename,
      mime_type: a.mime_type,
      bytes: a.bytes,
      pdf_mode: a.isPdf ? a.pdf_mode : undefined,
      pages: a.isPdf && a.pages ? a.pages : undefined,
      max_visual_pages: a.isPdf ? a.max_visual_pages : undefined,
    })),
    created_at: Date.now(),
  };

  if (conv.messages.length === 0 || conv.title === 'New Conversation') {
    const titleSeed = text || readyAtts.map((a) => a.filename).join(', ');
    conv.title = titleSeed.replace(/\s+/g, ' ').slice(0, 68);
  }

  conv.messages.push(userMsg);
  input.value = '';
  autoResizeTextarea();
  state.stagedAttachments = [];
  renderAttachmentsTray();

  await runAssistantTurn(conv);
}

function normalizeBashCoreCommandJs(command) {
  let activeHeredoc = null;
  const kept = [];
  for (const rawLine of String(command || '').split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (activeHeredoc) {
      if (trimmed === activeHeredoc) {
        kept.push('__AIRIG_EOF__');
        activeHeredoc = null;
      } else {
        kept.push(trimmed);
      }
      continue;
    }
    if (!trimmed || trimmed.startsWith('#')) continue;
    let collapsed = trimmed.replace(/\s+/g, ' ');
    const hdMatch = /^(.*?)<<-?\s*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\2(.*)$/.exec(collapsed);
    if (hdMatch) {
      activeHeredoc = hdMatch[3];
      collapsed = `${hdMatch[1]}<<'__AIRIG_EOF__'${hdMatch[4]}`;
    }
    if (/^echo(?:\s+["']?[=\-\s]*["']?)?$/i.test(collapsed)) continue;
    kept.push(collapsed);
  }
  return kept.length ? kept.join(' ; ') : String(command || '').replace(/\s+/g, ' ').trim();
}

function isReadonlyBashCommandJs(cmd) {
  const s = String(cmd || '').trim();
  if (!s) return false;
  if (/`|\$\(|<<|>\(/.test(s)) return false;
  const cleanedRedirects = s
    .replace(/[12]?>&[12]\b/g, ' ')
    .replace(/(?:&|[12])?>\s*\/dev\/null\b/g, ' ');
  if (/(?:^|[^"'A-Za-z0-9_])>>?/.test(cleanedRedirects)) return false;
  const READONLY_VERBS = new Set([
    'cd', 'pwd', 'echo', 'printf', 'true', 'false', 'cat', 'head', 'tail', 'less', 'more',
    'nl', 'od', 'xxd', 'hexdump', 'strings', 'file', 'stat', 'wc', 'du', 'df', 'ls', 'tree',
    'realpath', 'readlink', 'dirname', 'basename', 'which', 'whereis', 'type', 'uname', 'id',
    'whoami', 'hostname', 'date', 'ps', 'pgrep', 'lsof', 'ss', 'free', 'vmstat', 'amd-smi',
    'grep', 'egrep', 'fgrep', 'rg', 'awk', 'gawk', 'mawk', 'cut', 'tr', 'sort', 'uniq', 'comm',
    'diff', 'cmp', 'jq', 'yq', 'column', 'fold', 'fmt', 'rev', 'tac', 'nm', 'objdump',
    'llvm-objdump', 'readelf', 'llvm-readelf', 'size', 'ldd', 'code-intel', 'sed', 'find', 'git',
  ]);
  const segs = cleanedRedirects.split(/(?:&&|\|\||[;|\n])/);
  let sawAny = false;
  for (const rawSeg of segs) {
    const seg = rawSeg.trim();
    if (!seg || seg.startsWith('#')) continue;
    const words = seg.split(/\s+/);
    let i = 0;
    while (i < words.length && (/^[A-Za-z_][A-Za-z0-9_]*=/.test(words[i]) || words[i] === 'time' || words[i] === 'env')) {
      i += 1;
    }
    if (i >= words.length) continue;
    sawAny = true;
    const verb = words[i].split('/').pop();
    if (!READONLY_VERBS.has(verb)) return false;
    const rest = words.slice(i + 1);
    if (verb === 'sed' && rest.some((a) => a === '-i' || a.startsWith('-i') || a.startsWith('--in-place'))) {
      return false;
    }
    if (verb === 'find' && rest.some((a) => /^-(?:delete|exec|execdir|ok|okdir|fls|fprint)/.test(a))) {
      return false;
    }
    if (verb === 'git') {
      const sub = rest.find((a) => !a.startsWith('-'));
      if (!/^(?:status|log|show|diff|grep|rev-parse|ls-files|ls-tree|cat-file|describe|shortlog|blame|reflog)$/.test(sub || '')) {
        return false;
      }
    }
  }
  return sawAny;
}

function isStateMutatingToolCallJs(name, parsedArgs) {
  const clean = String(name || '').replace(/^tools\./, '');
  if (clean === 'bash') {
    return !isReadonlyBashCommandJs(parsedArgs?.command || '');
  }
  return (
    ['edit', 'write', 'subagent', 'codemode', 'update_state'].includes(clean) ||
    clean.startsWith('mcp__')
  );
}

function canonicalToolCallSignature(name, parsedArgs) {
  const clean = String(name || '').replace(/^tools\./, '');
  if (clean === 'bash' && typeof parsedArgs?.command === 'string') {
    return `bash:${normalizeBashCoreCommandJs(parsedArgs.command)}`;
  }
  const canonicalArgs = JSON.stringify(
    Object.keys(parsedArgs && typeof parsedArgs === 'object' ? parsedArgs : {})
      .sort()
      .reduce((acc, k) => {
        acc[k] = parsedArgs[k];
        return acc;
      }, {}),
  );
  return `${clean}:${canonicalArgs}`;
}

function isTransientNetworkError(err) {
  if (!err || err.name === 'AbortError') return false;
  if (err.transient === true) return true;
  if (err instanceof TypeError) return true;
  const msg = String(err.message || '');
  return /network|failed to fetch|load failed|connection|econnreset|eof|stream interrupted/i.test(msg);
}

async function waitUntilVisibleAndOnline(signal, maxHiddenWaitMs = 600_000) {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
  const deadline = Date.now() + maxHiddenWaitMs;
  while (
    Date.now() < deadline &&
    ((typeof document !== 'undefined' && document.visibilityState === 'hidden') ||
      (typeof navigator !== 'undefined' && navigator.onLine === false))
  ) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(cleanupAndResolve, 1000);
      function cleanup() {
        clearTimeout(timer);
        if (typeof document !== 'undefined') {
          document.removeEventListener('visibilitychange', cleanupAndResolve);
        }
        if (typeof window !== 'undefined') {
          window.removeEventListener('online', cleanupAndResolve);
        }
        if (signal) signal.removeEventListener('abort', onAbort);
      }
      function cleanupAndResolve() {
        cleanup();
        resolve();
      }
      function onAbort() {
        cleanup();
        reject(new DOMException('Aborted', 'AbortError'));
      }
      if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', cleanupAndResolve, { once: true });
      }
      if (typeof window !== 'undefined') {
        window.addEventListener('online', cleanupAndResolve, { once: true });
      }
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
    });
  }
}

function applyServerMessageSnapshot(targetMsg, snapMsg) {
  if (!targetMsg || !snapMsg || typeof snapMsg !== 'object') return;
  for (const k of [
    'id',
    'role',
    'model',
    'content',
    'reasoning',
    'final_reasoning',
    'tool_calls',
    'tool_steps',
    'tool_rounds',
    'stats',
    'usage',
    'think_ms',
    'incomplete',
    'halt_reason',
    'in_progress',
    'compacted',
    'error',
    'created_at',
  ]) {
    if (k in snapMsg) {
      targetMsg[k] = snapMsg[k];
    }
  }
  if (!('error' in snapMsg)) {
    delete targetMsg.error;
  }
  if (!('halt_reason' in snapMsg)) {
    delete targetMsg.halt_reason;
  }
  if (!('final_reasoning' in snapMsg)) {
    delete targetMsg.final_reasoning;
  }
  if (!('compacted' in snapMsg)) {
    delete targetMsg.compacted;
  }
}

async function consumeServerTurnSseResponse(res, conv, asstMsg, scheduleUpdate) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let sawTerminal = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payloadStr = line.slice(5).trim();
      if (!payloadStr) continue;
      if (payloadStr === '[DONE]') {
        sawTerminal = true;
        continue;
      }
      let pkt;
      try {
        pkt = JSON.parse(payloadStr);
      } catch {
        continue;
      }
      if (pkt.type === 'snapshot' && pkt.message) {
        applyServerMessageSnapshot(asstMsg, pkt.message);
        scheduleUpdate();
      } else if (pkt.type === 'delta') {
        if (typeof pkt.reasoning_delta === 'string' && pkt.reasoning_delta) {
          asstMsg.reasoning = (asstMsg.reasoning || '') + pkt.reasoning_delta;
        }
        if (typeof pkt.content_delta === 'string' && pkt.content_delta) {
          asstMsg.content = (asstMsg.content || '') + pkt.content_delta;
        }
        if (typeof pkt.think_ms === 'number') {
          asstMsg.think_ms = pkt.think_ms;
        }
        scheduleUpdate();
      } else if (pkt.type === 'done' && pkt.message) {
        if (
          Array.isArray(pkt.conversation_messages) &&
          pkt.conversation_messages.length >= conv.messages.length
        ) {
          conv.messages.splice(0, conv.messages.length, ...pkt.conversation_messages);
        }
        const targetAsst =
          (Number.isInteger(pkt.asst_index) && conv.messages[pkt.asst_index]) ||
          conv.messages[conv.messages.length - 1] ||
          asstMsg;
        applyServerMessageSnapshot(targetAsst, pkt.message);
        if (Array.isArray(pkt.loaded_mcp_tools) && pkt.loaded_mcp_tools.length) {
          if (!Array.isArray(conv.loaded_mcp_tools)) conv.loaded_mcp_tools = [];
          for (const def of pkt.loaded_mcp_tools) {
            const fn = def?.function?.name;
            if (fn && !conv.loaded_mcp_tools.some((d) => d?.function?.name === fn)) {
              conv.loaded_mcp_tools.push(def);
            }
          }
        }
        sawTerminal = true;
        scheduleUpdate();
      } else if (pkt.type === 'completed' && pkt.conversation) {
        const remoteMsgs = pkt.conversation.messages;
        if (Array.isArray(remoteMsgs) && remoteMsgs.length) {
          conv.messages = remoteMsgs;
          healConversationMessages(conv);
          const latest = conv.messages[conv.messages.length - 1];
          if (latest && latest.role === 'assistant') {
            applyServerMessageSnapshot(asstMsg, latest);
          }
        }
        sawTerminal = true;
        scheduleUpdate();
      }
    }
  }
  return sawTerminal;
}

async function streamOrReconnectServerTurn(conv, initialFetchFn, asstMsg, ac, scheduleUpdate) {
  state.activeServerTurnConvId = conv.id;
  let startedOnServer = false;
  let reconnectAttempt = 0;

  while (!ac.signal.aborted) {
    try {
      if (startedOnServer || reconnectAttempt > 0) {
        await waitUntilVisibleAndOnline(ac.signal);
      }
      const res = !startedOnServer
        ? await initialFetchFn()
        : await fetch(`/v1/conversations/${encodeURIComponent(conv.id)}/turn/stream`, {
            method: 'GET',
            cache: 'no-store',
            signal: ac.signal,
          });

      if (res.status === 401) {
        await refreshAuthStatus();
        throw new Error('Passkey session expired — please sign in again.');
      }
      if (!res.ok) {
        let errMsg = `HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          errMsg = errJson.error?.message || errJson.error || errMsg;
        } catch {
          // ignore
        }
        const httpErr = new Error(errMsg);
        if (res.status >= 502 && res.status <= 504) httpErr.transient = true;
        throw httpErr;
      }

      startedOnServer = true;
      state.resetKvNextTurn = false;
      const finished = await consumeServerTurnSseResponse(res, conv, asstMsg, scheduleUpdate);
      if (finished) {
        return;
      }
      // SSE stream ended before `[DONE]` (for example mobile screen lock or proxy timeout) —
      // the turn continues running on the server; wait for visibility/network and re-attach!
      reconnectAttempt += 1;
      await waitUntilVisibleAndOnline(ac.signal);
      await sleepAbortable(Math.min(4000, 800 * reconnectAttempt), ac.signal);
    } catch (err) {
      if (ac.signal.aborted || err?.name === 'AbortError') {
        throw err;
      }
      if (isTransientNetworkError(err)) {
        reconnectAttempt += 1;
        // Wait while mobile tab is backgrounded/offline so we do not burn retries into offline void.
        await waitUntilVisibleAndOnline(ac.signal);
        if (!startedOnServer && reconnectAttempt > 4) {
          throw err;
        }
        if (startedOnServer && reconnectAttempt > 20) {
          throw err;
        }
        if (reconnectAttempt === 1) {
          toast('Reconnecting to active background turn…', 'info', 2600);
        }
        await sleepAbortable(Math.min(4000, 900 * reconnectAttempt), ac.signal);
        continue;
      }
      throw err;
    }
  }
}

function resolveClientMaxToolRounds(rawVal) {
  if (rawVal === 0 || rawVal === '0') return 0;
  const parsed = Number(rawVal);
  if (!Number.isFinite(parsed) || parsed < 0) return 256;
  return Math.min(1024, Math.floor(parsed));
}

function createAssistantStreamUpdater(conv, asstIndex) {
  let rafScheduled = false;
  return () => {
    if (rafScheduled) return;
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      if (state.activeConv !== conv) return;
      const msg = conv.messages?.[asstIndex];
      if (!msg) return;
      const container = $('messages-container');
      if (!container) return;
      const existing = container.children[asstIndex];
      if (existing && existing.dataset.msgIndex === String(asstIndex)) {
        patchAssistantMessageDom(existing, msg, asstIndex, state.streaming);
      } else {
        renderChatView(false);
      }
      scrollChatToBottom(false);
    });
  };
}

function finalizeAssistantStreamDom(conv, asstIndex) {
  if (state.activeConv !== conv) return;
  const msg = conv.messages?.[asstIndex];
  const container = $('messages-container');
  const existing = container?.children?.[asstIndex];
  if (msg && existing && existing.dataset.msgIndex === String(asstIndex)) {
    patchAssistantMessageDom(existing, msg, asstIndex, false);
    updateScrollBottomBtn();
  } else {
    renderChatView(false);
  }
}

async function attachToRunningServerTurn(conv) {
  if (!conv || state.streaming || !Array.isArray(conv.messages) || !conv.messages.length) return;
  const asstIndex = conv.messages.length - 1;
  const asstMsg = conv.messages[asstIndex];
  if (!asstMsg || asstMsg.role !== 'assistant') return;

  setStreamingUi(true);
  renderChatView(true);
  const ac = new AbortController();
  state.abortController = ac;
  const scheduleUpdate = createAssistantStreamUpdater(conv, asstIndex);
  try {
    await streamOrReconnectServerTurn(
      conv,
      () =>
        fetch(`/v1/conversations/${encodeURIComponent(conv.id)}/turn/stream`, {
          method: 'GET',
          cache: 'no-store',
          signal: ac.signal,
        }),
      asstMsg,
      ac,
      scheduleUpdate,
    );
  } catch (err) {
    if (err?.name !== 'AbortError') {
      asstMsg.error = err.message;
      asstMsg.incomplete = true;
    }
  } finally {
    state.activeServerTurnConvId = null;
    state.abortController = null;
    setStreamingUi(false);
    finalizeAssistantStreamDom(conv, asstIndex);
    await saveConversation(conv);
    pollStatus();
  }
}

function sleepAbortable(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      if (signal) signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
  });
}

async function executeToolWithRetry(name, parsedArgs, signal, cwd = '') {
  const maxAttempts = 2;
  let lastErr = null;
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      const reqBody = { name, arguments: parsedArgs };
      if (cwd) reqBody.cwd = cwd;
      const tRes = await fetch('/v1/tools/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqBody),
        signal,
      });
      if (tRes.status === 401) {
        await refreshAuthStatus();
        return {
          ok: false,
          output: `Tool error (${name}): Passkey session expired — please sign in again.`,
          duration_ms: 0,
          truncated: false,
        };
      }
      return await tRes.json().catch(() => ({
        ok: false,
        output: `HTTP ${tRes.status} executing ${name}`,
        duration_ms: 0,
        truncated: false,
      }));
    } catch (err) {
      if (err?.name === 'AbortError' || signal?.aborted) throw err;
      lastErr = err;
      if (attempt + 1 < maxAttempts && isTransientNetworkError(err)) {
        await sleepAbortable(1000, signal);
        continue;
      }
    }
  }
  return {
    ok: false,
    output: `Tool error (${name}): network error (${lastErr?.message || 'failed to reach /v1/tools/execute'})`,
    duration_ms: 0,
    truncated: false,
  };
}

async function runAssistantTurn(conv, opts = {}) {
  const isResume =
    Number.isInteger(opts.resumeIndex) &&
    opts.resumeIndex >= 0 &&
    opts.resumeIndex < conv.messages.length &&
    conv.messages[opts.resumeIndex]?.role === 'assistant';

  let basePayload;
  try {
    basePayload = buildChatPayload(conv, isResume ? opts.resumeIndex : null);
  } catch (err) {
    toast(err.message, 'error', 4500);
    return;
  }

  if (opts.liveThinking === 'off') {
    basePayload.enable_thinking = false;
    basePayload.reasoning_effort = 'off';
    basePayload.thinking_budget_tokens = 0;
  } else if (opts.liveThinking === 'minimal') {
    basePayload.enable_thinking = true;
    basePayload.reasoning_effort = 'minimal';
    basePayload.thinking_budget_tokens = 128;
  }

  let asstMsg;
  let asstIndex;
  const recentToolSigs = [];
  let initialBlockedDupRounds = 0;
  const liveMessages = [...basePayload.messages];

  if (isResume) {
    asstIndex = opts.resumeIndex;
    asstMsg = conv.messages[asstIndex];
    if (!Array.isArray(asstMsg.tool_steps)) asstMsg.tool_steps = [];
    if (!Array.isArray(asstMsg.tool_rounds)) asstMsg.tool_rounds = [];
    asstMsg.content = '';
    asstMsg.tool_calls = [];
    asstMsg.incomplete = false;
    delete asstMsg.halt_reason;
    delete asstMsg.final_reasoning;
    delete asstMsg.error;
    let trailingBlocked = 0;
    const roundBlockStats = new Map();
    for (const st of asstMsg.tool_steps) {
      const cleanName = String(st?.name || '').replace(/^tools\./, '');
      const isLg = String(st?.output || '').includes('LOOP GUARD]');
      if (st?.round > 0) {
        const prev = roundBlockStats.get(st.round) || { total: 0, lg: 0 };
        prev.total += 1;
        if (isLg) prev.lg += 1;
        roundBlockStats.set(st.round, prev);
      }
      if (cleanName && st?.status === 'ok') {
        if (isStateMutatingToolCallJs(cleanName, st.arguments || {})) {
          recentToolSigs.length = 0;
        }
        const sig = canonicalToolCallSignature(cleanName, st.arguments || {});
        if (!recentToolSigs.includes(sig)) {
          if (recentToolSigs.length >= 24) recentToolSigs.shift();
          recentToolSigs.push(sig);
        }
      }
    }
    const orderedRounds = Array.from(roundBlockStats.entries()).sort((a, b) => a[0] - b[0]);
    for (let i = orderedRounds.length - 1; i >= 0; i -= 1) {
      const [, rs] = orderedRounds[i];
      if (rs.total > 0 && rs.lg === rs.total) trailingBlocked += 1;
      else break;
    }
    initialBlockedDupRounds = Math.min(1, trailingBlocked);
    for (const r of asstMsg.tool_rounds) {
      const roundMsg = {
        role: 'assistant',
        content: r.content || '',
        tool_calls: r.tool_calls || [],
      };
      if (r.reasoning) roundMsg.reasoning_content = r.reasoning;
      liveMessages.push(roundMsg);
      for (const tr of r.results || []) {
        liveMessages.push({
          role: 'tool',
          tool_call_id: tr.tool_call_id,
          name: tr.name,
          content: tr.content,
        });
      }
    }
  } else {
    asstMsg = {
      id: uid('msg'),
      role: 'assistant',
      model: state.status?.model || conv.model || 'AI-Rig',
      content: '',
      reasoning: '',
      tool_calls: [],
      tool_steps: [],
      tool_rounds: [],
      stats: null,
      usage: null,
      think_ms: 0,
      incomplete: false,
      created_at: Date.now(),
    };
    conv.messages.push(asstMsg);
    asstIndex = conv.messages.length - 1;
  }
  opts.liveHooks?.onAssistantMessageCreated?.(asstMsg.id);

  const uiForTurn = getUiMsgState(asstMsg, asstIndex);
  uiForTurn.thinkFollowBottom = true;
  setStreamingUi(true);
  renderChatView(true);
  scrollChatToBottom(true);

  const ac = new AbortController();
  state.abortController = ac;
  const thinkStart = { t: null };
  const scheduleUpdate = createAssistantStreamUpdater(conv, asstIndex);

  const configuredMaxRounds = resolveClientMaxToolRounds(state.toolsSettings?.max_tool_rounds);
  const effectiveMaxRounds = configuredMaxRounds === 0 ? 2048 : configuredMaxRounds;
  const priorRoundsCount = Array.isArray(asstMsg.tool_rounds) ? asstMsg.tool_rounds.length : 0;
  const MAX_STREAM_RETRIES = 2;
  const turnCwd = activeConversationCwd(conv);
  const registeredToolNames = new Set((state.tools || []).map((t) => t.name));
  if (Array.isArray(conv.loaded_mcp_tools)) {
    for (const lt of conv.loaded_mcp_tools) {
      const fnName = lt?.function?.name || lt?.name;
      if (fnName) registeredToolNames.add(fnName);
    }
  }
  const isServerExecutableTool = (rawName) => {
    const clean = String(rawName || '').replace(/^tools\./, '');
    return registeredToolNames.has(clean) || clean.startsWith('mcp__');
  };
  let blockedDupRounds = initialBlockedDupRounds;
  let toolRoundsExecuted = 0;
  let forceSynthesis = false;
  let haltReason = null;
  let lastCleanReasoning = asstMsg.reasoning || '';

  try {
    // Use server-persisted background turn execution for standard chat turns so mobile
    // screen locks, tab switches, and Wi-Fi/LTE handoffs never kill multi-round agent work.
    const hasClientOnlyAdhocTools = Boolean((getSettings().tools_json || '').trim());
    if (!opts.liveHooks && !hasClientOnlyAdhocTools && basePayload.stream) {
      const serverPayload = {
        ...basePayload,
        messages: liveMessages,
      };
      if (isResume) {
        delete serverPayload.reset_session;
      }
      await streamOrReconnectServerTurn(
        conv,
        () =>
          fetch(`/v1/conversations/${encodeURIComponent(conv.id)}/turn`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              conversation: conv,
              payload: serverPayload,
              asst_index: asstIndex,
              max_tool_rounds: configuredMaxRounds,
            }),
            signal: ac.signal,
          }),
        asstMsg,
        ac,
        scheduleUpdate,
      );
      return;
    }

    for (let round = 0; round <= effectiveMaxRounds + 2; round += 1) {
      let roundContent = '';
      let roundReasoning = '';
      let roundToolCalls = [];
      const reasoningSnap = asstMsg.reasoning || '';
      const thinkMsSnap = asstMsg.think_ms || 0;
      const thinkStartSnap = thinkStart.t;

      for (let attempt = 0; attempt <= MAX_STREAM_RETRIES; attempt += 1) {
        roundContent = '';
        roundReasoning = '';
        roundToolCalls = [];
        let roundHasReasoning = false;
        const payload = {
          ...basePayload,
          messages: liveMessages,
        };
        if (forceSynthesis || blockedDupRounds > 0) {
          payload.antiloop_streak = forceSynthesis || blockedDupRounds >= 2 ? 2 : 1;
        }
        if (blockedDupRounds > 0 && !forceSynthesis && payload.enable_thinking) {
          if (!payload.thinking_budget_tokens || payload.thinking_budget_tokens > 1024) {
            payload.thinking_budget_tokens = 1024;
          }
        }
        if (forceSynthesis) {
          payload.stop = ['<｜DSML｜', '<tool_call>', '<function='];
          if (payload.enable_thinking) {
            payload.thinking_budget_tokens = 384;
          }
        }
        if (round > 0 || attempt > 0 || isResume) {
          delete payload.reset_session;
        }

        try {
          const res = await fetch('/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal: ac.signal,
          });

          if (res.status === 401) {
            await refreshAuthStatus();
            throw new Error('Passkey session expired — please sign in again.');
          }

          if (!res.ok) {
            let errMsg = `HTTP ${res.status}`;
            try {
              const errJson = await res.json();
              errMsg = errJson.error?.message || errJson.error || errMsg;
            } catch {
              // ignore
            }
            const httpErr = new Error(errMsg);
            if (res.status >= 502 && res.status <= 504) httpErr.transient = true;
            throw httpErr;
          }

          state.resetKvNextTurn = false;

          if (!payload.stream) {
            const data = await res.json();
            const choice = data.choices?.[0]?.message || {};
            roundContent = choice.content || '';
            if (choice.reasoning_content) {
              roundReasoning = choice.reasoning_content;
              asstMsg.reasoning += (asstMsg.reasoning ? '\n\n' : '') + choice.reasoning_content;
            }
            if (Array.isArray(choice.tool_calls)) roundToolCalls = choice.tool_calls;
            asstMsg.content = roundContent;
            asstMsg.tool_calls = roundToolCalls;
            asstMsg.usage = data.usage || null;
            asstMsg.stats = data.airig_stats || null;
            if (data.model) asstMsg.model = data.model;
            scheduleUpdate();
          } else {
            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            const toolCallMap = new Map();
            let sawFinish = false;

            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              buffer += decoder.decode(value, { stream: true });
              const lines = buffer.split(/\r?\n/);
              buffer = lines.pop() || '';

              for (const rawLine of lines) {
                const line = rawLine.trim();
                if (!line.startsWith('data:')) continue;
                const payloadStr = line.slice(5).trim();
                if (!payloadStr) continue;
                if (payloadStr === '[DONE]') {
                  sawFinish = true;
                  continue;
                }
                let chunk;
                try {
                  chunk = JSON.parse(payloadStr);
                } catch {
                  continue;
                }
                if (chunk.model) asstMsg.model = chunk.model;
                const choice0 = chunk.choices?.[0];
                if (choice0?.finish_reason != null) {
                  sawFinish = true;
                }
                const delta = choice0?.delta;
                if (delta) {
                  if (typeof delta.reasoning_content === 'string' && delta.reasoning_content) {
                    if (thinkStart.t == null) thinkStart.t = performance.now();
                    if (!roundHasReasoning && asstMsg.reasoning && !asstMsg.reasoning.endsWith('\n')) {
                      asstMsg.reasoning += '\n\n';
                    }
                    roundHasReasoning = true;
                    roundReasoning += delta.reasoning_content;
                    asstMsg.reasoning += delta.reasoning_content;
                    asstMsg.think_ms = thinkMsSnap + (performance.now() - thinkStart.t);
                  }
                  if (typeof delta.content === 'string' && delta.content) {
                    if (thinkStart.t != null && asstMsg.think_ms === thinkMsSnap) {
                      asstMsg.think_ms = thinkMsSnap + (performance.now() - thinkStart.t);
                    }
                    roundContent += delta.content;
                    asstMsg.content = roundContent;
                  }
                  if (Array.isArray(delta.tool_calls)) {
                    for (const tc of delta.tool_calls) {
                      const key = tc.index ?? toolCallMap.size;
                      const prev = toolCallMap.get(key) || {
                        id: tc.id || uid('call'),
                        type: tc.type || 'function',
                        function: { name: '', arguments: '' },
                      };
                      if (tc.id) prev.id = tc.id;
                      if (tc.function?.name) prev.function.name += tc.function.name;
                      if (tc.function?.arguments) prev.function.arguments += tc.function.arguments;
                      toolCallMap.set(key, prev);
                    }
                    roundToolCalls = Array.from(toolCallMap.values());
                    asstMsg.tool_calls = roundToolCalls;
                  }
                }
                if (chunk.usage) asstMsg.usage = chunk.usage;
                if (chunk.airig_stats) asstMsg.stats = chunk.airig_stats;
                if (opts.liveHooks) {
                  if (delta?.reasoning_content) {
                    opts.liveHooks.onReasoningUpdate?.(asstMsg.reasoning);
                  }
                  if (delta?.content || chunk.airig_stats) {
                    opts.liveHooks.onContentUpdate?.(asstMsg.content, asstMsg.stats);
                  }
                }
                scheduleUpdate();
              }
            }

            if (!sawFinish) {
              const eofErr = new Error('SSE stream interrupted before completion');
              eofErr.transient = true;
              throw eofErr;
            }
          }
          // Round completed cleanly — update clean checkpoint and exit retry loop.
          lastCleanReasoning = asstMsg.reasoning || '';
          thinkStart.t = null;
          break;
        } catch (roundErr) {
          if (
            attempt < MAX_STREAM_RETRIES &&
            !ac.signal.aborted &&
            isTransientNetworkError(roundErr)
          ) {
            asstMsg.reasoning = reasoningSnap;
            asstMsg.think_ms = thinkMsSnap;
            thinkStart.t = thinkStartSnap;
            asstMsg.content = '';
            asstMsg.tool_calls = [];
            scheduleUpdate();
            toast(
              `Connection interrupted — retrying automatically (${attempt + 1}/${MAX_STREAM_RETRIES})…`,
              'info',
              3200,
            );
            await waitUntilVisibleAndOnline(ac.signal);
            await sleepAbortable(1500 * (attempt + 1), ac.signal);
            continue;
          }
          throw roundErr;
        }
      }

      // Check whether any returned tool calls are executable by our unified server registry or MCP manager
      const executable = roundToolCalls.filter((tc) =>
        isServerExecutableTool(tc.function?.name || '')
      );
      if (!executable.length || forceSynthesis) {
        asstMsg.tool_calls = [];
        asstMsg.incomplete = Boolean(forceSynthesis);
        if (!forceSynthesis && roundReasoning) {
          asstMsg.final_reasoning = roundReasoning;
        } else {
          delete asstMsg.final_reasoning;
        }
        if (haltReason) asstMsg.halt_reason = haltReason;
        break;
      }

      const normalizedCalls = roundToolCalls.map((tc) => ({
        id: tc.id || uid('call'),
        type: 'function',
        function: {
          name: String(tc.function?.name || '').replace(/^tools\./, ''),
          arguments:
            typeof tc.function?.arguments === 'string'
              ? tc.function.arguments
              : JSON.stringify(tc.function?.arguments || {}),
        },
      }));

      // Execute each tool call via /v1/tools/execute and feed results back to the model
      const roundResults = [];
      let roundBlockedCount = 0;
      let roundHadAnySuccess = false;
      for (const tc of normalizedCalls) {
        let parsedArgs = {};
        try {
          parsedArgs = tc.function.arguments ? JSON.parse(tc.function.arguments) : {};
        } catch {
          parsedArgs = { raw: tc.function.arguments };
        }
        const callSig = canonicalToolCallSignature(tc.function.name, parsedArgs);
        const step = {
          id: tc.id,
          name: tc.function.name,
          round: priorRoundsCount + toolRoundsExecuted + 1,
          arguments_raw: tc.function.arguments,
          arguments: parsedArgs,
          status: 'running',
          output: '',
          duration_ms: 0,
          truncated: false,
        };
        asstMsg.tool_steps.push(step);
        scheduleUpdate();

        let execOut = '';
        if (recentToolSigs.includes(callSig)) {
          roundBlockedCount += 1;
          step.status = 'error';
          step.output = `[AI-RIG WEB LOOP GUARD] Blocked duplicate '${tc.function.name}' call with identical arguments. Do NOT repeat the same call — synthesize existing tool output or invoke a different tool/target.`;
          execOut = step.output;
        } else if (isServerExecutableTool(tc.function.name)) {
          const tData = await executeToolWithRetry(tc.function.name, parsedArgs, ac.signal, turnCwd);
          step.status = tData.ok ? 'ok' : 'error';
          step.output = tData.output || '';
          step.duration_ms = tData.duration_ms || 0;
          step.truncated = Boolean(tData.truncated);
          step.metadata = tData.metadata || null;
          execOut = step.output;
          if (tData.ok) {
            roundHadAnySuccess = true;
            if (isStateMutatingToolCallJs(tc.function.name, parsedArgs)) {
              recentToolSigs.length = 0;
            }
            if (recentToolSigs.length >= 24) recentToolSigs.shift();
            recentToolSigs.push(callSig);
            // Dynamically activate deferred MCP tools returned by `tool_search` for subsequent rounds!
            if (
              tc.function.name === 'tool_search' &&
              Array.isArray(tData.metadata?.loaded_definitions)
            ) {
              if (!Array.isArray(conv.loaded_mcp_tools)) conv.loaded_mcp_tools = [];
              if (!Array.isArray(basePayload.tools)) basePayload.tools = [];
              for (const def of tData.metadata.loaded_definitions) {
                const fnName = def?.function?.name;
                if (!fnName) continue;
                registeredToolNames.add(fnName);
                if (!conv.loaded_mcp_tools.some((d) => d?.function?.name === fnName)) {
                  conv.loaded_mcp_tools.push(def);
                }
                if (!basePayload.tools.some((d) => d?.function?.name === fnName)) {
                  basePayload.tools.push(def);
                }
              }
            }
          }
        } else {
          step.status = 'error';
          step.output = `Tool '${tc.function.name}' is not registered on the server.`;
          execOut = step.output;
        }
        scheduleUpdate();
        roundResults.push({
          tool_call_id: tc.id,
          name: tc.function.name,
          content: execOut,
        });
      }

      toolRoundsExecuted += 1;
      if (normalizedCalls.length > 0 && roundBlockedCount === normalizedCalls.length) {
        blockedDupRounds += 1;
      } else if (roundBlockedCount > 0) {
        if (blockedDupRounds >= 1 && roundBlockedCount * 2 >= normalizedCalls.length) {
          blockedDupRounds += 1;
        }
      } else if (roundHadAnySuccess) {
        blockedDupRounds = 0;
      }

      if (toolRoundsExecuted >= effectiveMaxRounds && roundResults.length > 0) {
        forceSynthesis = true;
        haltReason = configuredMaxRounds === 0 ? 'safety_ceiling' : 'max_rounds';
        roundResults[roundResults.length - 1].content +=
          `\n\n[AI-RIG NOTICE: Reached automatic tool round checkpoint (${toolRoundsExecuted}/${effectiveMaxRounds}). Do not invoke any tool on this step; write a concise checkpoint summary of completed actions, current state, and next action.]`;
      } else if (blockedDupRounds >= 3 && roundResults.length > 0) {
        forceSynthesis = true;
        haltReason = 'loop_guard';
        roundResults[roundResults.length - 1].content +=
          '\n\n[AI-RIG NOTICE: Repeated duplicate tool calls paused. Do not invoke any tool on this step; write a concise summary using existing tool output.]';
      }

      asstMsg.tool_rounds.push({
        reasoning: roundReasoning,
        content: roundContent,
        tool_calls: normalizedCalls,
        results: roundResults,
      });
      const roundAsstMsg = {
        role: 'assistant',
        content: roundContent || '',
        tool_calls: normalizedCalls,
      };
      if (roundReasoning) roundAsstMsg.reasoning_content = roundReasoning;
      liveMessages.push(roundAsstMsg);
      for (const r of roundResults) {
        liveMessages.push({
          role: 'tool',
          tool_call_id: r.tool_call_id,
          name: r.name,
          content: r.content,
        });
      }
      // Clear intermediate content so the final answer renders cleanly beneath tool cards
      asstMsg.content = '';
      asstMsg.tool_calls = [];
      scheduleUpdate();
    }
  } catch (err) {
    if (!(asstMsg.reasoning || '').trim() && lastCleanReasoning) {
      asstMsg.reasoning = lastCleanReasoning;
    }
    asstMsg.incomplete = true;
    asstMsg.in_progress = false;
    if (err.name === 'AbortError') {
      toast('Generation stopped', 'info', 2000);
    } else {
      // Store error on dedicated `asstMsg.error` field so UI renders a recoverable banner
      // without poisoning `asstMsg.content` for future LLM turns!
      asstMsg.error = err.message || 'Turn interrupted';
      toast(`Inference error: ${asstMsg.error}`, 'error', 5000);
    }
  } finally {
    state.activeServerTurnConvId = null;
    state.abortController = null;
    setStreamingUi(false);
    finalizeAssistantStreamDom(conv, asstIndex);
    opts.liveHooks?.onFinish?.(asstMsg.content, asstMsg.stats);
    await saveConversation(conv);
    pollStatus();
  }
}

async function uploadLiveMediaBlob(blob, filename, purpose = 'user_data', durationSec = null) {
  const form = new FormData();
  form.append('file', blob, filename);
  form.append('purpose', purpose);
  const res = await fetch('/v1/files', { method: 'POST', body: form });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Upload failed (${res.status})`);
  refreshFileLibrary();
  return {
    file_id: data.id,
    filename: data.filename || filename,
    mime_type: data.mime_type || blob.type || 'application/octet-stream',
    bytes: data.bytes || blob.size || 0,
    duration_sec: durationSec,
  };
}

async function attachAssistantVoiceClip(msgId, clip) {
  const conv = state.activeConv;
  if (!conv || !Array.isArray(conv.messages)) return;
  const msg = conv.messages.find((m) => m.id === msgId);
  if (!msg) return;
  msg.voice_clip = clip;
  renderChatView(false);
  await saveConversation(conv);
}

function stopChatMessageReplay() {
  if (state.replayAudioEl) {
    try {
      state.replayAudioEl.pause();
    } catch {
      // ignore
    }
    state.replayAudioEl = null;
  }
  if (window.speechSynthesis && state.replayingMsgIndex !== null) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
  if (state.replayingMsgIndex !== null) {
    state.replayingMsgIndex = null;
    renderChatView(false);
  }
}

async function toggleReplayChatMessage(index) {
  if (state.replayingMsgIndex === index) {
    stopChatMessageReplay();
    return;
  }
  stopChatMessageReplay();
  const msg = state.activeConv?.messages?.[index];
  if (!msg) return;

  state.replayingMsgIndex = index;
  renderChatView(false);

  const onEnded = () => {
    if (state.replayingMsgIndex === index) {
      state.replayingMsgIndex = null;
      state.replayAudioEl = null;
      renderChatView(false);
    }
  };

  // 1. Archived exact WAV turn replay (`/v1/files/{id}/content`)
  if (msg.voice_clip?.file_id) {
    const audio = new Audio(`/v1/files/${encodeURIComponent(msg.voice_clip.file_id)}/content`);
    state.replayAudioEl = audio;
    audio.onended = onEnded;
    audio.onerror = () => {
      toast('Stored audio clip unavailable', 'error', 2800);
      onEnded();
    };
    await audio.play().catch((err) => {
      toast(`Audio replay blocked: ${err.message}`, 'error', 3200);
      onEnded();
    });
    return;
  }

  // 2. On-demand TTS replay for text messages
  const cleanText = cleanMarkdownForSpeech(msg.content || '');
  if (!cleanText) {
    onEnded();
    return;
  }
  const voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
  if (voices && voices.length > 0 && !String(liveController?.getPreferredServerVoice() || '').startsWith('voice_')) {
    const utt = new SpeechSynthesisUtterance(cleanText);
    utt.rate = liveController?.getPreferredSpeed() || 1.05;
    utt.onend = onEnded;
    utt.onerror = onEnded;
    window.speechSynthesis.speak(utt);
    return;
  }
  if (state.status?.audio?.tts_enabled) {
    try {
      const res = await fetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: cleanText.slice(0, 2200),
          voice: liveController?.getPreferredServerVoice() || 'slt',
          speed: liveController?.getPreferredSpeed() || 1.05,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      state.replayAudioEl = audio;
      audio.onended = () => {
        URL.revokeObjectURL(url);
        onEnded();
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        onEnded();
      };
      await audio.play();
      return;
    } catch (err) {
      toast(`Voice replay failed: ${err.message}`, 'error', 3500);
    }
  }
  onEnded();
}

async function runLiveConversationTurn({
  text,
  attachment,
  userVoiceClip,
  liveThinking,
  onAssistantMessageCreated,
  onContentUpdate,
  onReasoningUpdate,
  onFinish,
}) {
  if (state.swappingModel) {
    throw new Error('Model hot-swap in progress.');
  }
  if (!state.activeConv) {
    state.activeConv = makeFreshConversation();
  }
  const conv = state.activeConv;
  conv.model = state.status?.model || conv.model || 'default';

  // Ensure new live conversations include concise spoken-dialogue guidance from Turn 0 so KV prefix never resets
  if (conv.messages.length === 0) {
    const baseSys = (conv.system_prompt || DEFAULT_SYSTEM_PROMPT).trim();
    if (!baseSys.includes('[Live Voice & Vision Session]')) {
      conv.system_prompt = `${baseSys}\n\n[Live Voice & Vision Session] The user is speaking aloud in real time and may include live camera or screen frames. Respond naturally, directly, and concisely in spoken prose (1-4 short sentences unless asked for detail or code).`;
      $('param-system').value = conv.system_prompt;
    }
  }

  const userMsg = {
    id: uid('msg'),
    role: 'user',
    content: text,
    attachments: attachment ? [attachment] : [],
    voice_clip: userVoiceClip || undefined,
    created_at: Date.now(),
  };

  if (conv.messages.length === 0 || conv.title === 'New Conversation') {
    conv.title = `Live: ${text.replace(/\s+/g, ' ').slice(0, 60)}`;
  }

  conv.messages.push(userMsg);
  await runAssistantTurn(conv, {
    liveThinking,
    liveHooks: {
      onAssistantMessageCreated,
      onContentUpdate,
      onReasoningUpdate,
      onFinish,
    },
  });
}

// ============================================================
// Message Actions: Resume, Regenerate, Edit, Fork (with CoW /v1/swarm/fork)
// ============================================================

async function resumeAssistantAt(index) {
  if (state.streaming || !state.activeConv) return;
  const conv = state.activeConv;
  const msg = conv.messages[index];
  if (!msg || msg.role !== 'assistant' || index !== conv.messages.length - 1) return;
  await runAssistantTurn(conv, { resumeIndex: index });
}

async function regenerateAt(index) {
  if (state.streaming || !state.activeConv) return;
  const conv = state.activeConv;
  conv.messages = conv.messages.slice(0, index);
  state.resetKvNextTurn = true;
  await saveConversation(conv, { allowTruncate: true });
  await runAssistantTurn(conv);
}

function editUserMessage(index) {
  if (state.streaming || !state.activeConv) return;
  const conv = state.activeConv;
  const msg = conv.messages[index];
  if (!msg || msg.role !== 'user') return;
  $('chat-input').value = msg.content || '';
  autoResizeTextarea();
  if (msg.attachments && msg.attachments.length) {
    state.stagedAttachments = msg.attachments.map((a) => ({
      tempId: uid('att'),
      file_id: a.file_id,
      filename: a.filename,
      mime_type: a.mime_type || '',
      bytes: a.bytes || 0,
      isImage: isImageFile(a.mime_type, a.filename),
      isPdf: isPdfFile(a.mime_type, a.filename),
      pdf_mode: a.pdf_mode || 'hybrid',
      pages: a.pages || '',
      max_visual_pages: a.max_visual_pages || 16,
      previewUrl: isImageFile(a.mime_type, a.filename)
        ? `/v1/files/${encodeURIComponent(a.file_id)}/content`
        : null,
      uploading: false,
      error: null,
    }));
    renderAttachmentsTray();
  }
  conv.messages = conv.messages.slice(0, index);
  state.resetKvNextTurn = true;
  saveConversation(conv, { allowTruncate: true });
  renderChatView();
  $('chat-input').focus();
}

async function forkFromMessage(index) {
  if (state.streaming || !state.activeConv) return;
  const src = state.activeConv;
  const forked = makeFreshConversation(src.model);
  forked.title = `${src.title} (Fork)`;
  forked.system_prompt = src.system_prompt;
  forked.settings = { ...src.settings };
  forked.messages = JSON.parse(JSON.stringify(src.messages.slice(0, index + 1)));

  // If forking from the tail of a live stateful KV session, invoke AI-Rig's sub-ms CoW fork!
  let cowInfo = '';
  if (index === src.messages.length - 1 && src.settings?.stateful_kv && state.online) {
    try {
      const res = await fetch('/v1/swarm/fork', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          parent_session_id: src.session_id,
          child_session_id: forked.session_id,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        cowInfo = ` (CoW KV fork in ${data.fork_latency_us} µs)`;
      }
    } catch {
      // ignore; will prefill normally
    }
  }

  state.activeConv = forked;
  state.resetKvNextTurn = !cowInfo;
  await saveConversation(forked);
  syncParamsUiFromConv();
  renderChatView();
  toast(`Branched conversation${cowInfo}`, 'ok', 3200);
}

// ============================================================
// Export / Import Conversations
// ============================================================

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportActiveMarkdown() {
  const c = state.activeConv;
  if (!c || !c.messages.length) {
    toast('Nothing to export yet.', 'info');
    return;
  }
  const lines = [`# ${c.title}\n`, `- Model: \`${c.model || 'unknown'}\``, `- Exported: ${new Date().toISOString()}\n`];
  if (c.system_prompt) lines.push(`## System Prompt\n\n${c.system_prompt}\n`);
  for (const m of c.messages) {
    lines.push(`## ${m.role === 'user' ? 'User' : 'Assistant'}\n`);
    if (m.reasoning) lines.push(`<details><summary>Reasoning</summary>\n\n${m.reasoning}\n\n</details>\n`);
    if (m.content) lines.push(`${m.content}\n`);
  }
  const safe = (c.title || 'chat').replace(/[^a-z0-9_-]+/gi, '_').slice(0, 48);
  downloadBlob(`${safe}.md`, lines.join('\n'), 'text/markdown;charset=utf-8');
}

function exportActiveJson() {
  const c = state.activeConv;
  if (!c || !c.messages.length) {
    toast('Nothing to export yet.', 'info');
    return;
  }
  const safe = (c.title || 'chat').replace(/[^a-z0-9_-]+/gi, '_').slice(0, 48);
  downloadBlob(`${safe}.json`, JSON.stringify(c, null, 2), 'application/json;charset=utf-8');
}

async function importConversationFile(file) {
  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    const conv = makeFreshConversation(parsed.model || null);
    conv.title = parsed.title || file.name.replace(/\.json$/i, '');
    conv.system_prompt = parsed.system_prompt || '';
    conv.settings = { ...DEFAULT_SETTINGS, ...(parsed.settings || {}) };
    conv.messages = Array.isArray(parsed.messages) ? parsed.messages : [];
    state.activeConv = conv;
    await saveConversation(conv);
    syncParamsUiFromConv();
    renderChatView();
    toast(`Imported "${conv.title}"`, 'ok');
  } catch (err) {
    toast(`Import failed: ${err.message}`, 'error');
  }
}

// ============================================================
// Textarea Auto-Resize & Lightbox
// ============================================================

function autoResizeTextarea() {
  const ta = $('chat-input');
  ta.style.height = 'auto';
  ta.style.height = `${Math.min(200, Math.max(28, ta.scrollHeight))}px`;
}

function openLightbox(src, name) {
  $('lightbox-img').src = src;
  $('lightbox-title').textContent = name || 'Preview';
  $('lightbox-download').href = src;
  $('lightbox-download').download = name || 'image';
  $('lightbox-modal').classList.remove('hidden');
}

function closeLightbox() {
  $('lightbox-modal').classList.add('hidden');
  $('lightbox-img').removeAttribute('src');
}

// ============================================================
// Event Wiring & PWA Registration
// ============================================================

function setupEvents() {
  $('btn-toggle-sidebar').addEventListener('click', toggleSidebar);
  $('btn-close-sidebar').addEventListener('click', closeAllOverlays);
  $('btn-toggle-params').addEventListener('click', () => toggleParamsDrawer());
  $('btn-close-params').addEventListener('click', () => toggleParamsDrawer(false));
  $('drawer-backdrop').addEventListener('click', closeAllOverlays);
  $('btn-new-chat').addEventListener('click', startNewChat);

  document.querySelectorAll('[data-workspace-view]').forEach((btn) => {
    btn.addEventListener('click', () => setWorkspaceView(btn.dataset.workspaceView));
  });
  $('btn-sidebar-dashboard')?.addEventListener('click', () => {
    setWorkspaceView('dashboard');
  });
  $('btn-welcome-dashboard')?.addEventListener('click', () => {
    setWorkspaceView('dashboard');
  });
  $('btn-open-dashboard-from-hw')?.addEventListener('click', () => {
    $('hw-popover').classList.add('hidden');
    setWorkspaceView('dashboard', 'overview');
  });

  $('btn-theme').addEventListener('click', () => {
    applyTheme(state.prefs.theme === 'dark' ? 'light' : 'dark');
  });

  // Sidebar tabs (Chats / Files)
  document.querySelectorAll('[data-sidebar-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.sidebarTab;
      document.querySelectorAll('[data-sidebar-tab]').forEach((b) => {
        const active = b.dataset.sidebarTab === target;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
      });
      $('sidebar-panel-chats').classList.toggle('active', target === 'chats');
      $('sidebar-panel-files').classList.toggle('active', target === 'files');
      if (target === 'files') refreshFileLibrary();
    });
  });

  $('chat-search').addEventListener('input', renderConversationList);

  // Conversation list delegation
  $('conv-list').addEventListener('click', async (e) => {
    const pinBtn = e.target.closest('[data-conv-pin]');
    if (pinBtn) {
      e.stopPropagation();
      const id = pinBtn.dataset.convPin;
      const isCur = state.activeConv?.id === id;
      let conv = isCur ? state.activeConv : null;
      if (!conv) {
        const r = await fetch(`/v1/conversations/${encodeURIComponent(id)}`).catch(() => null);
        conv = r && r.ok ? await r.json() : readLocalConvCache()[id];
      }
      if (conv) {
        conv.pinned = !conv.pinned;
        await saveConversation(conv);
      }
      return;
    }

    const renBtn = e.target.closest('[data-conv-rename]');
    if (renBtn) {
      e.stopPropagation();
      const id = renBtn.dataset.convRename;
      const curSummary = state.summaries.find((s) => s.id === id);
      const next = prompt('Rename conversation:', curSummary?.title || '');
      if (next && next.trim()) {
        let conv = state.activeConv?.id === id ? state.activeConv : null;
        if (!conv) {
          const r = await fetch(`/v1/conversations/${encodeURIComponent(id)}`).catch(() => null);
          conv = r && r.ok ? await r.json() : readLocalConvCache()[id];
        }
        if (conv) {
          conv.title = next.trim();
          await saveConversation(conv);
        }
      }
      return;
    }

    const delBtn = e.target.closest('[data-conv-del]');
    if (delBtn) {
      e.stopPropagation();
      await deleteConversation(delBtn.dataset.convDel);
      return;
    }

    const row = e.target.closest('[data-conv-id]');
    if (row) await loadConversationById(row.dataset.convId);
  });

  // Files library delegation
  $('btn-upload-library').addEventListener('click', () => {
    const picker = $('file-picker');
    picker.dataset.mode = 'library';
    picker.click();
  });
  $('btn-refresh-files').addEventListener('click', refreshFileLibrary);
  $('file-library-list').addEventListener('click', async (e) => {
    const img = e.target.closest('[data-lightbox-src]');
    if (img) {
      openLightbox(img.dataset.lightboxSrc, img.dataset.lightboxName);
      return;
    }
    const attachBtn = e.target.closest('[data-attach-stored]');
    if (attachBtn) {
      stageExistingStoredFile(attachBtn.dataset.attachStored);
      return;
    }
    const delBtn = e.target.closest('[data-delete-stored]');
    if (delBtn) {
      const fid = delBtn.dataset.deleteStored;
      try {
        const res = await fetch(`/v1/files/${encodeURIComponent(fid)}`, { method: 'DELETE' });
        if (res.ok) {
          state.stagedAttachments = state.stagedAttachments.filter((a) => a.file_id !== fid);
          renderAttachmentsTray();
          await refreshFileLibrary();
          toast('File deleted from local store', 'info', 2000);
        }
      } catch (err) {
        toast(`Delete failed: ${err.message}`, 'error');
      }
    }
  });

  // Import / Clear recent
  $('btn-import-chat').addEventListener('click', () => $('import-file-input').click());
  $('import-file-input').addEventListener('change', (e) => {
    const f = e.target.files?.[0];
    if (f) importConversationFile(f);
    e.target.value = '';
  });
  $('btn-clear-unpinned').addEventListener('click', async () => {
    if (!confirm('Clear all unpinned recent conversations?')) return;
    const cache = readLocalConvCache();
    for (const [k, v] of Object.entries(cache)) {
      if (!v.pinned) delete cache[k];
    }
    writeLocalConvCache(cache);
    try {
      await fetch('/v1/conversations', { method: 'DELETE' });
    } catch {
      // ignore offline
    }
    await fetchConversationList();
    if (state.activeConv && !state.activeConv.pinned) startNewChat();
    toast('Cleared unpinned conversations', 'info');
  });

  // Model & Hardware Popovers
  $('btn-model-menu').addEventListener('click', (e) => {
    e.stopPropagation();
    $('hw-popover').classList.add('hidden');
    const pop = $('model-popover');
    const willOpen = pop.classList.contains('hidden');
    pop.classList.toggle('hidden', !willOpen);
    $('btn-model-menu').setAttribute('aria-expanded', String(willOpen));
  });
  $('model-options').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-model-id]');
    if (btn) hotSwapModel(btn.dataset.modelId);
  });

  $('btn-hw-popover').addEventListener('click', (e) => {
    e.stopPropagation();
    $('model-popover').classList.add('hidden');
    $('hw-popover').classList.toggle('hidden');
  });
  $('btn-release-all-kv').addEventListener('click', async () => {
    try {
      const res = await fetch('/v1/swarm/release', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ all: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Release failed');
      toast(`Released ${data.released_count} KV session(s)`, 'ok');
      pollStatus();
    } catch (err) {
      toast(`KV release failed: ${err.message}`, 'error');
    }
  });

  document.addEventListener('click', (e) => {
    if (!e.target.closest('#model-picker')) {
      $('model-popover').classList.add('hidden');
      $('btn-model-menu').setAttribute('aria-expanded', 'false');
    }
    if (!e.target.closest('.hw-wrap')) {
      $('hw-popover').classList.add('hidden');
    }
  });

  // Starter cards
  document.querySelectorAll('.starter-card').forEach((card) => {
    card.addEventListener('click', () => {
      if (card.dataset.presetJson === '1') {
        const s = getSettings();
        s.response_format = 'json_object';
        syncParamsUiFromConv();
      }
      $('chat-input').value = card.dataset.prompt || '';
      autoResizeTextarea();
      $('chat-input').focus();
    });
  });

  // Composer input & attachments
  const chatInput = $('chat-input');
  chatInput.addEventListener('input', autoResizeTextarea);
  chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendCurrentMessage();
    }
  });
  chatInput.addEventListener('paste', (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = items
      .filter((it) => it.kind === 'file')
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length) {
      e.preventDefault();
      uploadAndStageFiles(files, true);
    }
  });

  $('btn-send').addEventListener('click', sendCurrentMessage);
  $('btn-attach').addEventListener('click', () => {
    const picker = $('file-picker');
    picker.dataset.mode = 'compose';
    picker.click();
  });
  $('file-picker').addEventListener('change', (e) => {
    const attach = e.target.dataset.mode !== 'library';
    if (e.target.files?.length) uploadAndStageFiles(e.target.files, attach);
    e.target.value = '';
  });

  $('attachments-tray').addEventListener('click', (e) => {
    const rm = e.target.closest('[data-att-remove]');
    if (rm) {
      state.stagedAttachments = state.stagedAttachments.filter(
        (a) => a.tempId !== rm.dataset.attRemove
      );
      renderAttachmentsTray();
      return;
    }
    const img = e.target.closest('[data-lightbox-src]');
    if (img) openLightbox(img.dataset.lightboxSrc, img.dataset.lightboxName);
  });
  $('attachments-tray').addEventListener('change', (e) => {
    if (e.target.dataset.attPdfMode) {
      const att = state.stagedAttachments.find((a) => a.tempId === e.target.dataset.attPdfMode);
      if (att) att.pdf_mode = e.target.value;
    }
  });
  $('attachments-tray').addEventListener('input', (e) => {
    if (e.target.dataset.attPages) {
      const att = state.stagedAttachments.find((a) => a.tempId === e.target.dataset.attPages);
      if (att) att.pages = e.target.value;
    }
  });

  // Drag & drop anywhere on window
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) {
      dragDepth += 1;
      $('drop-overlay').classList.remove('hidden');
    }
  });
  window.addEventListener('dragover', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) e.preventDefault();
  });
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) $('drop-overlay').classList.add('hidden');
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    $('drop-overlay').classList.add('hidden');
    if (e.dataTransfer?.files?.length) {
      uploadAndStageFiles(e.dataTransfer.files, true);
    }
  });

  // Chat canvas actions (copy code, copy msg, edit, regen, fork, lightbox)
  $('messages-container').addEventListener('click', async (e) => {
    const copyCodeBtn = e.target.closest('[data-copy-code]');
    if (copyCodeBtn) {
      const raw = decodeURIComponent(copyCodeBtn.dataset.copyCode || '');
      await navigator.clipboard.writeText(raw).catch(() => {});
      const sp = copyCodeBtn.querySelector('span');
      if (sp) {
        sp.textContent = 'Copied!';
        setTimeout(() => {
          sp.textContent = 'Copy';
        }, 1400);
      }
      return;
    }
    const lb = e.target.closest('[data-lightbox-src]');
    if (lb) {
      openLightbox(lb.dataset.lightboxSrc, lb.dataset.lightboxName);
      return;
    }
    const replayBtn = e.target.closest('[data-msg-replay]');
    if (replayBtn) {
      await toggleReplayChatMessage(Number(replayBtn.dataset.msgReplay));
      return;
    }
    const cloneBtn = e.target.closest('[data-msg-clone]');
    if (cloneBtn) {
      const msg = state.activeConv?.messages[Number(cloneBtn.dataset.msgClone)];
      if (msg?.voice_clip?.file_id && liveController) {
        const name = prompt('Voice Profile name for this recorded turn:', 'My Voice');
        if (name && name.trim()) {
          try {
            const prof = await liveController.enrollVoiceFromStoredFile(
              msg.voice_clip.file_id,
              name.trim(),
              msg.content || ''
            );
            toast(`Enrolled voice profile "${prof.name}" (${prof.duration_sec.toFixed(1)}s @ 24 kHz)`, 'ok', 3600);
          } catch (err) {
            toast(`Voice enrollment failed: ${err.message}`, 'error', 4200);
          }
        }
      }
      return;
    }
    const copyMsg = e.target.closest('[data-msg-copy]');
    if (copyMsg) {
      const msg = state.activeConv?.messages[Number(copyMsg.dataset.msgCopy)];
      if (msg) {
        await navigator.clipboard.writeText(msg.content || '').catch(() => {});
        toast('Copied message to clipboard', 'ok', 1600);
      }
      return;
    }
    const editBtn = e.target.closest('[data-msg-edit]');
    if (editBtn) {
      editUserMessage(Number(editBtn.dataset.msgEdit));
      return;
    }
    const resumeBtn = e.target.closest('[data-msg-resume]');
    if (resumeBtn) {
      await resumeAssistantAt(Number(resumeBtn.dataset.msgResume));
      return;
    }
    const regenBtn = e.target.closest('[data-msg-regen]');
    if (regenBtn) {
      await regenerateAt(Number(regenBtn.dataset.msgRegen));
      return;
    }
    const forkBtn = e.target.closest('[data-msg-fork]');
    if (forkBtn) {
      await forkFromMessage(Number(forkBtn.dataset.msgFork));
      return;
    }
    const thinkLatestBtn = e.target.closest('[data-think-latest]');
    if (thinkLatestBtn) {
      e.preventDefault();
      e.stopPropagation();
      const idx = Number(thinkLatestBtn.dataset.thinkLatest);
      const msg = state.activeConv?.messages?.[idx];
      if (msg) {
        const ui = getUiMsgState(msg, idx);
        ui.thinkOpen = true;
        ui.thinkManual = true;
        ui.thinkFollowBottom = true;
        const row = $('messages-container')?.children?.[idx];
        const details = row?.querySelector('details.think-box');
        if (details && !details.open) {
          details.dataset.syncingOpen = '1';
          details.open = true;
          delete details.dataset.syncingOpen;
        }
        const body = row?.querySelector('.think-body');
        if (body) body.scrollTop = body.scrollHeight;
      }
      return;
    }
    const thinkExpandBtn = e.target.closest('[data-think-expand]');
    if (thinkExpandBtn) {
      e.preventDefault();
      e.stopPropagation();
      const idx = Number(thinkExpandBtn.dataset.thinkExpand);
      const msg = state.activeConv?.messages?.[idx];
      if (msg) {
        const ui = getUiMsgState(msg, idx);
        ui.thinkExpanded = !ui.thinkExpanded;
        ui.thinkOpen = true;
        ui.thinkManual = true;
        const row = $('messages-container')?.children?.[idx];
        if (row) patchAssistantMessageDom(row, msg, idx, state.streaming && idx === state.activeConv.messages.length - 1);
      }
      return;
    }
    const openInspBtn = e.target.closest('[data-open-think-inspector]');
    if (openInspBtn) {
      e.preventDefault();
      e.stopPropagation();
      openThinkInspector(Number(openInspBtn.dataset.openThinkInspector));
      return;
    }
    const toggleToolsBtn = e.target.closest('[data-toggle-all-tools]');
    if (toggleToolsBtn) {
      e.preventDefault();
      const idx = Number(toggleToolsBtn.dataset.toggleAllTools);
      const msg = state.activeConv?.messages?.[idx];
      if (msg) {
        const ui = getUiMsgState(msg, idx);
        ui.showAllTools = !ui.showAllTools;
        const row = $('messages-container')?.children?.[idx];
        if (row) patchAssistantMessageDom(row, msg, idx, state.streaming && idx === state.activeConv.messages.length - 1);
      }
    }
  });

  // Persist user-toggled <details> states (thinking accordion & individual tool cards)
  $('messages-container').addEventListener(
    'toggle',
    (e) => {
      const target = e.target;
      if (!(target instanceof HTMLDetailsElement)) return;
      if (target.dataset.syncingOpen === '1') return;
      const row = target.closest('.msg-row');
      if (!row) return;
      const idx = Number(row.dataset.msgIndex);
      const msg = state.activeConv?.messages?.[idx];
      if (!msg) return;
      const ui = getUiMsgState(msg, idx);
      if (target.classList.contains('think-box')) {
        ui.thinkManual = true;
        ui.thinkOpen = target.open;
      } else if (target.classList.contains('tool-step-card')) {
        const key = target.dataset.stepKey;
        if (!key) return;
        if (target.open) {
          ui.openStepKeys.add(key);
          ui.closedRunningStepKeys.delete(key);
        } else {
          ui.openStepKeys.delete(key);
          ui.closedRunningStepKeys.add(key);
        }
      }
    },
    true,
  );

  // Track inner `.think-body` scroll position so reading upward inside thinking never snaps back down
  $('messages-container').addEventListener(
    'scroll',
    (e) => {
      const target = e.target;
      if (!(target instanceof HTMLElement) || !target.classList.contains('think-body')) return;
      const idx = Number(target.dataset.thinkBody);
      const msg = state.activeConv?.messages?.[idx];
      if (!msg) return;
      const ui = getUiMsgState(msg, idx);
      const dist = target.scrollHeight - target.scrollTop - target.clientHeight;
      ui.thinkFollowBottom = dist <= 32;
    },
    { capture: true, passive: true },
  );

  // Scroll to bottom button visibility & unhijackable user-scroll intent tracking
  const chatScroll = $('chat-scroll');
  chatScroll.addEventListener(
    'wheel',
    (e) => {
      if (e.deltaY < -1) {
        state.chatFollowBottom = false;
        const thinkBody = e.target?.closest?.('.think-body');
        if (thinkBody) {
          const idx = Number(thinkBody.dataset.thinkBody);
          const msg = state.activeConv?.messages?.[idx];
          if (msg) getUiMsgState(msg, idx).thinkFollowBottom = false;
        }
        updateScrollBottomBtn();
      }
    },
    { passive: true },
  );
  chatScroll.addEventListener(
    'touchstart',
    (e) => {
      state.lastTouchY = e.touches?.[0]?.clientY ?? null;
    },
    { passive: true },
  );
  chatScroll.addEventListener(
    'touchmove',
    (e) => {
      const y = e.touches?.[0]?.clientY;
      if (y == null) return;
      if (state.lastTouchY != null && y - state.lastTouchY > 6) {
        state.chatFollowBottom = false;
        const thinkBody = e.target?.closest?.('.think-body');
        if (thinkBody) {
          const idx = Number(thinkBody.dataset.thinkBody);
          const msg = state.activeConv?.messages?.[idx];
          if (msg) getUiMsgState(msg, idx).thinkFollowBottom = false;
        }
        updateScrollBottomBtn();
      }
      state.lastTouchY = y;
    },
    { passive: true },
  );
  chatScroll.addEventListener(
    'pointerdown',
    (e) => {
      if (e.target === chatScroll && e.offsetX >= chatScroll.clientWidth - 18) {
        state.chatFollowBottom = false;
        updateScrollBottomBtn();
      }
    },
    { passive: true },
  );
  chatScroll.addEventListener(
    'scroll',
    () => {
      if (performance.now() >= state.programmaticScrollUntil) {
        const dist = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight;
        if (dist > 48) state.chatFollowBottom = false;
        else if (dist <= 16) state.chatFollowBottom = true;
      }
      updateScrollBottomBtn();
    },
    { passive: true },
  );
  $('btn-scroll-bottom').addEventListener('click', () => scrollChatToBottom(true, true));

  // Reasoning & Tool Timeline Inspector modal controls
  $('btn-close-think-inspector')?.addEventListener('click', closeThinkInspector);
  $('think-inspector-modal')?.addEventListener('click', (e) => {
    if (e.target === $('think-inspector-modal')) closeThinkInspector();
  });
  $('btn-think-inspector-latest')?.addEventListener('click', () => {
    const body = $('think-inspector-body');
    if (body) body.scrollTop = body.scrollHeight;
  });
  $('btn-think-inspector-copy')?.addEventListener('click', async () => {
    const idx = state.inspectorMsgIndex;
    const msg = idx != null ? state.activeConv?.messages?.[idx] : null;
    if (msg?.reasoning) {
      await navigator.clipboard.writeText(msg.reasoning).catch(() => {});
      toast('Copied full reasoning trace to clipboard', 'ok', 1800);
    }
  });
  $('think-inspector-nav')?.addEventListener('click', (e) => {
    const pill = e.target.closest('[data-think-jump-seg]');
    if (!pill) return;
    const sIdx = Number(pill.dataset.thinkJumpSeg);
    const card = $(`think-insp-seg-${sIdx}`);
    if (card) {
      card.scrollIntoView({ behavior: 'smooth', block: 'start' });
      document.querySelectorAll('#think-inspector-nav .think-nav-pill').forEach((b) => {
        b.classList.toggle('active', b === pill);
      });
    }
  });

  // Composer quick pills
  $('quick-effort').addEventListener('change', (e) => {
    const v = e.target.value;
    const s = getSettings();
    if (v === 'off') {
      s.enable_thinking = false;
      s.reasoning_effort = 'off';
    } else {
      s.enable_thinking = true;
      s.reasoning_effort = v;
    }
    syncParamsUiFromConv();
  });
  $('pill-format-active').addEventListener('click', () => toggleParamsDrawer(true));
  $('pill-tools-active').addEventListener('click', () => toggleParamsDrawer(true));

  // Parameter Drawer bindings
  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      Object.assign(getSettings(), p);
      syncParamsUiFromConv();
      toast(`Applied ${btn.textContent} preset`, 'ok', 1800);
    });
  });

  $('btn-save-defaults').addEventListener('click', () => {
    if (!state.activeConv) return;
    state.prefs.defaultSystemPrompt = state.activeConv.system_prompt || '';
    state.prefs.defaultSettings = { ...DEFAULT_SETTINGS, ...(state.activeConv.settings || {}) };
    savePrefs();
    toast('Saved system prompt & parameters as default for new chats', 'ok', 2600);
  });

  $('btn-reset-params').addEventListener('click', () => {
    if (!state.activeConv) return;
    state.activeConv.system_prompt = DEFAULT_SYSTEM_PROMPT;
    state.activeConv.settings = { ...DEFAULT_SETTINGS };
    state.prefs.defaultSystemPrompt = DEFAULT_SYSTEM_PROMPT;
    state.prefs.defaultSettings = { ...DEFAULT_SETTINGS };
    savePrefs();
    state.resetKvNextTurn = true;
    syncParamsUiFromConv();
    toast('Parameters & default system prompt reset', 'info', 2000);
  });

  $('system-template').addEventListener('change', (e) => {
    const tpl = SYSTEM_TEMPLATES[e.target.value];
    if (tpl && state.activeConv) {
      state.activeConv.system_prompt = tpl;
      $('param-system').value = tpl;
      state.resetKvNextTurn = true;
      if (state.activeConv.messages.length) saveConversation(state.activeConv);
    }
    e.target.value = '';
  });

  $('param-system').addEventListener('input', (e) => {
    if (!state.activeConv) return;
    state.activeConv.system_prompt = e.target.value;
    state.resetKvNextTurn = true;
  });

  bindSliderPair('param-temp', 'num-temp', 'temperature');
  bindSliderPair('param-max-tokens', 'num-max-tokens', 'max_tokens', (v) => parseInt(v, 10));
  bindSliderPair('param-top-p', 'num-top-p', 'top_p');
  bindSliderPair('param-top-k', 'num-top-k', 'top_k', (v) => parseInt(v, 10));
  bindSliderPair('param-min-p', 'num-min-p', 'min_p');
  bindSliderPair('param-presence', 'num-presence', 'presence_penalty');
  bindSliderPair('param-frequency', 'num-frequency', 'frequency_penalty');
  bindSliderPair('param-repetition', 'num-repetition', 'repetition_penalty');

  document.querySelectorAll('[data-max-tok]').forEach((chip) => {
    chip.addEventListener('click', () => {
      const n = Number(chip.dataset.maxTok);
      getSettings().max_tokens = n;
      syncParamsUiFromConv();
    });
  });

  $('param-enable-thinking').addEventListener('change', (e) => {
    const s = getSettings();
    s.enable_thinking = e.target.checked;
    if (s.enable_thinking && s.reasoning_effort === 'off') s.reasoning_effort = 'high';
    syncParamsUiFromConv();
  });
  $('param-effort').addEventListener('change', (e) => {
    const s = getSettings();
    const val = e.target.value;
    s.enable_thinking = val !== 'off';
    s.reasoning_effort = val;
    syncParamsUiFromConv();
  });
  $('param-think-budget').addEventListener('change', (e) => {
    getSettings().thinking_budget_tokens = Math.max(0, parseInt(e.target.value, 10) || 0);
  });
  $('param-spec-k').addEventListener('change', (e) => {
    getSettings().spec_k = e.target.value === '' ? '' : parseInt(e.target.value, 10);
  });
  $('param-stateful-kv').addEventListener('change', (e) => {
    getSettings().stateful_kv = e.target.checked;
    updateComposerPills();
  });
  $('param-stream').addEventListener('change', (e) => {
    getSettings().stream = e.target.checked;
  });
  $('param-autocollapse-think').addEventListener('change', (e) => {
    getSettings().auto_collapse_think = e.target.checked;
  });

  $('param-resp-format').addEventListener('change', (e) => {
    const s = getSettings();
    s.response_format = e.target.value;
    $('json-schema-wrap').classList.toggle('hidden', s.response_format !== 'json_schema');
    updateComposerPills();
  });
  $('param-json-schema').addEventListener('input', (e) => {
    const raw = e.target.value;
    getSettings().json_schema = raw;
    const errEl = $('schema-error');
    if (!raw.trim()) {
      errEl.classList.add('hidden');
      return;
    }
    try {
      JSON.parse(raw);
      errEl.classList.add('hidden');
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove('hidden');
    }
  });
  $('param-tools-json').addEventListener('input', (e) => {
    const raw = e.target.value;
    getSettings().tools_json = raw;
    const errEl = $('tools-error');
    if (!raw.trim()) {
      errEl.classList.add('hidden');
      updateComposerPills();
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) throw new Error('Must be a JSON array');
      errEl.classList.add('hidden');
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove('hidden');
    }
    updateComposerPills();
  });

  $('btn-reset-session').addEventListener('click', async () => {
    if (!state.activeConv) return;
    state.resetKvNextTurn = true;
    try {
      await fetch('/v1/swarm/release', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: state.activeConv.session_id }),
      });
      toast('KV session cleared for this chat', 'ok', 2200);
      pollStatus();
    } catch {
      toast('KV reset scheduled for next turn', 'info', 2200);
    }
  });
  $('btn-export-md').addEventListener('click', exportActiveMarkdown);
  $('btn-export-json').addEventListener('click', exportActiveJson);

  // Lightbox
  $('btn-close-lightbox').addEventListener('click', closeLightbox);
  $('lightbox-modal').addEventListener('click', (e) => {
    if (e.target === $('lightbox-modal')) closeLightbox();
  });

  // Passkey Auth Gate & Manager Modal
  $('btn-passkey-login').addEventListener('click', loginWithPasskey);
  $('btn-passkey-enroll').addEventListener('click', () => {
    enrollPasskey($('enroll-label').value.trim(), $('enroll-token').value.trim());
  });
  $('btn-show-enroll-pane').addEventListener('click', () => setAuthGateMode('enroll'));
  $('btn-show-login-pane').addEventListener('click', () => setAuthGateMode('login'));
  $('btn-auth-modal').addEventListener('click', openAuthModal);
  $('btn-close-auth-modal').addEventListener('click', () => $('auth-modal').classList.add('hidden'));
  $('auth-modal').addEventListener('click', (e) => {
    if (e.target === $('auth-modal')) $('auth-modal').classList.add('hidden');
  });
  $('btn-add-device-passkey').addEventListener('click', async () => {
    const label = prompt('Label for this device passkey:', defaultDeviceLabel());
    if (label !== null) await enrollPasskey(label.trim(), '');
  });
  $('btn-create-invite').addEventListener('click', createDeviceInvite);
  $('btn-auth-logout').addEventListener('click', signOutPasskey);
  $('passkeys-list').addEventListener('click', async (e) => {
    const rev = e.target.closest('[data-revoke-pk]');
    if (rev) await revokePasskey(rev.dataset.revokePk);
  });

  // Tools Studio Modal & Workspace cwd pill
  $('btn-tools-modal').addEventListener('click', openToolsModal);
  $('btn-composer-tools').addEventListener('click', openToolsModal);
  $('btn-composer-cwd')?.addEventListener('click', promptWorkspaceCwd);
  $('btn-close-tools-modal').addEventListener('click', () => $('tools-modal').classList.add('hidden'));
  $('tools-modal').addEventListener('click', (e) => {
    if (e.target === $('tools-modal')) $('tools-modal').classList.add('hidden');
  });
  document.querySelectorAll('[data-tools-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchToolsTab(btn.dataset.toolsTab));
  });
  $('ct-kind').addEventListener('change', syncCustomToolKindFields);
  $('btn-tpl-http').addEventListener('click', () => applyCustomToolTemplate('http'));
  $('btn-tpl-cmd').addEventListener('click', () => applyCustomToolTemplate('command'));
  $('btn-ct-clear').addEventListener('click', resetCustomToolForm);
  $('btn-ct-save').addEventListener('click', saveCustomToolFromForm);
  $('ts-provider').addEventListener('change', syncToolSettingsProviderFields);
  $('btn-save-tool-settings').addEventListener('click', saveToolSettingsFromForm);
  $('tools-registry-list').addEventListener('click', handleToolsListClick);
  $('tools-registry-list').addEventListener('change', handleToolsListChange);
  $('mcp-transport')?.addEventListener('change', syncMcpTransportFields);
  $('btn-mcp-save')?.addEventListener('click', saveMcpServerFromForm);
  $('btn-mcp-discover-all')?.addEventListener('click', () => fetchMcpServers(true));
  $('mcp-servers-list')?.addEventListener('click', handleMcpServersClick);
  $('skills-registry-list')?.addEventListener('click', handleSkillsListClick);

  // Global keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === 'd') {
      e.preventDefault();
      setWorkspaceView(state.workspaceView === 'dashboard' ? 'chat' : 'dashboard');
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      startNewChat();
    } else if (e.key === 'Escape') {
      if (!$('think-inspector-modal')?.classList.contains('hidden')) closeThinkInspector();
      else if (!$('lightbox-modal').classList.contains('hidden')) closeLightbox();
      else if (!$('tools-modal').classList.contains('hidden')) $('tools-modal').classList.add('hidden');
      else if (!$('auth-modal').classList.contains('hidden')) $('auth-modal').classList.add('hidden');
      else closeAllOverlays();
    }
  });

  // PWA Install Prompt
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    $('btn-install-pwa').classList.remove('hidden');
  });
  $('btn-install-pwa').addEventListener('click', async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    const choice = await state.deferredInstallPrompt.userChoice.catch(() => null);
    state.deferredInstallPrompt = null;
    $('btn-install-pwa').classList.add('hidden');
    if (choice?.outcome === 'accepted') {
      toast('AI-Rig Chat installed as a local app', 'ok');
    }
  });
  window.addEventListener('appinstalled', () => {
    $('btn-install-pwa').classList.add('hidden');
    state.deferredInstallPrompt = null;
  });
}

// ============================================================
// Passkey-Only Auth (WebAuthn / FIDO2) & SSL Status
// ============================================================

function b64urlToBuf(b64) {
  const pad = '='.repeat((4 - (b64.length % 4)) % 4);
  const std = (b64 + pad).replace(/-/g, '+').replace(/_/g, '/');
  const bin = atob(std);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function bufToB64url(buf) {
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function defaultDeviceLabel() {
  const ua = navigator.userAgent || '';
  if (/iPhone/i.test(ua)) return 'iPhone Passkey';
  if (/iPad/i.test(ua)) return 'iPad Passkey';
  if (/Mac/i.test(ua)) return 'MacBook Touch ID';
  if (/Android/i.test(ua)) return 'Android Passkey';
  if (/Windows/i.test(ua)) return 'Windows Hello';
  return 'Browser Passkey';
}

function setAuthGateError(msg) {
  const el = $('auth-gate-err');
  if (!msg) {
    el.classList.add('hidden');
    el.textContent = '';
  } else {
    el.textContent = msg;
    el.classList.remove('hidden');
  }
}

function setAuthGateMode(mode) {
  setAuthGateError('');
  const enroll = mode === 'enroll';
  $('auth-login-pane').classList.toggle('hidden', enroll);
  $('auth-enroll-pane').classList.toggle('hidden', !enroll);
  $('btn-show-login-pane').classList.toggle('hidden', !(state.auth?.has_passkeys));
  if (enroll && !$('enroll-label').value) {
    $('enroll-label').value = defaultDeviceLabel();
  }
}

async function refreshAuthStatus() {
  try {
    const res = await fetch('/v1/auth/status', { cache: 'no-store' });
    if (!res.ok) return null;
    state.auth = await res.json();
    observeServerUiVersion(state.auth?.ui_version);
    renderAuthUi();
    return state.auth;
  } catch {
    return null;
  }
}

function renderAuthUi() {
  const a = state.auth;
  const pill = $('auth-status-pill');
  const note = $('welcome-note');
  if (!a) return;

  if (a.enabled) {
    pill.textContent = a.via_loopback ? 'Passkey · Loopback' : 'Passkey Auth';
    pill.classList.add('auth-on');
    pill.title = 'Protected by WebAuthn Passkey-only authentication (direct localhost bypass enabled for local CLI/Pi).';
    if (note) {
      note.innerHTML = 'Protected by <strong>Passkey-only (WebAuthn)</strong> authentication. Manage devices via the shield icon above.';
    }
  } else {
    pill.textContent = 'Local · No Auth';
    pill.classList.remove('auth-on');
    pill.title = 'Passkey authentication is disabled — run on localhost or a trusted private network only.';
    if (note) {
      note.innerHTML = 'Authentication is currently disabled — run on <code>127.0.0.1</code> or enable <code>auth_passkey_enabled = true</code> in <code>config/nodes.toml</code>.';
    }
  }

  const gate = $('auth-gate');
  if (a.enabled && !a.authenticated) {
    gate.classList.remove('hidden');
    const urlInvite = new URLSearchParams(location.search).get('invite') || '';
    if (urlInvite) {
      $('enroll-token').value = urlInvite;
      setAuthGateMode('enroll');
    } else if (a.needs_setup) {
      $('auth-gate-title').textContent = 'Set Up Your First Passkey';
      $('auth-gate-sub').textContent = 'Enroll a hardware or platform passkey (Touch ID / Face ID / YubiKey).';
      setAuthGateMode('enroll');
    } else {
      $('auth-gate-title').textContent = 'Unlock AI-Rig Studio';
      $('auth-gate-sub').textContent = 'Passkey-only authentication (WebAuthn / FIDO2). No passwords.';
      setAuthGateMode('login');
    }

    const warn = $('auth-origin-warn');
    if (!window.PublicKeyCredential || !a.webauthn_capable_origin) {
      const tlsPort = a.tls?.listen ? a.tls.listen.split(':').pop() : '8443';
      const tsDns = (a.tls?.dns_names || a.allowed_rp_ids || []).find((d) => d.endsWith('.ts.net'));
      const httpsHint = tsDns
        ? `https://${tsDns}`
        : `https://${a.request_host || 'localhost'}:${tlsPort}`;
      warn.innerHTML =
        `<strong>HTTPS + Domain Required for Passkeys:</strong> Browsers block WebAuthn on plain HTTP or raw IP addresses. ` +
        `Open via <a href="${escapeHtml(httpsHint)}">${escapeHtml(httpsHint)}</a> (or <code>https://&lt;host&gt;.ts.net</code> via <code>tailscale serve</code> / <code>http://localhost:8091</code>).` +
        (a.tls?.ca_downloadable
          ? ` <a href="/v1/tls/ca.crt" download>Download Local CA Cert</a>`
          : '');
      warn.classList.remove('hidden');
    } else {
      warn.classList.add('hidden');
    }
  } else {
    gate.classList.add('hidden');
  }
}

async function loginWithPasskey() {
  setAuthGateError('');
  if (!window.PublicKeyCredential) {
    setAuthGateError('WebAuthn Passkeys require HTTPS with a domain name (or http://localhost).');
    return;
  }
  const btn = $('btn-passkey-login');
  btn.disabled = true;
  try {
    const optRes = await fetch('/v1/auth/login/options', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    const optData = await optRes.json();
    if (!optRes.ok) throw new Error(optData.error || `HTTP ${optRes.status}`);

    const pk = optData.publicKey;
    pk.challenge = b64urlToBuf(pk.challenge);
    if (Array.isArray(pk.allowCredentials)) {
      pk.allowCredentials = pk.allowCredentials.map((c) => ({ ...c, id: b64urlToBuf(c.id) }));
    }

    const cred = await navigator.credentials.get({ publicKey: pk });
    if (!cred) throw new Error('Passkey sign-in cancelled.');

    const verifyRes = await fetch('/v1/auth/login/verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: cred.id,
        rawId: bufToB64url(cred.rawId),
        type: cred.type,
        response: {
          clientDataJSON: bufToB64url(cred.response.clientDataJSON),
          authenticatorData: bufToB64url(cred.response.authenticatorData),
          signature: bufToB64url(cred.response.signature),
          userHandle: cred.response.userHandle ? bufToB64url(cred.response.userHandle) : null,
        },
      }),
    });
    const verifyData = await verifyRes.json();
    if (!verifyRes.ok) throw new Error(verifyData.error || `HTTP ${verifyRes.status}`);

    toast(`Signed in with ${verifyData.passkey?.label || 'Passkey'}`, 'ok');
    await refreshAuthStatus();
    await loadAuthenticatedAppData();
  } catch (err) {
    setAuthGateError(err.message || String(err));
  } finally {
    btn.disabled = false;
  }
}

async function enrollPasskey(label, inviteToken) {
  setAuthGateError('');
  if (!window.PublicKeyCredential) {
    const msg = 'WebAuthn Passkeys require HTTPS with a domain name (or http://localhost).';
    setAuthGateError(msg);
    toast(msg, 'error', 5000);
    return;
  }
  const btn = $('btn-passkey-enroll');
  if (btn) btn.disabled = true;
  try {
    const optRes = await fetch('/v1/auth/register/options', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        label: label || defaultDeviceLabel(),
        invite_token: inviteToken || undefined,
      }),
    });
    const optData = await optRes.json();
    if (!optRes.ok) throw new Error(optData.error || `HTTP ${optRes.status}`);

    const pk = optData.publicKey;
    pk.challenge = b64urlToBuf(pk.challenge);
    pk.user.id = b64urlToBuf(pk.user.id);
    if (Array.isArray(pk.excludeCredentials)) {
      pk.excludeCredentials = pk.excludeCredentials.map((c) => ({ ...c, id: b64urlToBuf(c.id) }));
    }

    const cred = await navigator.credentials.create({ publicKey: pk });
    if (!cred) throw new Error('Passkey creation cancelled.');

    const transports =
      typeof cred.response.getTransports === 'function' ? cred.response.getTransports() : [];

    const verifyRes = await fetch('/v1/auth/register/verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: cred.id,
        rawId: bufToB64url(cred.rawId),
        type: cred.type,
        label: label || defaultDeviceLabel(),
        response: {
          clientDataJSON: bufToB64url(cred.response.clientDataJSON),
          attestationObject: bufToB64url(cred.response.attestationObject),
          transports,
        },
      }),
    });
    const verifyData = await verifyRes.json();
    if (!verifyRes.ok) throw new Error(verifyData.error || `HTTP ${verifyRes.status}`);

    // Strip ?invite=... from URL cleanly
    if (location.search.includes('invite=')) {
      history.replaceState({}, '', '/');
    }
    toast(`Passkey "${verifyData.passkey?.label || 'Passkey'}" registered`, 'ok');
    await refreshAuthStatus();
    await loadAuthenticatedAppData();
    if (!$('auth-modal').classList.contains('hidden')) {
      await loadPasskeysList();
    }
  } catch (err) {
    setAuthGateError(err.message || String(err));
    toast(`Passkey registration failed: ${err.message}`, 'error', 5000);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function openAuthModal() {
  await refreshAuthStatus();
  const a = state.auth || {};
  $('auth-modal-summary').textContent = a.enabled
    ? a.via_loopback
      ? 'Passkey auth active · Connected via trusted local loopback'
      : `Passkey auth active · Signed in (${a.session_label || 'Passkey'})`
    : 'Passkey auth disabled (enable auth_passkey_enabled = true in config/nodes.toml)';

  const tls = a.tls || {};
  const tlsLine = tls.enabled
    ? `Native SSL/TLS active on <code>${escapeHtml(tls.listen || '')}</code> (${escapeHtml(tls.mode || '')})`
    : a.is_https
      ? 'HTTPS terminated by reverse proxy (e.g. Tailscale Serve)'
      : 'Plain HTTP (enable <code>tls_listen</code> or <code>tailscale serve</code> for HTTPS + Passkeys)';
  $('auth-tls-strip').innerHTML =
    `<strong>Transport:</strong> ${tlsLine}<br/>` +
    `<strong>Allowed WebAuthn RP IDs:</strong> <code>${escapeHtml((a.allowed_rp_ids || []).join(', ') || 'localhost')}</code>`;

  $('btn-download-ca').classList.toggle('hidden', !tls.ca_downloadable);
  $('btn-auth-logout').classList.toggle('hidden', !(a.enabled && a.authenticated && !a.via_loopback));
  $('invite-result-box').classList.add('hidden');
  $('auth-modal').classList.remove('hidden');
  await loadPasskeysList();
}

async function loadPasskeysList() {
  const container = $('passkeys-list');
  container.innerHTML = '<div class="muted">Loading passkeys…</div>';
  try {
    const res = await fetch('/v1/auth/passkeys', { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.passkeys = data.data || [];
    if (!state.passkeys.length) {
      container.innerHTML = '<div class="info-strip">No passkeys registered yet. Click <strong>+ Register This Device</strong> or generate an invite link.</div>';
      return;
    }
    const algName = (alg) => (alg === -7 ? 'ES256' : alg === -257 ? 'RS256' : alg === -8 ? 'Ed25519' : String(alg));
    container.innerHTML = state.passkeys
      .map(
        (pk) => `
      <div class="studio-item">
        <div class="studio-item-top">
          <div class="studio-item-title">
            <span>${escapeHtml(pk.label)}</span>
            <span class="kind-badge">${escapeHtml(algName(pk.algorithm))}</span>
            <span class="mono muted">${escapeHtml(pk.rp_id)}</span>
          </div>
          <button type="button" class="btn-danger btn-xs" data-revoke-pk="${escapeHtml(pk.id)}">Revoke</button>
        </div>
        <div class="studio-item-desc">
          ID: <code>${escapeHtml(pk.id)}</code> · Last used ${escapeHtml(formatRelTime(pk.last_used_at))}
        </div>
      </div>`
      )
      .join('');
  } catch (err) {
    container.innerHTML = `<div class="auth-err">${escapeHtml(err.message)}</div>`;
  }
}

async function createDeviceInvite() {
  const label = $('invite-device-label').value.trim() || 'New Device Passkey';
  try {
    const res = await fetch('/v1/auth/invite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const inviteUrl = `${location.origin}/?invite=${encodeURIComponent(data.invite_token)}`;
    const box = $('invite-result-box');
    box.innerHTML =
      `<strong>Single-use 10-minute invite ready for "${escapeHtml(data.label)}":</strong><br/>` +
      `Code: <code>${escapeHtml(data.invite_token)}</code><br/>` +
      `Link: <a href="${escapeHtml(inviteUrl)}">${escapeHtml(inviteUrl)}</a>`;
    box.classList.remove('hidden');
    await navigator.clipboard.writeText(inviteUrl).catch(() => {});
    toast('Invite link copied to clipboard (valid 10m)', 'ok');
  } catch (err) {
    toast(`Invite failed: ${err.message}`, 'error');
  }
}

async function revokePasskey(id) {
  if (!confirm(`Revoke passkey ${id} and sign out its sessions?`)) return;
  try {
    const res = await fetch(`/v1/auth/passkeys/${encodeURIComponent(id)}`, { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    toast(`Revoked passkey (${data.revoked_sessions} session(s) invalidated)`, 'ok');
    await loadPasskeysList();
    await refreshAuthStatus();
  } catch (err) {
    toast(err.message, 'error', 4500);
  }
}

async function signOutPasskey() {
  dashboardController.setAuthenticated(false);
  await fetch('/v1/auth/logout', { method: 'POST' }).catch(() => {});
  $('auth-modal').classList.add('hidden');
  await refreshAuthStatus();
  toast('Signed out', 'info');
}

// ============================================================
// Unified Tools, MCP & Skills Studio
// ============================================================

async function promptWorkspaceCwd() {
  if (!state.activeConv) state.activeConv = makeFreshConversation();
  const current = state.activeConv.cwd || activeConversationCwd(state.activeConv) || '';
  const next = prompt(
    'Set workspace directory (cwd) for this conversation (leave empty to inherit server default):',
    current,
  );
  if (next === null) return;
  const trimmed = next.trim();
  state.activeConv.cwd = trimmed || undefined;
  await saveConversation(state.activeConv);
  await fetchTools();
  updateComposerPills();
  toast(
    trimmed
      ? `Workspace cwd set to ${trimmed}`
      : `Using default server workspace (${activeConversationCwd()})`,
    'ok',
    2400,
  );
}

async function fetchTools() {
  try {
    const cwd = activeConversationCwd();
    const qs = cwd ? `?cwd=${encodeURIComponent(cwd)}` : '';
    const res = await fetch(`/v1/tools${qs}`, { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    state.tools = Array.isArray(data.data) ? data.data : [];
    state.toolsSettings = data.settings || null;
    if (data.cwd) state.effectiveCwd = data.cwd;
    if (Array.isArray(data.mcp_servers)) state.mcpServers = data.mcp_servers;
    const mcpTabBtn = $('tab-btn-mcp');
    if (mcpTabBtn) {
      const cnt = (state.mcpServers || []).length;
      mcpTabBtn.textContent = cnt > 0 ? `MCP Servers (${cnt})` : 'MCP Servers';
    }
    const skillsTabBtn = $('tab-btn-skills');
    if (skillsTabBtn && typeof data.skills_count === 'number') {
      skillsTabBtn.textContent = data.skills_count > 0 ? `Skills (${data.skills_count})` : 'Skills';
    }
    updateComposerPills();
    if (!$('tools-modal').classList.contains('hidden')) {
      renderToolsList();
      renderMcpServersList();
      syncToolSettingsUi();
    }
  } catch {
    // ignore offline
  }
}

async function fetchMcpServers(discover = false) {
  try {
    const btn = $('btn-mcp-discover-all');
    if (btn && discover) {
      btn.disabled = true;
      btn.textContent = 'Probing MCP servers…';
    }
    const cwd = activeConversationCwd();
    const params = new URLSearchParams();
    if (cwd) params.set('cwd', cwd);
    if (discover) params.set('discover', '1');
    const res = await fetch(`/v1/mcp?${params.toString()}`, { cache: 'no-store' });
    if (res.ok) {
      const data = await res.json();
      state.mcpServers = Array.isArray(data.data) ? data.data : [];
      state.mcpConfigPath = data.config_path || '';
      renderMcpServersList();
      if (discover) await fetchTools();
    }
  } catch (err) {
    toast(`MCP query failed: ${err.message}`, 'error');
  } finally {
    const btn = $('btn-mcp-discover-all');
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Probe & Discover Tools';
    }
  }
}

async function fetchSkills() {
  try {
    const cwd = activeConversationCwd();
    const qs = cwd ? `?cwd=${encodeURIComponent(cwd)}` : '';
    const res = await fetch(`/v1/skills${qs}`, { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    state.skills = Array.isArray(data.data) ? data.data : [];
    state.skillsRoots = Array.isArray(data.roots) ? data.roots : [];
    renderSkillsList();
  } catch {
    // ignore
  }
}

function switchToolsTab(tab) {
  document.querySelectorAll('[data-tools-tab]').forEach((b) => {
    b.classList.toggle('active', b.dataset.toolsTab === tab);
  });
  ['list', 'mcp', 'skills', 'builder', 'settings'].forEach((t) => {
    const el = $(`tools-panel-${t}`);
    if (el) el.classList.toggle('active', t === tab);
  });
  if (tab === 'mcp') fetchMcpServers(false);
  if (tab === 'skills') fetchSkills();
}

async function openToolsModal() {
  await Promise.all([fetchTools(), fetchSkills()]);
  renderToolsList();
  renderMcpServersList();
  renderSkillsList();
  syncMcpTransportFields();
  syncToolSettingsUi();
  switchToolsTab('list');
  $('tools-modal').classList.remove('hidden');
}

function defaultTestArgsForTool(tool) {
  if (tool.name === 'read') return JSON.stringify({ path: 'Cargo.toml', offset: 1, limit: 25 }, null, 2);
  if (tool.name === 'ls') return JSON.stringify({ limit: 40 }, null, 2);
  if (tool.name === 'find') return JSON.stringify({ pattern: '*.toml', limit: 20 }, null, 2);
  if (tool.name === 'grep') return JSON.stringify({ pattern: 'ToolRegistry', path: 'crates/airig-router/src', limit: 15 }, null, 2);
  if (tool.name === 'bash') return JSON.stringify({ command: 'git status -sb', timeout: 10 }, null, 2);
  if (tool.name === 'code_intel') return JSON.stringify({ action: 'symbols', target: 'ToolRegistry' }, null, 2);
  if (tool.name === 'tool_search') return JSON.stringify({ query: 'decompile binary', limit: 6 }, null, 2);
  if (tool.name === 'codemode') return JSON.stringify({ code: 'const listing = await tools.ls({ limit: 5 });\nreturn listing;' }, null, 2);
  if (tool.name === 'skill') return JSON.stringify({ name: state.skills?.[0]?.name || 'asd-ste100' }, null, 2);
  if (tool.name === 'web_search') return JSON.stringify({ query: 'Rust tokio release notes', max_results: 4 }, null, 2);
  if (tool.name === 'web_fetch') return JSON.stringify({ url: 'https://example.com', max_chars: 4000 }, null, 2);
  if (tool.name === 'web_browse') return JSON.stringify({ url: 'https://example.com', wait_ms: 1500 }, null, 2);
  const props = tool.parameters?.properties || {};
  const sample = {};
  for (const [k, v] of Object.entries(props)) {
    sample[k] = v?.type === 'integer' || v?.type === 'number' ? 1 : v?.type === 'boolean' ? true : '';
  }
  return JSON.stringify(sample, null, 2);
}

function classifyToolCategory(t) {
  if (t.kind === 'mcp' || String(t.source || '').startsWith('mcp:')) return 'MCP Server Tools (Direct & Discovered)';
  if (t.source === 'custom') return 'Custom HTTP & CLI Tools';
  if (['read', 'write', 'edit', 'bash', 'grep', 'find', 'ls', 'update_state'].includes(t.name)) {
    return 'Workspace, Code Editing & Shell';
  }
  if (['code_intel', 'subagent', 'inspect_trajectories', 'search_rig_knowledge', 'inspect_hsaco'].includes(t.name)) {
    return 'Tree-sitter Code Intel, Subagent Swarm & Silicon';
  }
  if (['web_search', 'web_fetch', 'web_browse'].includes(t.name)) {
    return 'Web Search & Stealth Chromium Browser';
  }
  return 'Agent Skills, MCP Discovery & Codemode';
}

function renderToolsList() {
  const list = $('tools-registry-list');
  if (!state.tools.length) {
    list.innerHTML = '<div class="muted">No tools available.</div>';
    return;
  }
  const order = [
    'Workspace, Code Editing & Shell',
    'Tree-sitter Code Intel, Subagent Swarm & Silicon',
    'Agent Skills, MCP Discovery & Codemode',
    'Web Search & Stealth Chromium Browser',
    'MCP Server Tools (Direct & Discovered)',
    'Custom HTTP & CLI Tools',
  ];
  const groups = new Map(order.map((o) => [o, []]));
  for (const t of state.tools) {
    const cat = classifyToolCategory(t);
    if (!groups.has(cat)) groups.set(cat, []);
    groups.get(cat).push(t);
  }

  const renderCard = (t) => {
    const isMcp = t.kind === 'mcp' || String(t.source || '').startsWith('mcp:');
    const kindCls = t.kind === 'http' ? 'http' : t.kind === 'command' ? 'command' : isMcp ? 'mcp' : '';
    const kindLbl = isMcp
      ? String(t.source || 'mcp').replace(/^mcp:/, 'MCP: ')
      : t.kind === 'builtin'
        ? 'Unified'
        : t.kind === 'http'
          ? 'HTTP'
          : 'CLI';
    const customBtns =
      t.source === 'custom'
        ? `<button type="button" class="btn-subtle btn-xs" data-tool-edit="${escapeHtml(t.name)}">Edit</button>
           <button type="button" class="btn-danger btn-xs" data-tool-delete="${escapeHtml(t.name)}">Delete</button>`
        : '';
    const toggleHtml = isMcp
      ? ''
      : `<label class="toggle-row" style="gap:6px;margin:0">
           <input type="checkbox" data-tool-enable="${escapeHtml(t.name)}" ${t.enabled ? 'checked' : ''} />
         </label>`;
    return `
      <div class="studio-item" data-tool-card="${escapeHtml(t.name)}">
        <div class="studio-item-top">
          <div class="studio-item-title">
            <span class="mono">${escapeHtml(t.name)}</span>
            <span class="kind-badge ${kindCls}">${escapeHtml(kindLbl)}</span>
          </div>
          <div class="studio-item-actions">
            <button type="button" class="btn-subtle btn-xs" data-tool-toggle-test="${escapeHtml(t.name)}">Test</button>
            ${customBtns}
            ${toggleHtml}
          </div>
        </div>
        <div class="studio-item-desc">${escapeHtml(t.description)}</div>
        <div class="tool-test-drawer hidden" id="tool-test-${escapeHtml(t.name)}">
          <textarea class="mono-input" rows="3" id="tool-test-args-${escapeHtml(t.name)}">${escapeHtml(defaultTestArgsForTool(t))}</textarea>
          <div class="studio-item-actions">
            <button type="button" class="btn-primary btn-xs" data-tool-run-test="${escapeHtml(t.name)}">Run Tool Test</button>
            <span class="mono muted" id="tool-test-meta-${escapeHtml(t.name)}"></span>
          </div>
          <div class="tool-test-output hidden" id="tool-test-out-${escapeHtml(t.name)}"></div>
        </div>
      </div>
    `;
  };

  let html = '';
  for (const [cat, items] of groups.entries()) {
    if (!items.length) continue;
    html += `<div class="tool-category-hdr">${escapeHtml(cat)} <span class="muted">(${items.length})</span></div>`;
    html += items.map(renderCard).join('');
  }
  list.innerHTML = html;

  const dir = state.toolsSettings?.tools_dir || '~/.config/ai-rig/tools.d';
  const cwd = activeConversationCwd();
  $('tools-dir-hint').innerHTML =
    `Active workspace <code>cwd</code>: <code>${escapeHtml(cwd || '.')}</code> · Custom manifests in <code>${escapeHtml(dir)}</code> are automatically shared with <strong>Pi</strong>.`;
}

function renderMcpServersList() {
  const el = $('mcp-servers-list');
  if (!el) return;
  const hint = $('mcp-config-hint');
  if (hint && state.mcpConfigPath) {
    hint.innerHTML = `Shared with Pi via <code>${escapeHtml(state.mcpConfigPath)}</code> and project <code>.pi/mcp.json</code>.`;
  }
  const servers = state.mcpServers || [];
  if (!servers.length) {
    el.innerHTML = '<div class="muted">No MCP servers configured yet. Add one below or in <code>~/.pi/agent/mcp.json</code>.</div>';
    return;
  }
  el.innerHTML = servers
    .map((srv) => {
      const stateCls =
        srv.state === 'connected' ? 'ok' : srv.state === 'failed' ? 'err' : srv.state === 'disabled' ? 'off' : 'idle';
      const cmdSummary =
        srv.transport === 'http'
          ? srv.config?.url || ''
          : `${srv.config?.command || ''} ${(srv.config?.args || []).join(' ')}`.trim();
      return `
        <div class="studio-item">
          <div class="studio-item-top">
            <div class="studio-item-title">
              <span class="mcp-status-dot ${stateCls}"></span>
              <span class="mono">${escapeHtml(srv.name)}</span>
              <span class="kind-badge mcp">${escapeHtml(srv.transport)} · ${escapeHtml(srv.exposure)}</span>
              <span class="muted" style="font-size:11.5px">${escapeHtml(srv.scope)} · ${srv.tool_count || 0} tools (${escapeHtml(srv.state)})</span>
            </div>
            <div class="studio-item-actions">
              <button type="button" class="btn-subtle btn-xs" data-mcp-reconnect="${escapeHtml(srv.name)}">Probe / Reconnect</button>
              <button type="button" class="btn-danger btn-xs" data-mcp-delete="${escapeHtml(srv.name)}" data-mcp-scope="${escapeHtml(srv.scope)}">Remove</button>
            </div>
          </div>
          <div class="studio-item-desc mono" style="font-size:11.5px">${escapeHtml(cmdSummary)}</div>
          ${srv.instructions ? `<div class="field-hint">${escapeHtml(srv.instructions)}</div>` : ''}
          ${srv.error ? `<div class="validation-msg">${escapeHtml(srv.error)}</div>` : ''}
        </div>
      `;
    })
    .join('');
}

function syncMcpTransportFields() {
  const tr = $('mcp-transport')?.value || 'stdio';
  $('mcp-stdio-fields')?.classList.toggle('hidden', tr !== 'stdio');
  $('mcp-http-fields')?.classList.toggle('hidden', tr !== 'http');
}

async function saveMcpServerFromForm() {
  const errEl = $('mcp-error');
  errEl.classList.add('hidden');
  try {
    const name = $('mcp-name').value.trim();
    if (!name) throw new Error('Server name is required.');
    const tr = $('mcp-transport').value;
    const exposure = $('mcp-exposure').value;
    const scope = $('mcp-scope').value;
    const config = { enabled: true, exposure };
    if (tr === 'http') {
      const url = $('mcp-url').value.trim();
      if (!url) throw new Error('MCP Endpoint URL is required.');
      const headers = JSON.parse($('mcp-headers').value.trim() || '{}');
      config.type = 'http';
      config.url = url;
      config.headers = headers;
    } else {
      const command = $('mcp-command').value.trim();
      if (!command) throw new Error('Command is required for stdio MCP server.');
      const args = JSON.parse($('mcp-args').value.trim() || '[]');
      if (!Array.isArray(args)) throw new Error('Arguments must be a JSON string array.');
      const env = JSON.parse($('mcp-env').value.trim() || '{}');
      config.type = 'stdio';
      config.command = command;
      config.args = args;
      config.env = env;
    }
    const res = await fetch('/v1/mcp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, scope, cwd: activeConversationCwd(), config }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.mcpServers = Array.isArray(data.data) ? data.data : state.mcpServers;
    renderMcpServersList();
    await fetchTools();
    toast(`Saved MCP server "${name}" (${scope})`, 'ok');
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove('hidden');
  }
}

async function handleMcpServersClick(e) {
  const recBtn = e.target.closest('[data-mcp-reconnect]');
  if (recBtn) {
    const name = recBtn.dataset.mcpReconnect;
    recBtn.disabled = true;
    recBtn.textContent = 'Connecting…';
    try {
      const res = await fetch(`/v1/mcp/${encodeURIComponent(name)}/reconnect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cwd: activeConversationCwd() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      state.mcpServers = Array.isArray(data.data) ? data.data : state.mcpServers;
      renderMcpServersList();
      await fetchTools();
      toast(`Connected MCP server "${name}"`, 'ok');
    } catch (err) {
      toast(`Reconnect failed: ${err.message}`, 'error');
    } finally {
      recBtn.disabled = false;
      recBtn.textContent = 'Probe / Reconnect';
    }
    return;
  }

  const delBtn = e.target.closest('[data-mcp-delete]');
  if (delBtn) {
    const name = delBtn.dataset.mcpDelete;
    const scope = delBtn.dataset.mcpScope || 'global';
    if (!confirm(`Remove MCP server "${name}" from ${scope} mcp.json?`)) return;
    const qs = new URLSearchParams({ scope, cwd: activeConversationCwd() });
    const res = await fetch(`/v1/mcp/${encodeURIComponent(name)}?${qs.toString()}`, { method: 'DELETE' });
    if (res.ok) {
      toast(`Removed MCP server "${name}"`, 'info');
      await fetchMcpServers(false);
      await fetchTools();
    } else {
      const d = await res.json().catch(() => ({}));
      toast(d.error || 'Remove failed', 'error');
    }
  }
}

function renderSkillsList() {
  const el = $('skills-registry-list');
  const hint = $('skills-roots-hint');
  if (!el) return;
  if (hint) {
    const roots = (state.skillsRoots || []).map((r) => `<code>${escapeHtml(r)}</code>`).join(', ');
    hint.innerHTML = roots
      ? `Discovered from unified roots: ${roots}`
      : 'Scanning unified Agent Skill directories…';
  }
  if (!state.skills || !state.skills.length) {
    el.innerHTML = '<div class="muted">No Agent Skills discovered for this workspace.</div>';
    return;
  }
  el.innerHTML = state.skills
    .map(
      (sk) => `
      <div class="studio-item">
        <div class="studio-item-top">
          <div class="studio-item-title">
            <span class="mono">${escapeHtml(sk.name)}</span>
            <span class="kind-badge">SKILL.md</span>
          </div>
          <div class="studio-item-actions">
            <button type="button" class="btn-subtle btn-xs" data-skill-preview="${escapeHtml(sk.name)}">View SKILL.md</button>
          </div>
        </div>
        <div class="studio-item-desc">${escapeHtml(sk.description)}</div>
        <div class="field-hint mono">${escapeHtml(sk.skill_md || '')}</div>
        <pre class="tool-test-output skill-preview-pre hidden" id="skill-preview-${escapeHtml(sk.name)}"></pre>
      </div>
    `,
    )
    .join('');
}

async function handleSkillsListClick(e) {
  const btn = e.target.closest('[data-skill-preview]');
  if (!btn) return;
  const name = btn.dataset.skillPreview;
  const pre = $(`skill-preview-${name}`);
  if (!pre) return;
  if (!pre.classList.contains('hidden')) {
    pre.classList.add('hidden');
    return;
  }
  btn.disabled = true;
  try {
    const res = await fetch('/v1/skills/read', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, cwd: activeConversationCwd() }),
    });
    const data = await res.json();
    pre.textContent = data.ok ? data.content : data.error || 'Failed to read SKILL.md';
    pre.classList.remove('hidden');
  } catch (err) {
    pre.textContent = err.message;
    pre.classList.remove('hidden');
  } finally {
    btn.disabled = false;
  }
}

async function handleToolsListChange(e) {
  const chk = e.target.closest('[data-tool-enable]');
  if (!chk) return;
  const name = chk.dataset.toolEnable;
  const enabled = chk.checked;
  const tool = state.tools.find((t) => t.name === name);
  if (!tool) return;
  try {
    if (tool.source === 'builtin') {
      const builtin_enabled = { ...(state.toolsSettings?.builtin_enabled || {}), [name]: enabled };
      const res = await fetch('/v1/tools/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ builtin_enabled }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
    } else {
      const updated = {
        name: tool.name,
        description: tool.description,
        enabled,
        kind: tool.kind,
        parameters: tool.parameters,
        http: tool.http,
        command: tool.command,
      };
      const res = await fetch('/v1/tools', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updated),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
    }
    await fetchTools();
    toast(`${name} ${enabled ? 'enabled' : 'disabled'}`, 'ok', 1600);
  } catch (err) {
    chk.checked = !enabled;
    toast(`Failed to update ${name}: ${err.message}`, 'error');
  }
}

async function handleToolsListClick(e) {
  const toggleBtn = e.target.closest('[data-tool-toggle-test]');
  if (toggleBtn) {
    const name = toggleBtn.dataset.toolToggleTest;
    const drawer = $(`tool-test-${name}`);
    if (drawer) drawer.classList.toggle('hidden');
    return;
  }

  const runBtn = e.target.closest('[data-tool-run-test]');
  if (runBtn) {
    const name = runBtn.dataset.toolRunTest;
    const argsEl = $(`tool-test-args-${name}`);
    const outEl = $(`tool-test-out-${name}`);
    const metaEl = $(`tool-test-meta-${name}`);
    let parsed;
    try {
      parsed = JSON.parse(argsEl.value || '{}');
    } catch (err) {
      toast(`Invalid JSON args: ${err.message}`, 'error');
      return;
    }
    runBtn.disabled = true;
    metaEl.textContent = 'Running…';
    try {
      const res = await fetch(`/v1/tools/${encodeURIComponent(name)}/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ arguments: parsed, cwd: activeConversationCwd() }),
      });
      const data = await res.json();
      metaEl.textContent = `${data.ok ? 'OK' : 'ERROR'} · ${data.duration_ms || 0}ms`;
      outEl.textContent = data.output || '(empty)';
      outEl.classList.remove('hidden');
    } catch (err) {
      metaEl.textContent = 'FAILED';
      outEl.textContent = err.message;
      outEl.classList.remove('hidden');
    } finally {
      runBtn.disabled = false;
    }
    return;
  }

  const editBtn = e.target.closest('[data-tool-edit]');
  if (editBtn) {
    const tool = state.tools.find((t) => t.name === editBtn.dataset.toolEdit);
    if (tool) populateCustomToolForm(tool);
    return;
  }

  const delBtn = e.target.closest('[data-tool-delete]');
  if (delBtn) {
    const name = delBtn.dataset.toolDelete;
    if (!confirm(`Delete custom tool "${name}"?`)) return;
    const res = await fetch(`/v1/tools/${encodeURIComponent(name)}`, { method: 'DELETE' });
    if (res.ok) {
      toast(`Deleted tool "${name}"`, 'info');
      await fetchTools();
    } else {
      const d = await res.json().catch(() => ({}));
      toast(d.error || 'Delete failed', 'error');
    }
  }
}

function syncCustomToolKindFields() {
  const kind = $('ct-kind').value;
  $('ct-http-fields').classList.toggle('hidden', kind !== 'http');
  $('ct-cmd-fields').classList.toggle('hidden', kind !== 'command');
}

function applyCustomToolTemplate(kind) {
  $('ct-kind').value = kind;
  syncCustomToolKindFields();
  if (kind === 'http') {
    $('ct-name').value = 'get_weather';
    $('ct-desc').value = 'Get current weather summary for a city via wttr.in.';
    $('ct-http-method').value = 'GET';
    $('ct-http-url').value = 'https://wttr.in/{{city}}?format=3';
    $('ct-http-headers').value = '{}';
    $('ct-http-body').value = '';
    $('ct-http-private').checked = false;
    $('ct-schema').value = JSON.stringify(
      {
        type: 'object',
        properties: { city: { type: 'string', description: 'City name' } },
        required: ['city'],
      },
      null,
      2
    );
  } else {
    $('ct-name').value = 'system_uptime';
    $('ct-desc').value = 'Run a local script or command on the host machine and return stdout.';
    $('ct-cmd-program').value = '/usr/bin/uptime';
    $('ct-cmd-args').value = '["-p"]';
    $('ct-cmd-cwd').value = '';
    $('ct-schema').value = JSON.stringify({ type: 'object', properties: {}, required: [] }, null, 2);
  }
}

function populateCustomToolForm(tool) {
  $('ct-name').value = tool.name || '';
  $('ct-desc').value = tool.description || '';
  $('ct-kind').value = tool.kind === 'command' ? 'command' : 'http';
  syncCustomToolKindFields();
  if (tool.http) {
    $('ct-http-method').value = tool.http.method || 'GET';
    $('ct-http-url').value = tool.http.url || '';
    $('ct-http-headers').value = JSON.stringify(tool.http.headers || {}, null, 2);
    $('ct-http-body').value = tool.http.body_template || '';
    $('ct-http-private').checked = Boolean(tool.http.allow_private_net);
  }
  if (tool.command) {
    $('ct-cmd-program').value = tool.command.program || '';
    $('ct-cmd-args').value = JSON.stringify(tool.command.args || []);
    $('ct-cmd-cwd').value = tool.command.working_dir || '';
  }
  $('ct-schema').value = JSON.stringify(tool.parameters || { type: 'object', properties: {} }, null, 2);
  $('ct-error').classList.add('hidden');
  switchToolsTab('builder');
}

function resetCustomToolForm() {
  $('ct-name').value = '';
  $('ct-desc').value = '';
  $('ct-kind').value = 'http';
  $('ct-http-method').value = 'GET';
  $('ct-http-url').value = '';
  $('ct-http-headers').value = '{}';
  $('ct-http-body').value = '';
  $('ct-http-private').checked = false;
  $('ct-cmd-program').value = '';
  $('ct-cmd-args').value = '[]';
  $('ct-cmd-cwd').value = '';
  $('ct-schema').value = '{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}';
  $('ct-error').classList.add('hidden');
  syncCustomToolKindFields();
}

async function saveCustomToolFromForm() {
  const errEl = $('ct-error');
  errEl.classList.add('hidden');
  try {
    const kind = $('ct-kind').value;
    const parameters = JSON.parse($('ct-schema').value || '{"type":"object","properties":{}}');
    const def = {
      name: $('ct-name').value.trim(),
      description: $('ct-desc').value.trim(),
      enabled: true,
      kind,
      parameters,
    };
    if (kind === 'http') {
      const headersRaw = $('ct-http-headers').value.trim();
      const headers = headersRaw ? JSON.parse(headersRaw) : {};
      const bodyTpl = $('ct-http-body').value.trim();
      def.http = {
        method: $('ct-http-method').value,
        url: $('ct-http-url').value.trim(),
        headers,
        body_template: bodyTpl || null,
        timeout_ms: 15000,
        allow_private_net: $('ct-http-private').checked,
      };
    } else {
      const argsRaw = $('ct-cmd-args').value.trim();
      const args = argsRaw ? JSON.parse(argsRaw) : [];
      if (!Array.isArray(args)) throw new Error('Fixed arguments must be a JSON string array.');
      def.command = {
        program: $('ct-cmd-program').value.trim(),
        args,
        working_dir: $('ct-cmd-cwd').value.trim() || null,
        timeout_ms: 15000,
      };
    }
    const res = await fetch('/v1/tools', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(def),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    toast(`Saved custom tool "${data.name}"`, 'ok');
    await fetchTools();
    switchToolsTab('list');
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove('hidden');
  }
}

function syncToolSettingsProviderFields() {
  const p = $('ts-provider').value;
  $('ts-url-wrap').classList.toggle('hidden', p !== 'searxng');
  $('ts-key-wrap').classList.toggle('hidden', p !== 'exa' && p !== 'brave' && p !== 'tavily');
}

function syncToolSettingsUi() {
  const s = state.toolsSettings;
  if (!s) return;
  if ($('ts-conv-cwd')) {
    $('ts-conv-cwd').value = state.activeConv?.cwd || '';
    $('ts-conv-cwd').placeholder = `Inherit default (${s.effective_cwd || '.'})`;
  }
  if ($('ts-default-cwd')) {
    $('ts-default-cwd').value = s.default_cwd || '';
    $('ts-default-cwd').placeholder = s.effective_cwd || 'Server working directory';
  }
  $('ts-provider').value = s.search_provider || 'duckduckgo';
  $('ts-url').value = s.search_url || '';
  $('ts-key').value = '';
  $('ts-key').placeholder = s.has_search_api_key
    ? '•••••••• (API key active — leave blank to keep)'
    : 'API key for Exa (or ~/.pi/web-search.json), Brave, or Tavily';
  $('ts-max-rounds').value = String(
    s.max_tool_rounds === 0 ? 0 : s.max_tool_rounds || 256,
  );
  $('ts-persist-profile').checked = Boolean(s.browser_persist_profile);
  $('ts-browser-status').innerHTML =
    `<strong>Effective Workspace (<code>cwd</code>):</strong> <code>${escapeHtml(activeConversationCwd() || s.effective_cwd || '.')}</code><br/>` +
    `<strong>Shared MCP Config:</strong> <code>${escapeHtml(s.mcp_config_path || '~/.pi/agent/mcp.json')}</code><br/>` +
    `<strong>Chromium Renderer:</strong> ${s.chromium_available ? 'Detected (ready for <code>web_browse</code>)' : 'Not found (falls back to fast HTTP <code>web_fetch</code>)'}<br/>` +
    `<strong>Custom Tools Directory:</strong> <code>${escapeHtml(s.tools_dir || '')}</code>`;
  syncToolSettingsProviderFields();
}

async function saveToolSettingsFromForm() {
  const rawRoundsStr = ($('ts-max-rounds').value || '').trim();
  const parsedRounds = rawRoundsStr === '0' ? 0 : parseInt(rawRoundsStr, 10);
  const patch = {
    search_provider: $('ts-provider').value,
    search_url: $('ts-url').value.trim(),
    default_cwd: ($('ts-default-cwd')?.value || '').trim(),
    max_tool_rounds:
      parsedRounds === 0
        ? 0
        : Math.max(1, Math.min(1024, Number.isFinite(parsedRounds) ? parsedRounds : 256)),
    browser_persist_profile: $('ts-persist-profile').checked,
  };
  const keyVal = $('ts-key').value.trim();
  if (keyVal) patch.search_api_key = keyVal;
  try {
    const res = await fetch('/v1/tools/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.toolsSettings = data;
    if ($('ts-conv-cwd')) {
      if (!state.activeConv) state.activeConv = makeFreshConversation();
      const convCwd = $('ts-conv-cwd').value.trim();
      state.activeConv.cwd = convCwd || undefined;
      await saveConversation(state.activeConv);
    }
    await fetchTools();
    syncToolSettingsUi();
    updateComposerPills();
    toast('Workspace & Tools settings saved', 'ok');
  } catch (err) {
    toast(`Save failed: ${err.message}`, 'error');
  }
}

async function loadAuthenticatedAppData() {
  dashboardController.setAuthenticated(true);
  await Promise.all([pollStatus(), fetchConversationList(), refreshFileLibrary(), fetchTools()]);
  if (state.status?.model && state.activeConv && state.activeConv.messages.length === 0) {
    state.activeConv.model = state.status.model;
  }
}

function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  const hadController = Boolean(navigator.serviceWorker.controller);

  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!hadController) return;
    if (isSafeToAutoReloadNow()) {
      performCleanUiReload(state.pendingUiVersion || 'sw-controllerchange');
    } else {
      state.pendingUiVersion = state.pendingUiVersion || 'sw-controllerchange';
    }
  });

  navigator.serviceWorker
    .register('/sw.js', { scope: '/', updateViaCache: 'none' })
    .then((reg) => {
      reg.update().catch(() => {});
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') {
          reg.update().catch(() => {});
          pollStatus();
        }
      });
      setInterval(() => {
        if (document.visibilityState === 'visible') {
          reg.update().catch(() => {});
        }
      }, 60000);
    })
    .catch(() => {
      // Service worker registration requires localhost or HTTPS
    });
}

async function boot() {
  if ('caches' in window && BOOT_UI_VERSION && BOOT_UI_VERSION !== '__AIRIG_UI_VERSION__') {
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== `airig-studio-shell-${BOOT_UI_VERSION}`)
            .map((k) => caches.delete(k))
        )
      )
      .catch(() => {});
  }
  dashboardController.init();
  liveController = createLiveController({
    getStatus: () => state.status,
    isStreaming: () => state.streaming,
    stopGeneration,
    uploadMediaBlob: uploadLiveMediaBlob,
    attachAssistantVoiceClip,
    runLiveTurn: runLiveConversationTurn,
    toast,
  });
  liveController.init();
  loadPrefs();
  setupEvents();
  registerServiceWorker();

  state.activeConv = makeFreshConversation();
  syncParamsUiFromConv();
  renderChatView();

  const initRoute = resolveInitialWorkspaceRoute();
  setWorkspaceView(initRoute.view, initRoute.subTab, false);

  const auth = await refreshAuthStatus();
  if (!auth || !auth.enabled || auth.authenticated) {
    await loadAuthenticatedAppData();
  }

  // Handle PWA shortcut `/?new=1`
  const params = new URLSearchParams(location.search);
  if (params.get('new') === '1') {
    history.replaceState({}, '', '/');
    startNewChat();
  }

  setInterval(() => {
    if (document.visibilityState === 'visible') {
      pollStatus();
    }
  }, 4000);
}

boot();
