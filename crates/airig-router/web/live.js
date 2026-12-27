// AI-Rig Live Real-Time Camera, Screen, Voice & Voice-Profile Studio
// Supports dual-engine STT (Local Pure-Rust Whisper /v1/audio/transcriptions + Browser SpeechRecognition),
// dual-engine real-time sentence-pipelined TTS (Browser SpeechSynthesis + Local /v1/audio/speech WAV),
// turn-level WAV archival & instant Voice Replayer, Voice Profile reference enrollment (/v1/audio/voices)
// for zero-shot voice cloning, 16 kHz circular pre-roll VAD with automatic barge-in interruption,
// perceptual 32x32 luma scene-change frame gating, and full-stage + Picture-in-Picture modes.

import { escapeHtml } from './markdown.js?v=__AIRIG_UI_VERSION__';

const LS_LIVE_PREFS_KEY = 'airig_live_prefs_v1';
const TARGET_SR = 16000;
const PREROLL_SAMPLES = Math.floor(TARGET_SR * 0.38); // 380 ms pre-roll so initial consonants never clip
const MAX_UTTERANCE_SAMPLES = TARGET_SR * 26; // 26 s auto-commit cap
const MIN_SPEECH_MS = 240;
const BARGE_IN_SUSTAIN_MS = 240;
const POST_TTS_COOLDOWN_MS = 220;

const DEFAULT_LIVE_PREFS = {
  sttMode: 'auto', // 'auto' | 'whisper' | 'browser'
  ttsMode: 'auto', // 'auto' | 'browser' | 'server' | 'off'
  language: 'auto', // 'auto' | 'en' | 'pl' | 'de' | 'es' | 'fr' | 'ja' | 'zh'
  framePolicy: 'smart', // 'smart' | 'always' | 'manual'
  resolution: 'fast', // 'fast' (672px ~155 tok) | 'hd' (1008px ~352 tok)
  liveThinking: 'off', // 'off' | 'minimal' | 'inherit'
  speechSpeed: 1.06,
  silenceHoldMs: 760,
  autoBargeIn: true,
  archiveTurnAudio: true, // Persist user & synthesized WAV turns in /v1/files for Replay & Voice Cloning
  browserVoiceURI: '',
  serverVoiceId: 'slt',
};

export function encodePcm16WavBlob(floatSamples, sampleRate = TARGET_SR) {
  const numSamples = floatSamples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i += 1) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Concatenate multiple mono 16-bit PCM RIFF/WAVE ArrayBuffers (e.g. sentence-pipelined TTS chunks)
 * into a single gapless WAV Blob for persistent turn replay.
 */
export function mergePcm16WavBuffers(wavBuffers) {
  if (!Array.isArray(wavBuffers) || !wavBuffers.length) return null;
  let sampleRate = 22050;
  const pcmSlices = [];
  let totalPcmBytes = 0;

  for (const buf of wavBuffers) {
    if (!buf || buf.byteLength < 44) continue;
    const view = new DataView(buf);
    if (view.getUint32(0, false) !== 0x52494646) continue; // 'RIFF'
    let pos = 12;
    let sr = sampleRate;
    while (pos + 8 <= buf.byteLength) {
      const id = view.getUint32(pos, false);
      const sz = view.getUint32(pos + 4, true);
      pos += 8;
      const end = Math.min(buf.byteLength, pos + sz);
      if (id === 0x666d7420 && sz >= 16) {
        // 'fmt '
        sr = view.getUint32(pos + 4, true) || sampleRate;
      } else if (id === 0x64617461) {
        // 'data'
        sampleRate = sr;
        const slice = new Uint8Array(buf, pos, end - pos);
        pcmSlices.push(slice);
        totalPcmBytes += slice.byteLength;
        break;
      }
      pos = end + (sz & 1);
    }
  }

  if (!totalPcmBytes) return null;
  const out = new ArrayBuffer(44 + totalPcmBytes);
  const view = new DataView(out);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i += 1) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + totalPcmBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, totalPcmBytes, true);

  const dst = new Uint8Array(out, 44);
  let off = 0;
  for (const s of pcmSlices) {
    dst.set(s, off);
    off += s.byteLength;
  }
  return {
    blob: new Blob([out], { type: 'audio/wav' }),
    durationSec: totalPcmBytes / 2 / Math.max(1, sampleRate),
  };
}

/**
 * Strip Markdown syntax, raw URLs, and verbose code blocks into clean natural spoken prose.
 */
export function cleanMarkdownForSpeech(raw) {
  if (!raw) return '';
  let s = String(raw);
  s = s.replace(/```[\s\S]*?```/g, ' I put the code snippet in the chat. ');
  const openFence = s.indexOf('```');
  if (openFence !== -1) {
    s = `${s.slice(0, openFence)} I am writing the code in the chat. `;
  }
  s = s.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
  s = s.replace(/https?:\/\/\S+/g, 'link');
  s = s.replace(/`([^`]+)`/g, '$1');
  s = s.replace(/^#{1,6}\s+/gm, '');
  s = s.replace(/^\s*[-*+]\s+/gm, '');
  s = s.replace(/^\s*>\s+/gm, '');
  s = s.replace(/[*_~]+/g, '');
  s = s.replace(/\s+/g, ' ').trim();
  return s;
}

class StreamingSpeechSplitter {
  constructor(onSentence) {
    this.onSentence = onSentence;
    this.rawFull = '';
    this.spokenCleanLen = 0;
    this.emittedCount = 0;
  }

  reset() {
    this.rawFull = '';
    this.spokenCleanLen = 0;
    this.emittedCount = 0;
  }

  pushRawFull(fullMarkdown) {
    this.rawFull = fullMarkdown || '';
    const clean = cleanMarkdownForSpeech(this.rawFull);
    if (clean.length <= this.spokenCleanLen) return;

    while (true) {
      const pending = clean.slice(this.spokenCleanLen);
      if (!pending.trim()) break;
      const minChunk = this.emittedCount === 0 ? 22 : 42;
      let cutIdx = -1;

      for (let i = 0; i < pending.length - 1; i += 1) {
        const ch = pending[i];
        const nxt = pending[i + 1];
        if ((ch === '.' || ch === '!' || ch === '?') && /\s/.test(nxt) && i + 1 >= minChunk) {
          const prev = i > 0 ? pending[i - 1] : '';
          if (ch === '.' && /\d/.test(prev) && i < 28) continue;
          cutIdx = i + 1;
          break;
        }
      }

      if (cutIdx === -1 && pending.length >= (this.emittedCount === 0 ? 84 : 150)) {
        for (let i = 36; i < pending.length - 1; i += 1) {
          const ch = pending[i];
          const nxt = pending[i + 1];
          if ((ch === ',' || ch === ':' || ch === ';' || ch === '—') && /\s/.test(nxt)) {
            cutIdx = i + 1;
            break;
          }
        }
      }

      if (cutIdx === -1) break;
      const piece = pending.slice(0, cutIdx).trim();
      this.spokenCleanLen += cutIdx;
      if (piece) {
        this.emittedCount += 1;
        this.onSentence(piece);
      }
    }
  }

  flush() {
    const clean = cleanMarkdownForSpeech(this.rawFull);
    const tail = clean.slice(this.spokenCleanLen).trim();
    this.spokenCleanLen = clean.length;
    if (tail) {
      this.emittedCount += 1;
      this.onSentence(tail);
    }
  }
}

export function createLiveController({
  getStatus,
  isStreaming,
  stopGeneration,
  uploadMediaBlob,
  attachAssistantVoiceClip,
  runLiveTurn,
  toast,
}) {
  const $ = (id) => document.getElementById(id);

  const prefs = { ...DEFAULT_LIVE_PREFS };
  try {
    const saved = JSON.parse(localStorage.getItem(LS_LIVE_PREFS_KEY) || '{}');
    Object.assign(prefs, saved);
  } catch {
    // ignore storage restrictions
  }

  const savePrefs = () => {
    try {
      localStorage.setItem(LS_LIVE_PREFS_KEY, JSON.stringify(prefs));
    } catch {
      // ignore
    }
  };

  const live = {
    active: false,
    pip: false,
    settingsOpen: false,
    phase: 'idle',
    micMuted: false,
    cameraEnabled: true,
    screenSharing: false,
    facingMode: 'user',
    videoDeviceId: '',
    videoDevices: [],
    mediaStream: null,
    audioStream: null,
    audioCtx: null,
    micSource: null,
    micAnalyser: null,
    ttsAnalyser: null,
    ttsGain: null,
    processorNode: null,
    zeroGain: null,

    // 16 kHz circular pre-roll + utterance accumulator
    prerollRing: new Float32Array(PREROLL_SAMPLES),
    prerollWritePos: 0,
    prerollFilled: 0,
    utteranceChunks: [],
    utteranceSamples: 0,
    noiseFloor: 0.006,
    micRms: 0,
    ttsRms: 0,
    speechActive: false,
    speechStartMs: 0,
    lastVoiceMs: 0,
    bargeInAboveSinceMs: 0,
    cooldownUntilMs: 0,
    holdToTalkActive: false,

    // Reference voice sample recording state (Voice Cloner Lab)
    recordingRefSample: false,
    refSampleChunks: [],
    refSampleSamples: 0,
    stagedRefBlob: null,
    stagedRefUrl: null,
    voicesCatalog: { builtin: [], profiles: [], cloner_active: false },
    previewAudio: null,

    // Browser Web SpeechRecognition state
    recognition: null,
    browserInterimText: '',
    browserFinalText: '',
    browserSttBroken: false,

    // Visual frame tracking & perceptual 32x32 luma diff
    lastFrameLuma: null,
    lastFrameSentAt: 0,
    lastSceneDiffPct: 100,
    pinnedFrameBlob: null,
    pinnedFrameDims: '',
    pinnedFrameThumbUrl: null,
    turnCount: 0,

    // TTS playback queue & turn WAV collector for Replayer
    ttsQueue: [],
    ttsPlaying: false,
    turnWavBuffers: [],
    turnAsstMsgId: null,
    turnFinishedSse: false,
    activeAudioSource: null,
    activeUtterance: null,
    ttsGenId: 0,
    splitter: null,

    userCaption: '',
    asstCaption: '',
    lastMetricsText: '',
    orbRaf: null,
  };

  live.splitter = new StreamingSpeechSplitter((sentence) => {
    enqueueSpeechSentence(sentence);
  });

  // ============================================================
  // Engine Selection Helpers
  // ============================================================

  function getBrowserSpeechRecognitionCtor() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
  }

  function resolveEffectiveSttEngine() {
    const serverStt = Boolean(getStatus()?.audio?.stt_enabled);
    const hasBrowserStt = Boolean(getBrowserSpeechRecognitionCtor()) && !live.browserSttBroken;
    if (prefs.sttMode === 'whisper') {
      return serverStt ? 'whisper' : hasBrowserStt ? 'browser' : 'none';
    }
    if (prefs.sttMode === 'browser') {
      return hasBrowserStt ? 'browser' : serverStt ? 'whisper' : 'none';
    }
    if (serverStt) return 'whisper';
    if (hasBrowserStt) return 'browser';
    return 'none';
  }

  function resolveEffectiveTtsEngine() {
    if (prefs.ttsMode === 'off') return 'off';
    const serverTts = Boolean(getStatus()?.audio?.tts_enabled);
    const voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
    const hasBrowserVoices = Array.isArray(voices) && voices.length > 0;
    // If the user explicitly selected an enrolled custom Voice Profile (`voice_*`), route via Server TTS / Cloner!
    if (
      prefs.ttsMode === 'server' ||
      (prefs.ttsMode === 'auto' && String(prefs.serverVoiceId || '').startsWith('voice_') && serverTts)
    ) {
      return serverTts ? 'server' : hasBrowserVoices ? 'browser' : 'off';
    }
    if (prefs.ttsMode === 'browser') {
      return hasBrowserVoices ? 'browser' : serverTts ? 'server' : 'off';
    }
    if (hasBrowserVoices) return 'browser';
    if (serverTts) return 'server';
    return 'off';
  }

  // ============================================================
  // UI Sync & Status Rendering
  // ============================================================

  function setPhase(nextPhase) {
    live.phase = nextPhase;
    updateLiveHud();
  }

  function updateLiveHud() {
    if (!live.active) return;
    const overlay = $('live-overlay');
    if (!overlay) return;

    overlay.classList.toggle('pip-mode', live.pip);
    overlay.dataset.phase = live.phase;

    const status = getStatus();
    const visionEnabled = Boolean(status?.vision?.enabled);
    const sttEng = resolveEffectiveSttEngine();
    const ttsEng = resolveEffectiveTtsEngine();

    const phaseLabels = {
      idle: 'Ready',
      listening: live.recordingRefSample
        ? 'Recording voice sample…'
        : live.holdToTalkActive
          ? 'Recording (Hold)…'
          : 'Listening…',
      capturing_speech: 'Hearing you…',
      transcribing: 'Transcribing locally…',
      thinking: 'Seeing & thinking…',
      speaking: prefs.autoBargeIn ? 'Speaking · Talk to interrupt' : 'Speaking…',
      muted: 'Mic muted',
    };
    const badgeEl = $('live-phase-label');
    if (badgeEl) badgeEl.textContent = phaseLabels[live.phase] || 'Live';

    const metaEl = $('live-engine-pills');
    if (metaEl) {
      const visText =
        live.cameraEnabled || live.screenSharing
          ? visionEnabled
            ? `Vision: ${status?.vision?.projector_type || 'mmproj'}`
            : 'Text Model (No mmproj)'
          : 'Voice Only';
      const sttText =
        sttEng === 'whisper'
          ? `STT: ${status?.audio?.stt_model || 'Local Whisper'}`
          : sttEng === 'browser'
            ? 'STT: Web Speech'
            : 'STT: Type Only';
      const profMatch = (live.voicesCatalog.profiles || []).find(
        (p) => p.id === prefs.serverVoiceId
      );
      const ttsText =
        ttsEng === 'browser'
          ? 'Voice: Device'
          : ttsEng === 'server'
            ? profMatch
              ? `Voice: ${profMatch.name}`
              : `Voice: Local (${status?.audio?.tts_backend || 'WAV'})`
            : 'Voice: Muted';
      metaEl.innerHTML = [
        `<span class="live-pill ${visionEnabled || (!live.cameraEnabled && !live.screenSharing) ? '' : 'warn'}">${escapeHtml(visText)}</span>`,
        `<span class="live-pill">${escapeHtml(sttText)}</span>`,
        `<span class="live-pill">${escapeHtml(ttsText)}</span>`,
        live.lastMetricsText
          ? `<span class="live-pill accent mono">${escapeHtml(live.lastMetricsText)}</span>`
          : '',
      ].join('');
    }

    const vidWrap = $('live-video-stage');
    if (vidWrap) {
      const showVideo = (live.cameraEnabled || live.screenSharing) && Boolean(live.mediaStream);
      vidWrap.classList.toggle('video-hidden', !showVideo);
      const vid = $('live-video');
      if (vid) {
        const shouldMirror = !live.screenSharing && live.facingMode === 'user';
        vid.classList.toggle('mirrored', shouldMirror);
        vid.classList.toggle('screen-fit', live.screenSharing);
      }
    }

    $('btn-live-mic')?.classList.toggle('muted', live.micMuted);
    $('btn-live-mic')?.setAttribute('aria-pressed', String(!live.micMuted));
    $('live-mic-on-ic')?.classList.toggle('hidden', live.micMuted);
    $('live-mic-off-ic')?.classList.toggle('hidden', !live.micMuted);

    $('btn-live-cam')?.classList.toggle('off', !live.cameraEnabled && !live.screenSharing);
    $('live-cam-on-ic')?.classList.toggle('hidden', !live.cameraEnabled);
    $('live-cam-off-ic')?.classList.toggle('hidden', live.cameraEnabled);

    $('btn-live-screen')?.classList.toggle('active', live.screenSharing);
    $('btn-live-snap')?.classList.toggle('pinned', Boolean(live.pinnedFrameBlob));

    const actBtn = $('btn-live-action');
    const actLbl = $('live-action-label');
    if (actBtn && actLbl) {
      if (live.phase === 'speaking' || isStreaming()) {
        actBtn.className = 'live-ctl-btn interrupt';
        actLbl.textContent = 'Interrupt';
      } else if (live.speechActive || live.browserInterimText.trim()) {
        actBtn.className = 'live-ctl-btn send-now';
        actLbl.textContent = 'Send Now';
      } else {
        actBtn.className = 'live-ctl-btn ptt';
        actLbl.textContent = 'Hold Space / Talk';
      }
    }

    const userCap = $('live-caption-user');
    const asstCap = $('live-caption-asst');
    if (userCap) {
      const activeTranscript =
        live.browserInterimText || live.browserFinalText || live.userCaption;
      userCap.textContent = activeTranscript || '';
      userCap.classList.toggle('hidden', !activeTranscript);
    }
    if (asstCap) {
      asstCap.textContent = live.asstCaption || '';
      asstCap.classList.toggle('hidden', !live.asstCaption);
    }
  }

  // ============================================================
  // Camera, Screen Share & Perceptual Frame Gating
  // ============================================================

  async function refreshVideoDeviceList() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      live.videoDevices = list.filter((d) => d.kind === 'videoinput');
      const sel = $('live-camera-device');
      if (sel) {
        sel.innerHTML =
          `<option value="">Auto (${live.facingMode === 'environment' ? 'Rear' : 'Front'})</option>` +
          live.videoDevices
            .map(
              (d, idx) =>
                `<option value="${escapeHtml(d.deviceId)}" ${d.deviceId === live.videoDeviceId ? 'selected' : ''}>${escapeHtml(d.label || `Camera ${idx + 1}`)}</option>`
            )
            .join('');
      }
    } catch {
      // ignore
    }
  }

  function stopVideoStream() {
    if (live.mediaStream) {
      live.mediaStream.getTracks().forEach((t) => t.stop());
      live.mediaStream = null;
    }
    const vid = $('live-video');
    if (vid) vid.srcObject = null;
  }

  async function startCameraStream() {
    stopVideoStream();
    live.screenSharing = false;
    if (!live.cameraEnabled) {
      updateLiveHud();
      return false;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      toast(
        'Camera access requires HTTPS (e.g. :8443 / Tailscale) or http://localhost.',
        'error',
        5200
      );
      live.cameraEnabled = false;
      updateLiveHud();
      return false;
    }

    const idealLong = prefs.resolution === 'hd' ? 1280 : 960;
    const idealShort = prefs.resolution === 'hd' ? 720 : 540;
    const videoConstraints = live.videoDeviceId
      ? {
          deviceId: { exact: live.videoDeviceId },
          width: { ideal: idealLong },
          height: { ideal: idealShort },
        }
      : {
          facingMode: { ideal: live.facingMode },
          width: { ideal: idealLong },
          height: { ideal: idealShort },
        };

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      live.mediaStream = stream;
      live.lastFrameLuma = null;
      const vid = $('live-video');
      if (vid) {
        vid.srcObject = stream;
        await vid.play().catch(() => {});
      }
      await refreshVideoDeviceList();
      updateLiveHud();
      return true;
    } catch (err) {
      toast(
        `Camera unavailable (${err.message || err.name}) — continuing in Voice Live mode.`,
        'info',
        4200
      );
      live.cameraEnabled = false;
      updateLiveHud();
      return false;
    }
  }

  async function toggleScreenShare() {
    if (live.screenSharing) {
      live.screenSharing = false;
      if (live.cameraEnabled) await startCameraStream();
      else stopVideoStream();
      updateLiveHud();
      return;
    }
    if (!navigator.mediaDevices?.getDisplayMedia) {
      toast('Screen sharing is not supported in this browser.', 'error');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 15, max: 30 } },
        audio: false,
      });
      stopVideoStream();
      live.screenSharing = true;
      live.mediaStream = stream;
      live.lastFrameLuma = null;
      const vid = $('live-video');
      if (vid) {
        vid.srcObject = stream;
        await vid.play().catch(() => {});
      }
      const track = stream.getVideoTracks()[0];
      if (track) {
        track.addEventListener('ended', () => {
          if (!live.active) return;
          live.screenSharing = false;
          if (live.cameraEnabled) startCameraStream();
          else {
            stopVideoStream();
            updateLiveHud();
          }
        });
      }
      updateLiveHud();
      toast('Screen share active — AI-Rig can see your shared window', 'ok', 2600);
    } catch (err) {
      if (err?.name !== 'NotAllowedError') {
        toast(`Screen share failed: ${err.message}`, 'error');
      }
    }
  }

  async function flipCamera() {
    if (live.screenSharing) {
      live.screenSharing = false;
      live.cameraEnabled = true;
    } else if (!live.cameraEnabled) {
      live.cameraEnabled = true;
    } else if (live.videoDevices.length > 1 && live.videoDeviceId) {
      const idx = live.videoDevices.findIndex((d) => d.deviceId === live.videoDeviceId);
      const next = live.videoDevices[(idx + 1) % live.videoDevices.length];
      live.videoDeviceId = next?.deviceId || '';
    } else {
      live.videoDeviceId = '';
      live.facingMode = live.facingMode === 'user' ? 'environment' : 'user';
    }
    await startCameraStream();
  }

  function computeLuma32FromVideo(vid) {
    let diffCanvas = live._diffCanvas;
    if (!diffCanvas) {
      diffCanvas = document.createElement('canvas');
      diffCanvas.width = 32;
      diffCanvas.height = 32;
      live._diffCanvas = diffCanvas;
    }
    const ctx = diffCanvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(vid, 0, 0, 32, 32);
    const data = ctx.getImageData(0, 0, 32, 32).data;
    const luma = new Float32Array(1024);
    for (let i = 0; i < 1024; i += 1) {
      const p = i * 4;
      luma[i] = (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]) / 255;
    }
    return luma;
  }

  function lumaDiffPercent(a, b) {
    if (!a || !b || a.length !== b.length) return 100;
    let sum = 0;
    for (let i = 0; i < a.length; i += 1) sum += Math.abs(a[i] - b[i]);
    return (sum / a.length) * 100;
  }

  function flashFrameBadge(label) {
    const el = $('live-frame-badge');
    if (!el) return;
    el.textContent = label;
    el.classList.remove('hidden');
    clearTimeout(live._badgeTimer);
    live._badgeTimer = setTimeout(() => {
      el.classList.add('hidden');
    }, 2600);
  }

  async function captureFrameIfNeeded(force = false) {
    if (live.pinnedFrameBlob) {
      const blob = live.pinnedFrameBlob;
      const dims = live.pinnedFrameDims || '';
      clearPinnedSnapshot();
      flashFrameBadge(`Pinned Frame ${dims}`);
      return blob;
    }

    const status = getStatus();
    if (status && !status.vision?.enabled) return null;
    if (!live.cameraEnabled && !live.screenSharing) return null;

    const vid = $('live-video');
    if (!vid || !live.mediaStream || vid.readyState < 2 || !vid.videoWidth || !vid.videoHeight) {
      return null;
    }
    if (!force && prefs.framePolicy === 'manual') return null;

    const curLuma = computeLuma32FromVideo(vid);
    const diffPct = lumaDiffPercent(curLuma, live.lastFrameLuma);
    live.lastSceneDiffPct = diffPct;
    const ageMs = Date.now() - live.lastFrameSentAt;

    if (!force && prefs.framePolicy === 'smart') {
      const isFirstVisualTurn = !live.lastFrameLuma;
      if (!isFirstVisualTurn && diffPct < 6.2 && ageMs < 22000) {
        flashFrameBadge(`KV Visual Reuse (Δ ${diffPct.toFixed(1)}%)`);
        return null;
      }
    }

    const maxEdge = live.screenSharing || prefs.resolution === 'hd' ? 1008 : 672;
    const vw = vid.videoWidth;
    const vh = vid.videoHeight;
    const scale = Math.min(1, maxEdge / Math.max(vw, vh));
    const outW = Math.max(64, Math.round(vw * scale));
    const outH = Math.max(64, Math.round(vh * scale));

    let capCanvas = live._capCanvas;
    if (!capCanvas) {
      capCanvas = document.createElement('canvas');
      live._capCanvas = capCanvas;
    }
    capCanvas.width = outW;
    capCanvas.height = outH;
    capCanvas.getContext('2d').drawImage(vid, 0, 0, outW, outH);

    const blob = await new Promise((resolve) =>
      capCanvas.toBlob(resolve, 'image/jpeg', live.screenSharing ? 0.88 : 0.83)
    );
    if (blob) {
      live.lastFrameLuma = curLuma;
      live.lastFrameSentAt = Date.now();
      const tag =
        live.turnCount === 0 || diffPct >= 99
          ? `Frame ${outW}×${outH}`
          : `Frame ${outW}×${outH} · Δ ${diffPct.toFixed(0)}%`;
      flashFrameBadge(tag);
    }
    return blob;
  }

  function clearPinnedSnapshot() {
    live.pinnedFrameBlob = null;
    live.pinnedFrameDims = '';
    if (live.pinnedFrameThumbUrl) {
      URL.revokeObjectURL(live.pinnedFrameThumbUrl);
      live.pinnedFrameThumbUrl = null;
    }
    $('live-pinned-snap')?.classList.add('hidden');
    updateLiveHud();
  }

  async function pinManualSnapshot() {
    const vid = $('live-video');
    if ((!live.cameraEnabled && !live.screenSharing) || !vid || !vid.videoWidth) {
      toast('Enable Camera or Screen Share first to snap a frame.', 'info');
      return;
    }
    const maxEdge = live.screenSharing || prefs.resolution === 'hd' ? 1008 : 672;
    const scale = Math.min(1, maxEdge / Math.max(vid.videoWidth, vid.videoHeight));
    const outW = Math.max(64, Math.round(vid.videoWidth * scale));
    const outH = Math.max(64, Math.round(vid.videoHeight * scale));
    let capCanvas = live._capCanvas;
    if (!capCanvas) {
      capCanvas = document.createElement('canvas');
      live._capCanvas = capCanvas;
    }
    capCanvas.width = outW;
    capCanvas.height = outH;
    capCanvas.getContext('2d').drawImage(vid, 0, 0, outW, outH);
    const blob = await new Promise((resolve) => capCanvas.toBlob(resolve, 'image/jpeg', 0.86));
    if (!blob) return;

    clearPinnedSnapshot();
    live.pinnedFrameBlob = blob;
    live.pinnedFrameDims = `${outW}×${outH}`;
    live.pinnedFrameThumbUrl = URL.createObjectURL(blob);
    live.lastFrameLuma = computeLuma32FromVideo(vid);
    live.lastFrameSentAt = Date.now();

    const img = $('live-pinned-img');
    if (img) img.src = live.pinnedFrameThumbUrl;
    $('live-pinned-snap')?.classList.remove('hidden');
    flashFrameBadge(`Pinned ${outW}×${outH} for next turn`);
    updateLiveHud();
  }

  // ============================================================
  // Web Audio 16 kHz Downsampler, Pre-Roll Ring Buffer, VAD & Voice Lab Recorder
  // ============================================================

  function resetUtteranceBuffers() {
    live.utteranceChunks = [];
    live.utteranceSamples = 0;
    live.speechActive = false;
    live.speechStartMs = 0;
    live.bargeInAboveSinceMs = 0;
  }

  function pushPrerollSamples(chunk16k) {
    const ring = live.prerollRing;
    const cap = ring.length;
    for (let i = 0; i < chunk16k.length; i += 1) {
      ring[live.prerollWritePos] = chunk16k[i];
      live.prerollWritePos = (live.prerollWritePos + 1) % cap;
      if (live.prerollFilled < cap) live.prerollFilled += 1;
    }
  }

  function snapshotPreroll() {
    const n = live.prerollFilled;
    if (n === 0) return new Float32Array(0);
    const out = new Float32Array(n);
    const ring = live.prerollRing;
    const cap = ring.length;
    let readPos = (live.prerollWritePos - n + cap) % cap;
    for (let i = 0; i < n; i += 1) {
      out[i] = ring[readPos];
      readPos = (readPos + 1) % cap;
    }
    return out;
  }

  function downsampleTo16k(inputFloat32, inRate) {
    if (inRate === TARGET_SR) return new Float32Array(inputFloat32);
    const ratio = inRate / TARGET_SR;
    const outLen = Math.floor(inputFloat32.length / ratio);
    if (outLen <= 0) return new Float32Array(0);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i += 1) {
      const start = Math.floor(i * ratio);
      const end = Math.min(inputFloat32.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j += 1) sum += inputFloat32[j];
      out[i] = sum / (end - start);
    }
    return out;
  }

  function handleMicPcmFrame(rawChannel, sampleRate) {
    if (!live.active) {
      live.micRms = 0;
      return;
    }

    let sq = 0;
    for (let i = 0; i < rawChannel.length; i += 1) {
      const v = rawChannel[i];
      sq += v * v;
    }
    const rms = Math.sqrt(sq / Math.max(1, rawChannel.length));
    live.micRms = live.micRms * 0.62 + rms * 0.38;

    const pcm16k = downsampleTo16k(rawChannel, sampleRate);

    // If user is recording a Voice Profile reference sample in Voice Cloner Lab, divert audio there!
    if (live.recordingRefSample) {
      live.refSampleChunks.push(pcm16k);
      live.refSampleSamples += pcm16k.length;
      const sec = live.refSampleSamples / TARGET_SR;
      const metaEl = $('voice-staged-meta');
      if (metaEl) metaEl.textContent = `Recording reference sample… ${sec.toFixed(1)}s / 15.0s`;
      if (sec >= 15.0) {
        finishReferenceSampleRecording();
      }
      return;
    }

    if (live.micMuted) {
      live.micRms = 0;
      return;
    }

    const now = performance.now();
    if (!live.speechActive && live.phase !== 'speaking' && rms < live.noiseFloor * 2.1) {
      live.noiseFloor = Math.max(0.003, Math.min(0.035, live.noiseFloor * 0.96 + rms * 0.04));
    }

    // 1. Automatic Barge-In while assistant is speaking or streaming
    if ((live.phase === 'speaking' || isStreaming()) && !live.holdToTalkActive) {
      pushPrerollSamples(pcm16k);
      if (!prefs.autoBargeIn) return;
      const bargeThresh = Math.max(0.045, live.noiseFloor * 4.2);
      if (rms >= bargeThresh) {
        if (!live.bargeInAboveSinceMs) live.bargeInAboveSinceMs = now;
        else if (now - live.bargeInAboveSinceMs >= BARGE_IN_SUSTAIN_MS) {
          triggerBargeIn(true, pcm16k);
        }
      } else {
        live.bargeInAboveSinceMs = 0;
      }
      return;
    }

    if (now < live.cooldownUntilMs && !live.holdToTalkActive) {
      pushPrerollSamples(pcm16k);
      return;
    }

    if (resolveEffectiveSttEngine() === 'browser' && !live.holdToTalkActive) {
      pushPrerollSamples(pcm16k);
      return;
    }

    // 2. Local Whisper VAD / Hold-to-Talk utterance capture
    const onsetThresh = Math.max(0.014, Math.min(0.055, live.noiseFloor * 2.75));
    const keepThresh = onsetThresh * 0.68;

    if (live.holdToTalkActive) {
      if (!live.speechActive) {
        live.speechActive = true;
        live.speechStartMs = now;
        const pre = snapshotPreroll();
        if (pre.length) {
          live.utteranceChunks.push(pre);
          live.utteranceSamples += pre.length;
        }
        setPhase('capturing_speech');
      }
      live.utteranceChunks.push(pcm16k);
      live.utteranceSamples += pcm16k.length;
      live.lastVoiceMs = now;
      return;
    }

    if (!live.speechActive) {
      pushPrerollSamples(pcm16k);
      if (
        live.phase !== 'transcribing' &&
        live.phase !== 'thinking' &&
        rms >= onsetThresh
      ) {
        live.speechActive = true;
        live.speechStartMs = now;
        live.lastVoiceMs = now;
        const pre = snapshotPreroll();
        live.utteranceChunks = pre.length ? [pre, pcm16k] : [pcm16k];
        live.utteranceSamples = (pre.length || 0) + pcm16k.length;
        live.userCaption = 'Listening…';
        setPhase('capturing_speech');
      }
      return;
    }

    live.utteranceChunks.push(pcm16k);
    live.utteranceSamples += pcm16k.length;
    if (rms >= keepThresh) {
      live.lastVoiceMs = now;
    }

    const silenceElapsed = now - live.lastVoiceMs;
    const totalSpeechMs = now - live.speechStartMs;
    if (
      silenceElapsed >= Number(prefs.silenceHoldMs || 760) ||
      live.utteranceSamples >= MAX_UTTERANCE_SAMPLES
    ) {
      if (totalSpeechMs < MIN_SPEECH_MS) {
        resetUtteranceBuffers();
        live.userCaption = '';
        setPhase('listening');
      } else {
        commitRecordedWhisperUtterance();
      }
    }
  }

  async function startMicrophonePipeline() {
    if (!navigator.mediaDevices?.getUserMedia) {
      toast('Microphone requires HTTPS (:8443 / Tailscale) or http://localhost.', 'error', 5200);
      live.micMuted = true;
      setPhase('muted');
      return false;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
        video: false,
      });
      live.audioStream = stream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = live.audioCtx || new AudioCtx();
      live.audioCtx = ctx;
      if (ctx.state === 'suspended') {
        await ctx.resume().catch(() => {});
      }

      const micSource = ctx.createMediaStreamSource(stream);
      const micAnalyser = ctx.createAnalyser();
      micAnalyser.fftSize = 256;
      micAnalyser.smoothingTimeConstant = 0.76;

      const ttsAnalyser = ctx.createAnalyser();
      ttsAnalyser.fftSize = 256;
      ttsAnalyser.smoothingTimeConstant = 0.72;
      const ttsGain = ctx.createGain();
      ttsGain.gain.value = 1.0;
      ttsGain.connect(ttsAnalyser);
      ttsAnalyser.connect(ctx.destination);

      const proc = ctx.createScriptProcessor(2048, 1, 1);
      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;

      micSource.connect(micAnalyser);
      micAnalyser.connect(proc);
      proc.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      proc.onaudioprocess = (ev) => {
        const ch0 = ev.inputBuffer.getChannelData(0);
        handleMicPcmFrame(ch0, ctx.sampleRate);
      };

      live.micSource = micSource;
      live.micAnalyser = micAnalyser;
      live.ttsAnalyser = ttsAnalyser;
      live.ttsGain = ttsGain;
      live.processorNode = proc;
      live.zeroGain = zeroGain;

      syncSpeechRecognitionLifecycle();
      if (!live.micMuted) setPhase('listening');
      return true;
    } catch (err) {
      toast(
        `Microphone unavailable (${err.message || err.name}) — you can still type with live camera!`,
        'error',
        5000
      );
      live.micMuted = true;
      setPhase('muted');
      return false;
    }
  }

  function stopMicrophonePipeline() {
    stopBrowserRecognition();
    if (live.processorNode) {
      live.processorNode.onaudioprocess = null;
      try {
        live.processorNode.disconnect();
      } catch {
        // ignore
      }
      live.processorNode = null;
    }
    if (live.micSource) {
      try {
        live.micSource.disconnect();
      } catch {
        // ignore
      }
      live.micSource = null;
    }
    if (live.audioStream) {
      live.audioStream.getTracks().forEach((t) => t.stop());
      live.audioStream = null;
    }
  }

  // ============================================================
  // Browser Web SpeechRecognition Lifecycle (Optional / Fallback Mode)
  // ============================================================

  function stopBrowserRecognition() {
    const rec = live.recognition;
    live.recognition = null;
    live.browserInterimText = '';
    if (rec) {
      rec.onresult = null;
      rec.onerror = null;
      rec.onend = null;
      try {
        rec.abort();
      } catch {
        // ignore
      }
    }
  }

  function syncSpeechRecognitionLifecycle() {
    if (
      !live.active ||
      live.micMuted ||
      live.recordingRefSample ||
      resolveEffectiveSttEngine() !== 'browser' ||
      live.phase === 'thinking' ||
      live.phase === 'speaking'
    ) {
      stopBrowserRecognition();
      return;
    }
    if (live.recognition) return;
    const Ctor = getBrowserSpeechRecognitionCtor();
    if (!Ctor) return;

    const rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang =
      prefs.language && prefs.language !== 'auto'
        ? prefs.language
        : navigator.language || 'en-US';

    let silenceCommitTimer = null;
    const scheduleBrowserCommit = () => {
      clearTimeout(silenceCommitTimer);
      silenceCommitTimer = setTimeout(() => {
        const combined = `${live.browserFinalText} ${live.browserInterimText}`.trim();
        if (combined && live.active && live.phase !== 'thinking') {
          live.browserFinalText = '';
          live.browserInterimText = '';
          stopBrowserRecognition();
          submitSpokenTurn(combined);
        }
      }, Number(prefs.silenceHoldMs || 760));
    };

    rec.onresult = (event) => {
      let interim = '';
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const r = event.results[i];
        const txt = r[0]?.transcript || '';
        if (r.isFinal) {
          live.browserFinalText = `${live.browserFinalText} ${txt}`.trim();
        } else {
          interim += txt;
        }
      }
      live.browserInterimText = interim.trim();
      updateLiveHud();
      if (live.browserFinalText || live.browserInterimText) {
        scheduleBrowserCommit();
      }
    };

    rec.onerror = (ev) => {
      clearTimeout(silenceCommitTimer);
      if (ev.error === 'network' || ev.error === 'service-not-allowed') {
        live.browserSttBroken = true;
        stopBrowserRecognition();
        if (getStatus()?.audio?.stt_enabled) {
          toast(
            'Browser Speech API unavailable — switched automatically to Local Pure-Rust Whisper.',
            'info',
            4000
          );
          setPhase('listening');
        } else {
          toast(`Browser Speech API error (${ev.error}).`, 'error', 4200);
        }
      }
    };

    rec.onend = () => {
      clearTimeout(silenceCommitTimer);
      if (live.recognition === rec) {
        live.recognition = null;
        if (
          live.active &&
          !live.micMuted &&
          resolveEffectiveSttEngine() === 'browser' &&
          live.phase === 'listening'
        ) {
          setTimeout(() => syncSpeechRecognitionLifecycle(), 140);
        }
      }
    };

    live.recognition = rec;
    try {
      rec.start();
    } catch {
      live.recognition = null;
    }
  }

  // ============================================================
  // Local Pure-Rust Whisper Transcription & Turn Dispatch
  // ============================================================

  async function commitRecordedWhisperUtterance() {
    if (!live.utteranceSamples || !live.utteranceChunks.length) {
      resetUtteranceBuffers();
      if (!live.micMuted) setPhase('listening');
      return;
    }

    const merged = new Float32Array(live.utteranceSamples);
    let offset = 0;
    for (const c of live.utteranceChunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    resetUtteranceBuffers();

    let sq = 0;
    for (let i = 0; i < merged.length; i += 1) sq += merged[i] * merged[i];
    const uttRms = Math.sqrt(sq / Math.max(1, merged.length));
    if (uttRms < 0.0045) {
      live.userCaption = '';
      if (!live.micMuted) setPhase('listening');
      return;
    }

    setPhase('transcribing');
    live.userCaption = 'Transcribing speech…';
    updateLiveHud();

    const framePromise = captureFrameIfNeeded(false);
    const wavBlob = encodePcm16WavBlob(merged, TARGET_SR);
    const durationSec = merged.length / TARGET_SR;
    const headers = { 'Content-Type': 'audio/wav' };
    if (prefs.language && prefs.language !== 'auto') {
      headers['X-Audio-Language'] = prefs.language;
    }

    try {
      const t0 = performance.now();
      const [sttRes, frameBlob] = await Promise.all([
        fetch('/v1/audio/transcriptions', {
          method: 'POST',
          headers,
          body: wavBlob,
        }),
        framePromise,
      ]);
      const sttJson = await sttRes.json().catch(() => ({}));
      if (!sttRes.ok) {
        throw new Error(sttJson.error || `STT HTTP ${sttRes.status}`);
      }
      const sttMs = Math.round(sttJson.inference_ms || performance.now() - t0);
      const transcript = cleanWhisperHallucinations(sttJson.text || '');
      if (!transcript) {
        live.userCaption = '';
        if (!live.micMuted) setPhase('listening');
        return;
      }

      // Archive user mic WAV clip for instant Turn Replay & future 1-click Voice Cloning!
      let userVoiceClip = null;
      if (prefs.archiveTurnAudio && uploadMediaBlob) {
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(11, 19);
        userVoiceClip = await uploadMediaBlob(
          wavBlob,
          `voice_user_${stamp}.wav`,
          'voice_turn_user',
          durationSec
        ).catch(() => null);
      }

      await submitSpokenTurn(transcript, frameBlob, sttMs, userVoiceClip);
    } catch (err) {
      toast(`Voice transcription failed: ${err.message}`, 'error', 4200);
      live.userCaption = '';
      if (live.active && !live.micMuted) setPhase('listening');
    }
  }

  function cleanWhisperHallucinations(raw) {
    const t = String(raw || '').trim();
    if (!t) return '';
    if (/^(\[blank_audio\]|\(blank audio\)|\[silence\]|\[music\]|you|\.+)$/i.test(t)) {
      return '';
    }
    return t;
  }

  async function maybeFinalizeAssistantTurnWav() {
    if (
      !prefs.archiveTurnAudio ||
      !attachAssistantVoiceClip ||
      !live.turnFinishedSse ||
      live.ttsPlaying ||
      live.ttsQueue.length > 0 ||
      !live.turnWavBuffers.length ||
      !live.turnAsstMsgId
    ) {
      return;
    }
    const buffers = live.turnWavBuffers.slice();
    const targetMsgId = live.turnAsstMsgId;
    live.turnWavBuffers = [];
    const merged = mergePcm16WavBuffers(buffers);
    if (!merged) return;
    try {
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(11, 19);
      const clip = await uploadMediaBlob(
        merged.blob,
        `voice_asst_${stamp}.wav`,
        'voice_turn_assistant',
        merged.durationSec
      );
      if (clip) {
        clip.voice_id = prefs.serverVoiceId || 'slt';
        await attachAssistantVoiceClip(targetMsgId, clip);
      }
    } catch {
      // ignore non-fatal archival error
    }
  }

  async function submitSpokenTurn(
    text,
    preCapturedFrameBlob = undefined,
    sttMs = null,
    userVoiceClip = null
  ) {
    const cleanText = String(text || '').trim();
    if (!cleanText || !live.active) return;

    cancelAllSpeech();
    if (isStreaming()) {
      stopGeneration();
    }
    stopBrowserRecognition();

    live.userCaption = cleanText;
    live.asstCaption = '';
    live.splitter.reset();
    live.turnWavBuffers = [];
    live.turnAsstMsgId = null;
    live.turnFinishedSse = false;
    setPhase('thinking');

    const turnT0 = performance.now();
    let ttftMs = null;

    try {
      const frameBlob =
        preCapturedFrameBlob !== undefined
          ? preCapturedFrameBlob
          : await captureFrameIfNeeded(false);

      let attachment = null;
      if (frameBlob && uploadMediaBlob) {
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(11, 19);
        const filename = live.screenSharing
          ? `live_screen_${stamp}.jpg`
          : `live_camera_${stamp}.jpg`;
        attachment = await uploadMediaBlob(frameBlob, filename, 'live_frame');
      }

      live.turnCount += 1;
      const myTtsGen = live.ttsGenId;

      await runLiveTurn({
        text: cleanText,
        attachment,
        userVoiceClip,
        liveThinking: prefs.liveThinking,
        onAssistantMessageCreated: (msgId) => {
          if (myTtsGen === live.ttsGenId) {
            live.turnAsstMsgId = msgId;
          }
        },
        onContentUpdate: (fullContent, stats) => {
          if (!live.active || myTtsGen !== live.ttsGenId) return;
          if (ttftMs === null && fullContent.trim()) {
            ttftMs = Math.round(performance.now() - turnT0);
          }
          live.asstCaption = fullContent;
          live.splitter.pushRawFull(fullContent);
          if (stats?.decode_tok_s > 0 || ttftMs !== null) {
            const parts = [];
            if (sttMs != null) parts.push(`STT ${sttMs}ms`);
            if (ttftMs != null) parts.push(`TTFT ${ttftMs}ms`);
            if (stats?.decode_tok_s > 0) parts.push(`${stats.decode_tok_s.toFixed(1)} tok/s`);
            live.lastMetricsText = parts.join(' · ');
          }
          updateLiveHud();
        },
        onReasoningUpdate: (reasoningText) => {
          if (!live.active || myTtsGen !== live.ttsGenId) return;
          if (!live.asstCaption && reasoningText) {
            const tail = reasoningText.trim().split(/\s+/).slice(-14).join(' ');
            live.asstCaption = `Thinking: ${tail}…`;
            updateLiveHud();
          }
        },
        onFinish: (finalContent, stats) => {
          if (!live.active || myTtsGen !== live.ttsGenId) return;
          live.turnFinishedSse = true;
          live.asstCaption = finalContent || live.asstCaption;
          live.splitter.pushRawFull(finalContent || '');
          live.splitter.flush();
          const parts = [];
          if (sttMs != null) parts.push(`STT ${sttMs}ms`);
          if (stats?.prefill_ms > 0) parts.push(`TTFT ${Math.round(stats.prefill_ms)}ms`);
          else if (ttftMs != null) parts.push(`TTFT ${ttftMs}ms`);
          if (stats?.decode_tok_s > 0) parts.push(`${stats.decode_tok_s.toFixed(1)} tok/s`);
          if (parts.length) live.lastMetricsText = parts.join(' · ');

          if (!live.ttsPlaying && !live.ttsQueue.length) {
            maybeFinalizeAssistantTurnWav();
            finishSpeakingToListening();
          } else {
            updateLiveHud();
          }
        },
      });
    } catch (err) {
      if (err?.name !== 'AbortError') {
        toast(`Live turn error: ${err.message}`, 'error', 4500);
      }
      if (live.active && !live.ttsPlaying) {
        finishSpeakingToListening();
      }
    }
  }

  // ============================================================
  // Real-Time Sentence-Pipelined TTS & Instant Barge-In
  // ============================================================

  function triggerBargeIn(startCapturingImmediately = false, initialChunk = null) {
    cancelAllSpeech();
    if (isStreaming()) {
      stopGeneration();
    }
    live.bargeInAboveSinceMs = 0;
    if (startCapturingImmediately && !live.micMuted && resolveEffectiveSttEngine() === 'whisper') {
      const pre = snapshotPreroll();
      live.speechActive = true;
      live.speechStartMs = performance.now();
      live.lastVoiceMs = performance.now();
      live.utteranceChunks = [];
      live.utteranceSamples = 0;
      if (pre.length) {
        live.utteranceChunks.push(pre);
        live.utteranceSamples += pre.length;
      }
      if (initialChunk?.length) {
        live.utteranceChunks.push(initialChunk);
        live.utteranceSamples += initialChunk.length;
      }
      live.userCaption = 'Listening…';
      setPhase('capturing_speech');
    } else {
      finishSpeakingToListening();
    }
  }

  function cancelAllSpeech() {
    live.ttsGenId += 1;
    live.ttsQueue = [];
    live.ttsPlaying = false;
    live.ttsRms = 0;
    if (live.activeAudioSource) {
      try {
        live.activeAudioSource.onended = null;
        live.activeAudioSource.stop();
      } catch {
        // ignore
      }
      live.activeAudioSource = null;
    }
    if (window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // ignore
      }
    }
    live.activeUtterance = null;
  }

  function finishSpeakingToListening() {
    live.ttsPlaying = false;
    live.ttsRms = 0;
    live.cooldownUntilMs = performance.now() + POST_TTS_COOLDOWN_MS;
    if (!live.active) return;
    if (live.micMuted) {
      setPhase('muted');
    } else {
      setPhase('listening');
      syncSpeechRecognitionLifecycle();
    }
  }

  function enqueueSpeechSentence(sentence) {
    const clean = String(sentence || '').trim();
    if (!clean || !live.active) return;
    const engine = resolveEffectiveTtsEngine();
    if (engine === 'off') return;

    const genId = live.ttsGenId;
    const item = { text: clean, genId, wavPromise: null };

    if (engine === 'server') {
      item.wavPromise = fetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: clean,
          voice: prefs.serverVoiceId || 'slt',
          speed: Number(prefs.speechSpeed) || 1.06,
          language: prefs.language !== 'auto' ? prefs.language : undefined,
        }),
      }).then(async (res) => {
        if (!res.ok) throw new Error(`TTS HTTP ${res.status}`);
        return res.arrayBuffer();
      });
    }

    live.ttsQueue.push(item);
    if (!live.ttsPlaying) {
      pumpSpeechQueue();
    }
  }

  async function pumpSpeechQueue() {
    if (!live.active || live.ttsPlaying) return;
    const next = live.ttsQueue.shift();
    if (!next) {
      if (!isStreaming()) {
        maybeFinalizeAssistantTurnWav();
        finishSpeakingToListening();
      }
      return;
    }
    if (next.genId !== live.ttsGenId) {
      pumpSpeechQueue();
      return;
    }

    live.ttsPlaying = true;
    setPhase('speaking');

    const engine = resolveEffectiveTtsEngine();
    try {
      if (engine === 'server' && next.wavPromise) {
        const wavBuf = await next.wavPromise;
        if (!live.active || next.genId !== live.ttsGenId) {
          live.ttsPlaying = false;
          return;
        }
        live.turnWavBuffers.push(wavBuf);
        const ctx = live.audioCtx || new (window.AudioContext || window.webkitAudioContext)();
        live.audioCtx = ctx;
        if (ctx.state === 'suspended') await ctx.resume().catch(() => {});
        const decoded = await ctx.decodeAudioData(wavBuf.slice(0));
        if (!live.active || next.genId !== live.ttsGenId) {
          live.ttsPlaying = false;
          return;
        }
        await new Promise((resolve) => {
          const src = ctx.createBufferSource();
          src.buffer = decoded;
          src.connect(live.ttsGain || ctx.destination);
          live.activeAudioSource = src;
          src.onended = () => {
            if (live.activeAudioSource === src) live.activeAudioSource = null;
            resolve();
          };
          src.start(0);
        });
      } else if (engine === 'browser' && window.speechSynthesis) {
        await new Promise((resolve) => {
          const utt = new SpeechSynthesisUtterance(next.text);
          utt.rate = Math.max(0.7, Math.min(1.6, Number(prefs.speechSpeed) || 1.06));
          const voices = window.speechSynthesis.getVoices();
          if (prefs.browserVoiceURI) {
            const match = voices.find((v) => v.voiceURI === prefs.browserVoiceURI);
            if (match) utt.voice = match;
          } else if (prefs.language && prefs.language !== 'auto') {
            const langMatch = voices.find((v) =>
              v.lang.toLowerCase().startsWith(prefs.language.toLowerCase())
            );
            if (langMatch) utt.voice = langMatch;
          }
          live.activeUtterance = utt;
          const cadenceTimer = setInterval(() => {
            live.ttsRms = 0.12 + 0.14 * Math.abs(Math.sin(performance.now() * 0.011));
          }, 45);
          const done = () => {
            clearInterval(cadenceTimer);
            live.ttsRms = 0;
            if (live.activeUtterance === utt) live.activeUtterance = null;
            resolve();
          };
          utt.onend = done;
          utt.onerror = done;
          window.speechSynthesis.speak(utt);
        });
      }
    } catch {
      // Non-fatal playback hiccup
    }

    live.ttsPlaying = false;
    if (live.active && next.genId === live.ttsGenId) {
      if (live.ttsQueue.length > 0) {
        pumpSpeechQueue();
      } else if (!isStreaming()) {
        maybeFinalizeAssistantTurnWav();
        finishSpeakingToListening();
      }
    }
  }

  // ============================================================
  // Voice Profiles, Cloner Enrollment & Sample Replayer (/v1/audio/voices)
  // ============================================================

  async function refreshVoicesCatalog() {
    try {
      const res = await fetch('/v1/audio/voices', { cache: 'no-store' });
      if (!res.ok) return;
      live.voicesCatalog = await res.json();
      populateVoiceSelectors();
      renderVoiceProfilesList();
    } catch {
      // offline
    }
  }

  function renderVoiceProfilesList() {
    const badge = $('live-cloner-badge');
    if (badge) {
      const active = Boolean(live.voicesCatalog.cloner_active);
      badge.textContent = active
        ? 'Neural Cloner Active'
        : '24 kHz Reference Store Ready · Cloner Hook Pluggable';
      badge.className = `live-pill ${active ? 'accent' : ''}`;
    }

    const listEl = $('live-voice-profiles-list');
    if (!listEl) return;
    const profiles = live.voicesCatalog.profiles || [];
    if (!profiles.length) {
      listEl.innerHTML = `<div class="muted" style="font-size:11.5px">No enrolled custom voice profiles yet. Record a 5–12s voice sample above or enroll any recorded chat turn.</div>`;
      return;
    }
    listEl.innerHTML = profiles
      .map((p) => {
        const selected = prefs.serverVoiceId === p.id;
        return `
          <div class="voice-prof-card ${selected ? 'selected' : ''}">
            <div class="voice-prof-top">
              <div>
                <span class="voice-prof-name">${escapeHtml(p.name)}</span>
                <span class="mono muted" style="font-size:10.5px">${escapeHtml(p.language)} · ${Number(p.duration_sec || 0).toFixed(1)}s · ${Number(p.rms_dbfs || 0).toFixed(1)} dBFS</span>
              </div>
              <div class="voice-prof-acts">
                <button type="button" class="btn-subtle btn-xs" data-voice-replay="${escapeHtml(p.id)}">▶ Sample</button>
                <button type="button" class="btn-primary btn-xs" data-voice-use="${escapeHtml(p.id)}">${selected ? 'Selected' : 'Use'}</button>
                <button type="button" class="btn-danger btn-xs" data-voice-del="${escapeHtml(p.id)}">✕</button>
              </div>
            </div>
            ${p.ref_text ? `<div class="voice-prof-ref">"${escapeHtml(p.ref_text)}"</div>` : ''}
          </div>
        `;
      })
      .join('');
  }

  function startReferenceSampleRecording() {
    if (!live.audioStream) {
      toast('Enable microphone access first to record a reference voice clip.', 'error');
      return;
    }
    stopPreviewAudio();
    live.recordingRefSample = true;
    live.refSampleChunks = [];
    live.refSampleSamples = 0;
    const btn = $('btn-voice-rec-sample');
    if (btn) {
      btn.textContent = '■ Stop Recording';
      btn.classList.add('recording');
    }
    updateLiveHud();
  }

  function finishReferenceSampleRecording() {
    if (!live.recordingRefSample) return;
    live.recordingRefSample = false;
    const btn = $('btn-voice-rec-sample');
    if (btn) {
      btn.textContent = '● Record 5–12s Sample';
      btn.classList.remove('recording');
    }
    if (live.refSampleSamples < TARGET_SR * 0.6) {
      toast('Voice sample too short — record at least 1–5 seconds of clear speech.', 'info');
      live.refSampleChunks = [];
      live.refSampleSamples = 0;
      updateLiveHud();
      return;
    }
    const merged = new Float32Array(live.refSampleSamples);
    let off = 0;
    for (const c of live.refSampleChunks) {
      merged.set(c, off);
      off += c.length;
    }
    live.refSampleChunks = [];
    live.refSampleSamples = 0;
    const blob = encodePcm16WavBlob(merged, TARGET_SR);
    stageReferenceAudioBlob(blob, `Recorded ${(merged.length / TARGET_SR).toFixed(1)}s @ 16kHz→24kHz`);
    updateLiveHud();
  }

  function stageReferenceAudioBlob(blob, label) {
    if (live.stagedRefUrl) URL.revokeObjectURL(live.stagedRefUrl);
    live.stagedRefBlob = blob;
    live.stagedRefUrl = URL.createObjectURL(blob);
    const metaEl = $('voice-staged-meta');
    if (metaEl) metaEl.textContent = label;
    $('btn-voice-preview-staged')?.classList.remove('hidden');
    $('btn-voice-save-profile')?.removeAttribute('disabled');
  }

  function stopPreviewAudio() {
    if (live.previewAudio) {
      try {
        live.previewAudio.pause();
      } catch {
        // ignore
      }
      live.previewAudio = null;
    }
  }

  function playAudioUrl(url) {
    stopPreviewAudio();
    const audio = new Audio(url);
    live.previewAudio = audio;
    audio.play().catch((err) => toast(`Playback error: ${err.message}`, 'error'));
  }

  async function enrollVoiceBlob(blob, name, refText = '') {
    const form = new FormData();
    form.append('file', blob, 'reference.wav');
    form.append('name', name || 'Custom Voice');
    if (refText) form.append('ref_text', refText);
    if (prefs.language && prefs.language !== 'auto') {
      form.append('language', prefs.language);
    }
    const res = await fetch('/v1/audio/voices', { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    await refreshVoicesCatalog();
    return data;
  }

  // ============================================================
  // 60 FPS Reactive Harmonic Audio Orb Visualizer
  // ============================================================

  function startOrbLoop() {
    if (live.orbRaf) cancelAnimationFrame(live.orbRaf);
    const freqBuf = new Uint8Array(128);

    const draw = (tMs) => {
      if (!live.active) return;
      live.orbRaf = requestAnimationFrame(draw);

      if (live.ttsAnalyser && live.phase === 'speaking' && live.activeAudioSource) {
        live.ttsAnalyser.getByteTimeDomainData(freqBuf);
        let sq = 0;
        for (let i = 0; i < freqBuf.length; i += 1) {
          const d = (freqBuf[i] - 128) / 128;
          sq += d * d;
        }
        live.ttsRms = live.ttsRms * 0.6 + Math.sqrt(sq / freqBuf.length) * 0.4;
      }

      const micBtn = $('btn-live-mic');
      if (micBtn) {
        const boost = Math.min(1, live.micRms * 11);
        micBtn.style.setProperty('--mic-level', boost.toFixed(3));
      }

      const canvas = $('live-orb-canvas');
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.5;
      const baseR = Math.min(w, h) * 0.25;
      const t = tMs * 0.001;

      const energy =
        live.phase === 'speaking'
          ? Math.min(1, live.ttsRms * 4.2)
          : live.phase === 'thinking' || live.phase === 'transcribing'
            ? 0.22 + 0.12 * Math.sin(t * 4.4)
            : Math.min(1, live.micRms * 9.5);

      let hueMain = '56, 189, 248';
      let hueSec = '99, 102, 241';
      if (live.phase === 'capturing_speech' || live.recordingRefSample) {
        hueMain = '34, 197, 94';
        hueSec = '56, 189, 248';
      } else if (live.phase === 'thinking' || live.phase === 'transcribing') {
        hueMain = '245, 158, 11';
        hueSec = '167, 139, 250';
      } else if (live.phase === 'speaking') {
        hueMain = '56, 189, 248';
        hueSec = '167, 139, 250';
      } else if (live.phase === 'muted') {
        hueMain = '124, 142, 168';
        hueSec = '71, 85, 105';
      }

      const glowR = baseR * (1.55 + energy * 0.75);
      const grad = ctx.createRadialGradient(cx, cy, baseR * 0.2, cx, cy, glowR);
      grad.addColorStop(0, `rgba(${hueMain}, ${0.34 + energy * 0.28})`);
      grad.addColorStop(0.55, `rgba(${hueSec}, ${0.14 + energy * 0.15})`);
      grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
      ctx.fill();

      for (let ring = 0; ring < 2; ring += 1) {
        ctx.beginPath();
        const pts = 72;
        const rScale = ring === 0 ? 1.0 : 0.82;
        for (let i = 0; i <= pts; i += 1) {
          const ang = (i / pts) * Math.PI * 2;
          const wave =
            Math.sin(ang * 3 + t * (2.6 + ring)) * (4 + energy * 20) +
            Math.cos(ang * 5 - t * 3.4) * (2 + energy * 12);
          const rr = baseR * rScale + energy * 22 + wave;
          const px = cx + Math.cos(ang) * rr;
          const py = cy + Math.sin(ang) * rr;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.strokeStyle =
          ring === 0
            ? `rgba(${hueMain}, ${0.78 + energy * 0.22})`
            : `rgba(${hueSec}, ${0.48 + energy * 0.25})`;
        ctx.lineWidth = ring === 0 ? 2.6 : 1.6;
        ctx.stroke();
      }
    };

    live.orbRaf = requestAnimationFrame(draw);
  }

  // ============================================================
  // Settings Drawer Sync & Public Open / Close Lifecycle
  // ============================================================

  function populateVoiceSelectors() {
    const bSel = $('live-browser-voice');
    if (bSel && window.speechSynthesis) {
      const voices = window.speechSynthesis.getVoices() || [];
      bSel.innerHTML =
        `<option value="">System Default Voice (${voices.length} available)</option>` +
        voices
          .map(
            (v) =>
              `<option value="${escapeHtml(v.voiceURI)}" ${v.voiceURI === prefs.browserVoiceURI ? 'selected' : ''}>${escapeHtml(`${v.name} (${v.lang})`)}</option>`
          )
          .join('');
    }
    const sSel = $('live-server-voice');
    if (sSel) {
      const builtin =
        live.voicesCatalog.builtin?.length
          ? live.voicesCatalog.builtin
          : getStatus()?.audio?.tts_voices || [
              { id: 'slt', label: 'SLT (Crisp Female)' },
              { id: 'kal16', label: 'KAL16 (Clear Male)' },
              { id: 'rms', label: 'RMS (Deep Male)' },
              { id: 'awb', label: 'AWB (Scottish Male)' },
            ];
      const profiles = (live.voicesCatalog.profiles || []).map((p) => ({
        id: p.id,
        label: `★ ${p.name} (${Number(p.duration_sec || 0).toFixed(1)}s profile)`,
      }));
      const merged = [...profiles, ...builtin.filter((b) => !String(b.id).startsWith('voice_'))];
      sSel.innerHTML = merged
        .map(
          (v) =>
            `<option value="${escapeHtml(v.id)}" ${v.id === prefs.serverVoiceId ? 'selected' : ''}>${escapeHtml(v.label)}</option>`
        )
        .join('');
    }
  }

  function syncSettingsUi() {
    if (!$('live-stt-mode')) return;
    $('live-stt-mode').value = prefs.sttMode;
    $('live-tts-mode').value = prefs.ttsMode;
    $('live-lang').value = prefs.language;
    $('live-frame-policy').value = prefs.framePolicy;
    $('live-resolution').value = prefs.resolution;
    $('live-thinking-mode').value = prefs.liveThinking;
    $('live-speed').value = String(prefs.speechSpeed);
    $('live-speed-lbl').textContent = `${Number(prefs.speechSpeed).toFixed(2)}×`;
    $('live-barge-in').checked = Boolean(prefs.autoBargeIn);
    if ($('live-archive-audio')) {
      $('live-archive-audio').checked = Boolean(prefs.archiveTurnAudio);
    }
    populateVoiceSelectors();
    renderVoiceProfilesList();
  }

  async function startLiveSession(opts = { withCamera: true }) {
    if (live.active) {
      if (live.pip) {
        live.pip = false;
        updateLiveHud();
      }
      return;
    }

    live.active = true;
    live.pip = false;
    live.settingsOpen = false;
    live.cameraEnabled = opts.withCamera !== false;
    live.screenSharing = false;
    live.micMuted = false;
    live.turnCount = 0;
    live.lastFrameLuma = null;
    live.lastFrameSentAt = 0;
    live.userCaption = '';
    live.asstCaption = 'Point your camera or ask anything aloud.';
    live.lastMetricsText = '';
    resetUtteranceBuffers();
    clearPinnedSnapshot();

    $('live-overlay')?.classList.remove('hidden');
    $('live-settings-drawer')?.classList.add('hidden');
    $('btn-live-mode')?.classList.add('active');
    syncSettingsUi();
    setPhase('idle');
    startOrbLoop();

    if (window.speechSynthesis) {
      window.speechSynthesis.getVoices();
      window.speechSynthesis.onvoiceschanged = () => populateVoiceSelectors();
    }

    await Promise.all([
      refreshVoicesCatalog(),
      live.cameraEnabled ? startCameraStream() : Promise.resolve(),
      startMicrophonePipeline(),
    ]);
    updateLiveHud();
  }

  function stopLiveSession() {
    if (!live.active) return;
    live.active = false;
    live.pip = false;
    live.holdToTalkActive = false;
    live.recordingRefSample = false;
    stopPreviewAudio();
    if (live.orbRaf) {
      cancelAnimationFrame(live.orbRaf);
      live.orbRaf = null;
    }
    cancelAllSpeech();
    if (isStreaming()) {
      stopGeneration();
    }
    stopMicrophonePipeline();
    stopVideoStream();
    clearPinnedSnapshot();
    if (live.audioCtx) {
      live.audioCtx.close().catch(() => {});
      live.audioCtx = null;
    }
    $('live-overlay')?.classList.add('hidden');
    $('btn-live-mode')?.classList.remove('active');
  }

  function handlePrimaryActionClick() {
    if (!live.active) return;
    if (live.phase === 'speaking' || isStreaming()) {
      triggerBargeIn(false);
      return;
    }
    if (resolveEffectiveSttEngine() === 'browser') {
      const pending = `${live.browserFinalText} ${live.browserInterimText}`.trim();
      if (pending) {
        live.browserFinalText = '';
        live.browserInterimText = '';
        stopBrowserRecognition();
        submitSpokenTurn(pending);
        return;
      }
    }
    if (live.speechActive && live.utteranceSamples > 1600) {
      commitRecordedWhisperUtterance();
      return;
    }
    if (live.micMuted) {
      live.micMuted = false;
      setPhase('listening');
      syncSpeechRecognitionLifecycle();
    }
  }

  function beginHoldToTalk() {
    if (!live.active || live.holdToTalkActive || live.recordingRefSample) return;
    if (live.micMuted) live.micMuted = false;
    if (live.phase === 'speaking' || isStreaming()) {
      cancelAllSpeech();
      if (isStreaming()) stopGeneration();
    }
    if (resolveEffectiveSttEngine() === 'whisper') {
      live.holdToTalkActive = true;
      updateLiveHud();
    }
  }

  function endHoldToTalk() {
    if (!live.holdToTalkActive) return;
    live.holdToTalkActive = false;
    if (live.utteranceSamples >= TARGET_SR * 0.2) {
      commitRecordedWhisperUtterance();
    } else {
      resetUtteranceBuffers();
      setPhase(live.micMuted ? 'muted' : 'listening');
    }
  }

  function initEvents() {
    $('btn-live-mode')?.addEventListener('click', () => {
      if (live.active) stopLiveSession();
      else startLiveSession({ withCamera: true });
    });
    $('btn-welcome-live')?.addEventListener('click', () => {
      startLiveSession({ withCamera: true });
    });
    $('btn-live-close')?.addEventListener('click', stopLiveSession);
    $('btn-live-end-dock')?.addEventListener('click', stopLiveSession);

    $('btn-live-pip')?.addEventListener('click', () => {
      live.pip = !live.pip;
      updateLiveHud();
    });

    $('btn-live-settings')?.addEventListener('click', async () => {
      live.settingsOpen = !live.settingsOpen;
      $('live-settings-drawer')?.classList.toggle('hidden', !live.settingsOpen);
      if (live.settingsOpen) {
        await refreshVoicesCatalog();
        syncSettingsUi();
      }
    });

    $('btn-live-mic')?.addEventListener('click', async () => {
      if (!live.audioStream) {
        live.micMuted = false;
        await startMicrophonePipeline();
        return;
      }
      live.micMuted = !live.micMuted;
      if (live.micMuted) {
        resetUtteranceBuffers();
        stopBrowserRecognition();
        setPhase('muted');
      } else {
        setPhase('listening');
        syncSpeechRecognitionLifecycle();
      }
    });

    $('btn-live-cam')?.addEventListener('click', async () => {
      if (live.screenSharing) {
        live.screenSharing = false;
        live.cameraEnabled = true;
        await startCameraStream();
        return;
      }
      live.cameraEnabled = !live.cameraEnabled;
      if (live.cameraEnabled) await startCameraStream();
      else {
        stopVideoStream();
        updateLiveHud();
      }
    });

    $('btn-live-flip')?.addEventListener('click', flipCamera);
    $('btn-live-screen')?.addEventListener('click', toggleScreenShare);
    $('btn-live-snap')?.addEventListener('click', pinManualSnapshot);
    $('btn-live-clear-snap')?.addEventListener('click', clearPinnedSnapshot);

    const actBtn = $('btn-live-action');
    if (actBtn) {
      let holdTimer = null;
      let didHold = false;
      const onDown = () => {
        if (live.phase === 'speaking' || isStreaming() || live.speechActive) return;
        didHold = false;
        holdTimer = setTimeout(() => {
          didHold = true;
          beginHoldToTalk();
        }, 180);
      };
      const onUp = () => {
        clearTimeout(holdTimer);
        if (didHold) {
          didHold = false;
          endHoldToTalk();
        }
      };
      actBtn.addEventListener('pointerdown', onDown);
      actBtn.addEventListener('pointerup', onUp);
      actBtn.addEventListener('pointercancel', onUp);
      actBtn.addEventListener('click', () => {
        if (!didHold) handlePrimaryActionClick();
      });
    }

    const quickForm = $('live-quick-form');
    const quickInput = $('live-quick-input');
    if (quickForm && quickInput) {
      quickForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const val = quickInput.value.trim();
        if (!val) return;
        quickInput.value = '';
        submitSpokenTurn(val);
      });
    }

    // Settings & Voice Cloner Lab bindings
    $('live-stt-mode')?.addEventListener('change', (e) => {
      prefs.sttMode = e.target.value;
      savePrefs();
      syncSpeechRecognitionLifecycle();
      updateLiveHud();
    });
    $('live-tts-mode')?.addEventListener('change', (e) => {
      prefs.ttsMode = e.target.value;
      savePrefs();
      if (prefs.ttsMode === 'off') cancelAllSpeech();
      updateLiveHud();
    });
    $('live-lang')?.addEventListener('change', (e) => {
      prefs.language = e.target.value;
      savePrefs();
      stopBrowserRecognition();
      syncSpeechRecognitionLifecycle();
    });
    $('live-frame-policy')?.addEventListener('change', (e) => {
      prefs.framePolicy = e.target.value;
      savePrefs();
    });
    $('live-resolution')?.addEventListener('change', async (e) => {
      prefs.resolution = e.target.value;
      savePrefs();
      if (live.active && live.cameraEnabled && !live.screenSharing) {
        await startCameraStream();
      }
    });
    $('live-thinking-mode')?.addEventListener('change', (e) => {
      prefs.liveThinking = e.target.value;
      savePrefs();
    });
    $('live-speed')?.addEventListener('input', (e) => {
      prefs.speechSpeed = parseFloat(e.target.value) || 1.0;
      $('live-speed-lbl').textContent = `${prefs.speechSpeed.toFixed(2)}×`;
      savePrefs();
    });
    $('live-barge-in')?.addEventListener('change', (e) => {
      prefs.autoBargeIn = e.target.checked;
      savePrefs();
      updateLiveHud();
    });
    $('live-archive-audio')?.addEventListener('change', (e) => {
      prefs.archiveTurnAudio = e.target.checked;
      savePrefs();
    });
    $('live-browser-voice')?.addEventListener('change', (e) => {
      prefs.browserVoiceURI = e.target.value;
      savePrefs();
    });
    $('live-server-voice')?.addEventListener('change', (e) => {
      prefs.serverVoiceId = e.target.value;
      savePrefs();
      renderVoiceProfilesList();
      updateLiveHud();
    });
    $('live-camera-device')?.addEventListener('change', async (e) => {
      live.videoDeviceId = e.target.value;
      if (live.active) {
        live.cameraEnabled = true;
        await startCameraStream();
      }
    });

    // Voice Profile Lab controls
    $('btn-voice-rec-sample')?.addEventListener('click', () => {
      if (live.recordingRefSample) finishReferenceSampleRecording();
      else startReferenceSampleRecording();
    });
    $('btn-voice-upload-sample')?.addEventListener('click', () => {
      $('voice-upload-input')?.click();
    });
    $('voice-upload-input')?.addEventListener('change', (e) => {
      const f = e.target.files?.[0];
      if (f) {
        stageReferenceAudioBlob(f, `Selected ${f.name} (${(f.size / 1024).toFixed(1)} KB)`);
      }
      e.target.value = '';
    });
    $('btn-voice-preview-staged')?.addEventListener('click', () => {
      if (live.stagedRefUrl) playAudioUrl(live.stagedRefUrl);
    });
    $('btn-voice-save-profile')?.addEventListener('click', async () => {
      if (!live.stagedRefBlob) {
        toast('Record or upload a voice reference clip first.', 'info');
        return;
      }
      const btn = $('btn-voice-save-profile');
      const name = $('voice-profile-name')?.value?.trim() || 'Custom Voice';
      const refText = $('voice-profile-ref-text')?.value?.trim() || '';
      btn.disabled = true;
      try {
        const prof = await enrollVoiceBlob(live.stagedRefBlob, name, refText);
        prefs.serverVoiceId = prof.id;
        savePrefs();
        populateVoiceSelectors();
        renderVoiceProfilesList();
        updateLiveHud();
        if ($('voice-profile-name')) $('voice-profile-name').value = '';
        if ($('voice-profile-ref-text')) $('voice-profile-ref-text').value = '';
        $('voice-staged-meta').textContent = `Saved "${prof.name}" (${prof.duration_sec.toFixed(1)}s @ 24 kHz)`;
        toast(`Enrolled voice profile "${prof.name}"`, 'ok');
      } catch (err) {
        toast(`Voice enrollment failed: ${err.message}`, 'error', 4500);
      } finally {
        btn.disabled = false;
      }
    });

    $('live-voice-profiles-list')?.addEventListener('click', async (e) => {
      const playBtn = e.target.closest('[data-voice-replay]');
      if (playBtn) {
        const id = playBtn.dataset.voiceReplay;
        playAudioUrl(`/v1/audio/voices/${encodeURIComponent(id)}/sample?t=${Date.now()}`);
        return;
      }
      const useBtn = e.target.closest('[data-voice-use]');
      if (useBtn) {
        prefs.serverVoiceId = useBtn.dataset.voiceUse;
        prefs.ttsMode = 'server';
        savePrefs();
        syncSettingsUi();
        updateLiveHud();
        toast('Selected voice profile for Server TTS / Cloner', 'ok', 2000);
        return;
      }
      const delBtn = e.target.closest('[data-voice-del]');
      if (delBtn) {
        const id = delBtn.dataset.voiceDel;
        if (!confirm('Delete this enrolled voice profile and reference WAV?')) return;
        const res = await fetch(`/v1/audio/voices/${encodeURIComponent(id)}`, {
          method: 'DELETE',
        });
        if (res.ok) {
          if (prefs.serverVoiceId === id) {
            prefs.serverVoiceId = 'slt';
            savePrefs();
          }
          await refreshVoicesCatalog();
          updateLiveHud();
          toast('Voice profile deleted', 'info', 2000);
        }
      }
    });

    window.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === 'l') {
        e.preventDefault();
        if (live.active) stopLiveSession();
        else startLiveSession({ withCamera: true });
        return;
      }
      if (!live.active || live.pip) return;
      const tag = document.activeElement?.tagName;
      const isTyping = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
      if (e.code === 'Space' && !isTyping && !e.repeat) {
        e.preventDefault();
        if (live.phase === 'speaking' || isStreaming()) {
          triggerBargeIn(true);
        } else {
          beginHoldToTalk();
        }
      } else if (e.key === 'Escape' && !isTyping) {
        if (live.settingsOpen) {
          live.settingsOpen = false;
          $('live-settings-drawer')?.classList.add('hidden');
        } else {
          stopLiveSession();
        }
      }
    });

    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space' && live.holdToTalkActive) {
        e.preventDefault();
        endHoldToTalk();
      }
    });
  }

  return {
    init: initEvents,
    isActive: () => live.active,
    isFullStage: () => live.active && !live.pip,
    start: startLiveSession,
    stop: stopLiveSession,
    enrollVoiceFromStoredFile: async (fileId, defaultName = 'Recorded Turn Voice', refText = '') => {
      const res = await fetch(`/v1/files/${encodeURIComponent(fileId)}/content`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      return enrollVoiceBlob(blob, defaultName, refText);
    },
    getPreferredServerVoice: () => prefs.serverVoiceId || 'slt',
    getPreferredSpeed: () => Number(prefs.speechSpeed) || 1.06,
    syncStatus: () => {
      if (live.active) updateLiveHud();
    },
  };
}
