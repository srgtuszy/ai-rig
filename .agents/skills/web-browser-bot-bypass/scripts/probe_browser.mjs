#!/usr/bin/env node
// Probe a URL with a real non-headless Chromium session under Xvfb and CDP.
// Usage: node scripts/probe_browser.mjs <url> [--wait-ms 5000] [--selector "input"] [--eval "document.title"]
// Prints JSON: { title, url, bodyLen, htmlLen, challenge, readyState, controls, textPreview, evalResult }

import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const argv = process.argv.slice(2);
let targetUrl = '';
let waitMs = 4500;
let waitSelector = '';
let evalExpr = '';
let explicitProfile = '';

for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--wait-ms' && argv[i + 1]) {
    waitMs = Math.max(500, Math.min(25000, Number.parseInt(argv[++i], 10) || 4500));
  } else if (a === '--selector' && argv[i + 1]) {
    waitSelector = argv[++i];
  } else if (a === '--eval' && argv[i + 1]) {
    evalExpr = argv[++i];
  } else if (a === '--profile' && argv[i + 1]) {
    explicitProfile = argv[++i];
  } else if (!a.startsWith('-') && !targetUrl) {
    targetUrl = a;
  }
}

if (!targetUrl) {
  console.error('Usage: node scripts/probe_browser.mjs <url> [--wait-ms 5000] [--selector "<css>"] [--eval "<js>"]');
  process.exit(2);
}

const locale = process.env.AIRIG_BROWSER_LOCALE || 'pl-PL';
const acceptLang = process.env.AIRIG_BROWSER_ACCEPT_LANG || 'pl-PL,pl,en-US,en';

function resolveRealHome() {
  try {
    const pwHome = os.userInfo().homedir;
    if (pwHome && fs.existsSync(pwHome)) return pwHome;
  } catch {}
  return os.homedir();
}

function resolveSnapCommon() {
  if (process.env.SNAP_USER_COMMON && fs.existsSync(process.env.SNAP_USER_COMMON)) {
    return process.env.SNAP_USER_COMMON;
  }
  const cand = path.join(resolveRealHome(), 'snap', 'chromium', 'common');
  return fs.existsSync(cand) ? cand : null;
}

function findChromium() {
  const explicit = process.env.AIRIG_CHROMIUM_BIN;
  if (explicit && explicit.trim() && fs.existsSync(explicit.trim())) {
    return explicit.trim();
  }
  for (const candidate of [
    '/usr/bin/chromium-browser',
    '/usr/bin/chromium',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/snap/bin/chromium',
  ]) {
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new Error('Chromium binary not found');
}

function findXvfb() {
  if (fs.existsSync('/usr/bin/Xvfb')) return '/usr/bin/Xvfb';
  try {
    const out = execFileSync('which', ['Xvfb'], { encoding: 'utf8' }).trim();
    if (out) return out;
  } catch {}
  throw new Error('Xvfb is not installed');
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForFile(file, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (fs.existsSync(file)) return true;
    await new Promise((r) => setTimeout(r, Math.min(100, Math.max(0, deadline - Date.now()))));
  }
  return false;
}

function killGroup(pid) {
  if (!pid) return;
  try {
    process.kill(-pid, 'SIGKILL');
  } catch {
    try {
      process.kill(pid, 'SIGKILL');
    } catch {}
  }
}

async function main() {
  const chromiumBin = findChromium();
  const xvfbBin = findXvfb();

  let xvfb = null;
  let display = null;
  for (let n = 90; n <= 135; n++) {
    const socket = `/tmp/.X11-unix/X${n}`;
    if (fs.existsSync(socket)) continue;
    const child = spawn(
      xvfbBin,
      [`:${n}`, '-screen', '0', '1920x1080x24', '-nolisten', 'tcp'],
      { detached: true, stdio: 'ignore' },
    );
    const ok = await waitForFile(socket, 3000);
    if (ok) {
      xvfb = child;
      display = n;
      break;
    }
    killGroup(child.pid);
  }
  if (!xvfb || display === null) {
    throw new Error('Could not start Xvfb');
  }

  // Always place temporary profiles inside real ~/snap/chromium/common when present so
  // Snap-confined Chromium works even when HOME=/tmp/... is set and parallel runs never collide.
  const snapCommon = resolveSnapCommon();
  let profileDir;
  let tempProfile = false;
  if (explicitProfile) {
    profileDir = explicitProfile;
    fs.mkdirSync(profileDir, { recursive: true });
  } else if (snapCommon) {
    const uniq = `airig-probe-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    profileDir = path.join(snapCommon, uniq);
    fs.mkdirSync(profileDir, { recursive: true });
    tempProfile = true;
  } else {
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'airig-browser-probe-'));
    tempProfile = true;
  }

  for (const stale of ['DevToolsActivePort', 'SingletonLock', 'SingletonCookie', 'SingletonSocket']) {
    try {
      fs.rmSync(path.join(profileDir, stale), { force: true });
    } catch {}
  }

  let chromium = null;
  let ws = null;
  try {
    const args = [
      '--remote-debugging-port=0',
      `--user-data-dir=${profileDir}`,
      '--window-size=1440,900',
      `--lang=${locale}`,
      `--accept-lang=${acceptLang}`,
      '--disable-blink-features=AutomationControlled',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-networking',
      '--disable-sync',
      '--metrics-recording-only',
      '--mute-audio',
      '--disable-dev-shm-usage',
      'about:blank',
    ];
    chromium = spawn(chromiumBin, args, {
      detached: true,
      stdio: 'ignore',
      env: { ...process.env, HOME: resolveRealHome(), DISPLAY: `:${display}` },
    });

    const portFile = path.join(profileDir, 'DevToolsActivePort');
    const gotPortFile = await waitForFile(portFile, 10000);
    if (!gotPortFile) {
      throw new Error('Chromium did not write DevToolsActivePort');
    }
    const lines = fs.readFileSync(portFile, 'utf8').trim().split('\n');
    const port = Number.parseInt(lines[0], 10);
    if (!Number.isFinite(port)) {
      throw new Error(`Invalid DevTools port: ${lines[0]}`);
    }

    let target = null;
    const targetDeadline = Date.now() + 6000;
    while (Date.now() < targetDeadline) {
      try {
        const res = await fetch(`http://127.0.0.1:${port}/json`);
        const targets = await res.json();
        const page = Array.isArray(targets) ? targets.find((t) => t.type === 'page') : null;
        if (page && page.webSocketDebuggerUrl) {
          target = page;
          break;
        }
      } catch {}
      await sleep(100);
    }
    if (!target) {
      throw new Error('No page target found on DevTools port');
    }

    ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', () => resolve(), { once: true });
      ws.addEventListener('error', (e) => reject(new Error(`WebSocket error: ${e.message || e}`)), { once: true });
    });

    let nextId = 1;
    const pending = new Map();
    ws.addEventListener('message', (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }
      if (msg.id && pending.has(msg.id)) {
        const { resolve, reject } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) reject(new Error(`CDP error: ${JSON.stringify(msg.error)}`));
        else resolve(msg.result ?? null);
      }
    });

    function send(method, params = {}, timeoutMs = 10000) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`CDP timeout waiting for ${method}`));
        }, timeoutMs);
        pending.set(id, {
          resolve: (v) => {
            clearTimeout(timer);
            resolve(v);
          },
          reject: (e) => {
            clearTimeout(timer);
            reject(e);
          },
        });
        ws.send(JSON.stringify({ id, method, params }));
      });
    }

    await send('Page.enable', {});
    await send('Runtime.enable', {});
    const nav = await send('Page.navigate', { url: targetUrl });
    if (nav && nav.errorText) {
      throw new Error(`Navigation failed: ${nav.errorText}`);
    }

    const selLiteral = JSON.stringify(waitSelector || '');
    const statusExpr = `(() => {
      const sel = ${selLiteral};
      const title = document.title || "";
      const href = location.href || "";
      const ready = document.readyState || "";
      const html = document.documentElement ? document.documentElement.outerHTML : "";
      const bodyText = document.body ? (document.body.innerText || "") : "";
      const lcHtml = html.toLowerCase();
      const lcBody = bodyText.toLowerCase();
      const challenge = lcHtml.includes('geo.captcha-delivery.com') || lcHtml.includes('captcha-delivery') || lcHtml.includes('cf-turnstile') || lcHtml.includes('challenges.cloudflare.com') || lcHtml.includes('g-recaptcha') || lcHtml.includes('h-captcha') || lcBody.includes('verify you are human') || lcBody.includes('are you a robot');
      const textChunks = [];
      if (document.body && document.body.innerText) textChunks.push(document.body.innerText);
      const controls = [];
      const seenCtrl = new Set();
      let selectorFound = false;
      const collectRoot = (root) => {
        if (!root || !root.querySelectorAll) return;
        if (sel && !selectorFound) {
          try { if (root.querySelector(sel)) selectorFound = true; } catch {}
        }
        for (const el of root.querySelectorAll('input, textarea, select, button, [role="button"], iframe')) {
          if (controls.length >= 30) break;
          const tag = (el.tagName || '').toLowerCase();
          const type = el.getAttribute('type') || '';
          const name = el.getAttribute('name') || el.id || '';
          const ph = el.getAttribute('placeholder') || el.getAttribute('aria-label') || '';
          const txt = (el.innerText || el.value || '').replace(/\\s+/g, ' ').trim().slice(0, 60);
          const desc = [tag, type && ('type=' + type), name && ('name=' + name), ph && ('placeholder=' + ph), txt && ('"' + txt + '"')].filter(Boolean).join(' ');
          if (desc && !seenCtrl.has(desc)) { seenCtrl.add(desc); controls.push(desc); }
        }
        for (const el of root.querySelectorAll('*')) {
          if (el.shadowRoot) {
            for (const child of el.shadowRoot.children || []) {
              const ctag = (child.tagName || '').toLowerCase();
              if (ctag === 'style' || ctag === 'script' || ctag === 'noscript' || ctag === 'template') continue;
              const ct = (child.innerText || child.textContent || '').trim();
              if (ct) textChunks.push(ct);
            }
            collectRoot(el.shadowRoot);
          }
        }
      };
      collectRoot(document);
      const fullVisible = textChunks.join('\\n').trim();
      return {
        title,
        url: href,
        readyState: ready,
        challenge,
        htmlLen: html.length,
        bodyLen: fullVisible.length,
        controls,
        selectorFound,
        textPreview: fullVisible.slice(0, 2000),
      };
    })()`;

    let status = null;
    const navStart = Date.now();
    const hardDeadline = navStart + Math.max(waitMs + 4000, 12000);
    let prevSig = '';
    let stableTicks = 0;

    while (Date.now() < hardDeadline) {
      const evalRes = await send('Runtime.evaluate', {
        expression: statusExpr,
        returnByValue: true,
        awaitPromise: false,
      });
      const value = evalRes?.result?.value;
      if (value) {
        status = value;
        const elapsed = Date.now() - navStart;
        if (status.readyState === 'complete' && !status.challenge && status.url !== 'about:blank') {
          const sig = `${status.bodyLen}:${status.controls?.length || 0}`;
          if (sig === prevSig) stableTicks += 1;
          else {
            prevSig = sig;
            stableTicks = 0;
          }
          if (waitSelector) {
            if (status.selectorFound || elapsed >= waitMs) break;
          } else if (
            elapsed >= waitMs ||
            ((status.bodyLen >= 200 || (status.controls?.length || 0) >= 3) && elapsed >= 1500 && stableTicks >= 2)
          ) {
            break;
          }
        }
      }
      await sleep(250);
    }
    if (!status) {
      throw new Error('Could not evaluate page status');
    }

    let evalResult = undefined;
    if (evalExpr) {
      const ev = await send('Runtime.evaluate', {
        expression: evalExpr,
        returnByValue: true,
        awaitPromise: true,
      });
      evalResult = ev?.result?.value ?? ev?.result?.description ?? null;
    }

    const out = {
      title: status.title,
      url: status.url,
      bodyLen: status.bodyLen,
      htmlLen: status.htmlLen,
      challenge: status.challenge,
      readyState: status.readyState,
      controls: status.controls || [],
      textPreview: status.textPreview || '',
    };
    if (evalResult !== undefined) out.evalResult = evalResult;
    console.log(JSON.stringify(out, null, 2));
  } finally {
    if (ws) {
      try { ws.close(); } catch {}
    }
    killGroup(chromium?.pid);
    killGroup(xvfb?.pid);
    if (display !== null) {
      try { fs.rmSync(`/tmp/.X11-unix/X${display}`, { force: true }); } catch {}
    }
    if (tempProfile) {
      try { fs.rmSync(profileDir, { recursive: true, force: true }); } catch {}
    }
  }
}

main().catch((err) => {
  console.error(`probe_browser failed: ${err.message}`);
  process.exitCode = 1;
});
