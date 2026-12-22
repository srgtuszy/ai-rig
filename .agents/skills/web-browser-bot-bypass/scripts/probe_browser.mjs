#!/usr/bin/env node
// Probe a URL with a real non-headless Chromium session under Xvfb and CDP.
// Usage: node scripts/probe_browser.mjs [url]
// Prints JSON: { title, url, bodyLen, htmlLen, challenge, readyState }

import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const targetUrl = process.argv[2];
if (!targetUrl) {
  console.error("Usage: node scripts/probe_browser.mjs <url>");
  process.exit(2);
}
const locale = process.env.AIRIG_BROWSER_LOCALE || 'pl-PL';
const acceptLang = process.env.AIRIG_BROWSER_ACCEPT_LANG || 'pl-PL,pl,en-US,en';
const home = os.homedir();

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
  for (let n = 90; n <= 120; n++) {
    const socket = `/tmp/.X11-unix/X${n}`;
    if (fs.existsSync(socket)) continue;
    const child = spawn(findXvfb(), [
      `:${n}`,
      '-screen', '0', '1920x1080x24',
      '-nolisten', 'tcp',
    ], { detached: true, stdio: 'ignore' });
    const ok = await waitForFile(`/tmp/.X11-unix/X${n}`, 3000);
    if (ok) {
      xvfb = child;
      display = n;
      break;
    }
    killGroup(child.pid);
    xvfb = null;
  }
  if (!xvfb || display === null) {
    throw new Error('Could not start Xvfb');
  }

  const snapCommon = path.join(home, 'snap', 'chromium', 'common');
  let profileDir;
  let tempProfile = false;
  if (fs.existsSync(snapCommon)) {
    profileDir = path.join(snapCommon, 'airig-browser-profile-probe');
    fs.mkdirSync(profileDir, { recursive: true });
  } else {
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'airig-browser-probe-'));
    tempProfile = true;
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
      env: { ...process.env, DISPLAY: `:${display}` },
    });

    const activePortFile = path.join(profileDir, 'DevToolsActivePort');
    const gotPortFile = await waitForFile(path.join(profileDir, 'DevToolsActivePort'), 10000);
    if (!gotPortFile) {
      throw new Error('Chromium did not write DevToolsActivePort');
    }
    const lines = fs.readFileSync(path.join(profileDir, 'DevToolsActivePort'), 'utf8').trim().split('\n');
    const port = Number.parseInt(lines[0], 10);
    if (!Number.isFinite(port)) {
      throw new Error(`Invalid DevTools port: ${lines[0]}`);
    }

    let target = null;
    const targetDeadline = Date.now() + 5000;
    while (Date.now() < targetDeadline) {
      try {
        const res = await fetch(`http://127.0.0.1:${port}/json`);
        const targets = await res.json();
        const page = targets.find((t) => t.type === 'page');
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
      ws.addEventListener('open', () => resolve());
      ws.addEventListener('error', (e) => reject(new Error(`WebSocket error: ${e.message || e}`)));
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

    function send(method, params = {}) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        ws.send(JSON.stringify({ id, method, params }));
      });
    }

    await send('Page.enable', {});
    await send('Runtime.enable', {});
    const nav = await send('Page.navigate', { url: targetUrl });
    if (nav && nav.errorText) {
      throw new Error(`Navigation failed: ${nav.errorText}`);
    }

    const statusExpr = `(() => {
      const title = document.title || "";
      const href = location.href || "";
      const ready = document.readyState || "";
      const html = document.documentElement ? document.documentElement.outerHTML : "";
      const bodyText = document.body ? document.body.innerText : "";
      const lcHtml = html.toLowerCase();
      const lcBody = bodyText.toLowerCase();
      const challenge = html.includes('geo.captcha-delivery.com') || html.includes('captcha-delivery') || html.includes('cf-turnstile') || html.includes('challenges.cloudflare.com') || html.includes('g-recaptcha') || html.includes('h-captcha') || lcBody.includes('verify you are human') || lcBody.includes('are you a robot');
      return { title, url: href, readyState: ready, challenge, htmlLen: html.length, bodyLen: bodyText.length };
    })()`;

    let status = null;
    const deadline = Date.now() + 12000;
    while (Date.now() < deadline) {
      const evalRes = await send('Runtime.evaluate', {
        expression: statusExpr,
        returnByValue: true,
        awaitPromise: false,
      });
      const value = evalRes?.result?.value;
      if (value) {
        status = value;
        if (status.readyState === 'complete' && !status.challenge && status.url !== 'about:blank') {
          break;
        }
      }
      await sleep(250);
    }
    if (!status) {
      throw new Error('Could not evaluate page status');
    }

    // Give the page a short settle window after the challenge clears.
    await sleep(500);
    const finalRes = await send('Runtime.evaluate', {
      expression: statusExpr,
      returnByValue: true,
      awaitPromise: false,
    });
    const finalStatus = finalRes?.result?.value || status;
    console.log(JSON.stringify({
      title: finalStatus.title,
      url: finalStatus.url,
      bodyLen: finalStatus.bodyLen,
      htmlLen: finalStatus.htmlLen,
      challenge: finalStatus.challenge,
      readyState: finalStatus.readyState,
    }, null, 2));
  } finally {
    if (ws) {
      try { ws.close(); } catch {}
    }
    killGroup(chromium?.pid);
    killGroup(xvfb?.pid);
    if (tempProfile) {
      try { fs.rmSync(profileDir, { recursive: true, force: true }); } catch {}
    }
  }
}

main().catch((err) => {
  console.error(`probe_browser failed: ${err.message}`);
  process.exitCode = 1;
});
