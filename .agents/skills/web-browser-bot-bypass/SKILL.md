---
name: web-browser-bot-bypass
description: Load bot-protected web pages (DataDome, Cloudflare, reCAPTCHA, hCaptcha) by running a real non-headless Chromium session under Xvfb with CDP control, native user-agent, locale matching, and a persistent profile. Use when plain HTTP fetch or headless Chromium returns a 403, interstitial, or human-verification challenge and you need the real rendered page.
---

# Web Browser Bot Bypass

Use this skill when a site returns a bot challenge to plain HTTP or headless Chromium.
Examples are DataDome on Allegro, Cloudflare Turnstile, reCAPTCHA, and hCaptcha.
The goal is to load the real rendered page in a real desktop browser session.

## Quick use

- In AI-Rig web chat or Pi, call the `skill` tool with `{"name":"web-browser-bot-bypass"}` to load this skill.
- Then call the AI-Rig `web_browse` tool directly:
  - Standard page: `{"url":"https://allegro.pl/"}`
  - Single-page application (SPA) or Shadow-DOM login view: `{"url":"https://xstation5.xtb.com/?branch=pl","wait_for_selector":"input[type=password]"}` (or with `"evaluate":"..."`)
  `web_browse` automatically handles `Xvfb`, anti-bot stealth (DataDome, Cloudflare, Turnstile), Snap-safe isolated profiles, SPA hydration waits, recursive Shadow-DOM visible text, Shadow-DOM `wait_for_selector`, interactive form controls, and optional JS evaluation — do **not** write ad-hoc `/tmp/cdp_*.mjs` bash scripts (`bash` blocks manual `Xvfb` / `chromium --remote-debugging-port` scripts by default and redirects to `web_browse`).
- Note on `chrome-devtools` MCP: the local `chrome-devtools` MCP server runs `--headless` Chrome (for unprotected localhost/dev apps). For external or bot-protected sites and Shadow-DOM SPAs, use `web_browse` (non-headless Chromium under Xvfb).
- For standalone CLI probing, run `node scripts/probe_browser.mjs <url> [--wait-ms 6000] [--selector "input"] [--eval "<js>"]` from this skill directory.
  The script uses an isolated per-run Snap-safe profile (even if `HOME` is overridden) and prints JSON with `title`, `url`, `bodyLen`, `htmlLen`, `challenge`, `controls`, and `textPreview`.

## Core technique

1. Do not use headless Chromium (`--headless=new`) for bot-protected sites.
   DataDome and Cloudflare detect headless mode and automation flags.
- Run a real non-headless Chromium under a virtual display (`Xvfb`).
- Use a screen larger than the browser window. Use `1920x1080` for Xvfb and `1440,900` for the window.
- Pass `--disable-blink-features=AutomationControlled`.
  This makes `navigator.webdriver` false.
- Do not override `--user-agent` with a stale version.
  Let Chromium send its native user-agent that matches the real binary version.
2. Match the locale to the target site.
   For Allegro, pass `--lang=pl-PL` and `--accept-lang=pl-PL,pl,en-US,en`.
- Use a persistent profile directory so cookies and clearance persist across visits.
  Snap-confined Chromium on Ubuntu requires profile dirs inside `~/snap/chromium/common`.
- Launch Chromium with `--remote-debugging-port=0`.
  Read `DevToolsActivePort` in the profile directory to get the port.
- Connect to the page target WebSocket from `http://127.0.0.1:<port>/json`.
  Enable `Page` and `Runtime`, navigate, wait for the challenge to resolve, then evaluate the DOM.
3. Clean up the whole process group.
   The `/usr/bin/chromium-browser` wrapper execs `/snap/bin/chromium`, which spawns `snap-confine` and the real `chrome` process.
  Kill the Chromium process group, not only the wrapper PID.
  Also kill the `Xvfb` process.

## Verification

- Plain curl to `https://allegro.pl/` returns HTTP 403.
  The response includes DataDome artifacts: a `datadome` cookie, an `x-datadome-cid` header, and `geo.captcha-delivery.com/interstitial`.
- Headless Chromium receives a DataDome interstitial instead of the homepage.
- Non-headless Chromium under Xvfb loads the real homepage:
  - `title`: `Allegro - atrakcyjne ceny - Strona Główna`
  - `url`: `https://allegro.pl/?dd_referrer=`
  - `bodyLen`: `8032`
- See `references/verification.md` for the exact observed evidence.
- See `references/cdp-protocol.md` for CDP commands and pitfalls.

## Pitfalls

- Do not force an old Chrome user-agent string. A stale UA mismatches the real browser and triggers detection.
- Do not use `--dump-dom` with headless mode for protected sites.
  Use CDP navigation and `Runtime.evaluate` instead.
- Do not busy-wait on GPU events or enable GPU rendering for the browser.
  Pass `--disable-gpu` to avoid VRAM contention with local inference.
- Do not use `pkill -f chromium` in a shell command that contains the same substring.
  Kill the process group by PID.
- Do not reuse a profile directory that is denied by snap AppArmor, and NEVER put `--user-data-dir` under `/tmp` or override `HOME=/tmp/...` when launching Snap-confined `/usr/bin/chromium-browser` (`/snap/bin/chromium` cannot write `DevToolsActivePort` in `/tmp`).
  Always place profiles inside the real user's `~/snap/chromium/common/<unique-dir>` and unlink any stale `DevToolsActivePort` and `SingletonLock` before spawning Chromium.
