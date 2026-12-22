# Verification evidence

These observations were verified on `gigachad` with the installed snap Chromium and Xvfb.

## Plain HTTP

- Request: `curl -i https://allegro.pl/`
- Result: HTTP 403.
- Response artifacts:
  - `datadome=...` cookie
  - `x-datadome-cid` header
  - inline config pointing at `geo.captcha-delivery.com/interstitial/?...dm=cd`

## Headless Chromium

- `chromium --headless=new --dump-dom https://allegro.pl/` returns a DataDome interstitial/captcha flow.
- It does not return the real Allegro homepage.

## Non-headless Chromium under Xvfb

- Xvfb screen: `1920x1080x24`.
- Chromium window: `1440,900`.
- Flags:
  - `--lang=pl-PL`
  - `--accept-lang=pl-PL,pl,en-US,en`
  - `--disable-blink-features=AutomationControlled`
  - `--disable-gpu`
- Result:
  - `title`: `Allegro - atrakcyjne ceny - Strona Główna`
  - `url`: `https://allegro.pl/?dd_referrer=`
  - `bodyLen`: `8032`
- `navigator.webdriver` is `false` with `--disable-blink-features=AutomationControlled`.

## Installed browser versions observed

- The wrapper `/usr/bin/chromium-browser` execs `/snap/bin/chromium`.
- `/snap/bin/chromium` is a symlink to `/usr/bin/snap`.
- The real process is `/snap/chromium/<rev>/usr/lib/chromium-browser/chrome`.
- Version probes observed `Chromium 157.0.8154.112 snap` and later `Chrome/159.0.0.0` / `Chromium 159.0.8103.38`.
- Do not force a stale `Chrome/136` user-agent. Let the browser send its native UA.

## Cleanup

- Kill the Chromium process group, not only the wrapper PID.
- Kill the Xvfb process.
- Verify no leftover Chromium processes remain.
