# CDP protocol notes

## Launch

- Start `Xvfb :<display> -screen 0 1920x1080x24 -nolisten tcp`.
- Wait for `/tmp/.X11-unix/X<display>`.
- Spawn Chromium with `DISPLAY=:<display>`.
- Use `--remote-debugging-port=0`.
- Chromium writes `DevToolsActivePort` in the profile directory.
  The first line is the port number.

## Target discovery

- `GET http://127.0.0.1:<port>/json` returns an array of targets.
- Find the object with `type == "page"` and `webSocketDebuggerUrl`.
- Connect to `webSocketDebuggerUrl` with a WebSocket client.

## Commands

- `Page.enable`
- `Runtime.enable`
- `Page.navigate` with `{"url": "<target>"}`.
- `Runtime.evaluate` with `returnByValue: true`.

## Polling expression

Use a small expression to check readiness and challenge markers.
Do not return the full DOM on every poll.

```js
(() => {
  const title = document.title || "";
  const href = location.href || "";
  const ready = document.readyState || "";
  const bodyText = document.body ? document.body.innerText : "";
  const lcBody = bodyText.toLowerCase();
  const challenge = lcBody.includes('verify you are human')
    || bodyText.includes('are you a robot');
  return { title, url: href, readyState: ready, challenge };
})()
```

- Wait until `readyState == "complete"`, `url != "about:blank"`, and `challenge == false`.
- Then evaluate `document.documentElement.outerHTML`, `document.title`, and `location.href`.

## Pitfalls

- `Page.navigate` may return `errorText` on failure.
- DataDome may redirect to `geo.captcha-delivery.com/interstitial`.
  Wait for the redirect to finish before reading the DOM.
- The page may have multiple targets. Pick the page target, not the browser target.
- Close the WebSocket and kill the process group in a `finally` block.
