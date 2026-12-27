const UI_VERSION = '__AIRIG_UI_VERSION__';
const CACHE_NAME = `airig-studio-shell-${UI_VERSION}`;
const SHELL_ASSETS = [
  '/',
  '/index.html',
  '/dashboard',
  '/styles.css',
  '/app.js',
  '/live.js',
  '/dashboard.js',
  '/markdown.js',
  '/manifest.webmanifest',
  '/icon.svg',
  '/icon-192.png',
  '/icon-512.png',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.all(
          SHELL_ASSETS.map((path) =>
            fetch(path, { cache: 'no-store' })
              .then((resp) => (resp.ok ? cache.put(path, resp) : undefined))
              .catch(() => undefined)
          )
        )
      )
      .then(() => self.skipWaiting())
      .catch(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') {
    self.skipWaiting();
  }
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Never intercept or buffer live inference API, SSE streams, health, or metrics.
  if (
    url.pathname.startsWith('/v1/') ||
    url.pathname.startsWith('/api/') ||
    url.pathname === '/health' ||
    url.pathname === '/metrics'
  ) {
    return;
  }

  // Network-first bypassing HTTP disk cache (`cache: 'no-store'`), falling back to
  // cached shell assets ONLY when offline or while airig-serve is restarting (502/503/504).
  const cacheKey = url.pathname;
  event.respondWith(
    fetch(req, { cache: 'no-store' })
      .then((resp) => {
        if (resp && resp.ok && resp.type === 'basic') {
          const copy = resp.clone();
          caches
            .open(CACHE_NAME)
            .then((cache) => cache.put(cacheKey, copy))
            .catch(() => {});
          return resp;
        }
        if (resp && resp.status >= 502 && resp.status <= 504) {
          return caches.match(cacheKey).then((cached) => {
            if (cached) return cached;
            if (req.mode === 'navigate') return caches.match('/index.html');
            return resp;
          });
        }
        return resp;
      })
      .catch(() =>
        caches.match(cacheKey).then((cached) => {
          if (cached) return cached;
          if (req.mode === 'navigate') return caches.match('/index.html');
          return new Response('Offline', { status: 503, statusText: 'Offline' });
        })
      )
  );
});
