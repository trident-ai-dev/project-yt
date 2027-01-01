/* Project YT service worker: shell cache only. API and SSE are never cached. */
const CACHE = 'project-yt-shell-v3';
const SHELL = ['/', '/manifest.webmanifest', '/icon-192.png', '/icon-512.png'];

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // One missing optional asset must not block the whole offline shell.
    await Promise.allSettled(SHELL.map(url => cache.add(url)));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  // Live data, event streams, service worker updates and media ranges always
  // go to the local server.
  if (url.pathname.startsWith('/api/') || url.pathname === '/sw.js') return;
  if (req.headers.has('range')) return;

  if (req.mode === 'navigate' || url.pathname === '/' || url.pathname === '/index.html') {
    event.respondWith((async () => {
      try {
        const res = await fetch(req);
        if (res && res.ok) {
          const copy = res.clone();
          event.waitUntil(caches.open(CACHE).then(cache => cache.put('/', copy)));
        }
        return res;
      } catch (err) {
        return (await caches.match('/')) || Response.error();
      }
    })());
    return;
  }

  // Static shell files: network-first so a new release updates immediately,
  // with a cached fallback when the server is offline.
  event.respondWith((async () => {
    try {
      const res = await fetch(req);
      if (res && res.ok) {
        const copy = res.clone();
        event.waitUntil(caches.open(CACHE).then(cache => cache.put(req, copy)));
      }
      return res;
    } catch (err) {
      const hit = await caches.match(req);
      return hit || Response.error();
    }
  })());
});
