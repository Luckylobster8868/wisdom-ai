// WISDOM Service Worker v2
// Handles: offline caching, background sync, push notifications
//
// FIXED (v2): index.html was cache-first with no expiry — once cached, a
// user's browser would NEVER re-fetch it from the server again, no matter
// how many times the deploy changed. Bumped CACHE_NAME (forces this
// deploy's activate handler to actually clear the old v1 cache, since the
// cleanup logic only deletes caches with a DIFFERENT name than the current
// one) and switched index.html specifically to network-first: always try
// the server first so new deploys show up immediately, only falling back
// to the cached copy if the network request genuinely fails (offline).

const CACHE_NAME = "wisdom-v3";
const STATIC_ASSETS = [
  "/static/index.html",
  "/static/manifest.json",
];

// ── Install ───────────────────────────────────────────────────
self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      return cache.addAll(STATIC_ASSETS).catch(() => {});
    })
  );
  self.skipWaiting();
});

// ── Activate ──────────────────────────────────────────────────
self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// ── Fetch — network-first for index.html, cache-first for everything else ──
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);

  // Only cache explicit static UI assets and top-level document navigations;
  // never cache authenticated API endpoints, auth routes, or SSE streams.
  if (e.request.method !== "GET") return;

  const isAppShell = url.pathname === "/static/index.html" || url.pathname === "/" || e.request.mode === "navigate";

  if (isAppShell) {
    // Network-first: always get the latest deploy. Cache is only a fallback
    // for genuine offline use, never the default source of truth.
    e.respondWith(
      fetch(e.request)
        .then((response) => {
          if (response && response.status === 200) {
            const clone = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(e.request, clone));
          }
          return response;
        })
        .catch(() => caches.match(e.request).then((cached) => cached || caches.match("/static/index.html")))
    );
    return;
  }

  if (!url.pathname.startsWith("/static/") && url.pathname !== "/favicon.ico") {
    return;
  }

  // Cache-first only for static frontend assets under /static/
  e.respondWith(
    caches.match(e.request).then((cached) => {
      if (cached) return cached;
      return fetch(e.request).then((response) => {
        if (response && response.status === 200) {
          const clone = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(e.request, clone));
        }
        return response;
      }).catch(() => caches.match("/static/index.html"));
    })
  );
});

// ── Push Notifications ────────────────────────────────────────
self.addEventListener("push", (e) => {
  const data = e.data ? e.data.json() : {};
  const title = data.title || "Wisdom";
  const body  = data.body  || "Wisdom is ready";
  e.waitUntil(
    self.registration.showNotification(title, {
      body,
      icon:  "/static/manifest.json",
      badge: "/static/manifest.json",
      vibrate: [100, 50, 100],
      data:  data.url || "/static/index.html",
      actions: [
        { action: "open",    title: "Open Wisdom" },
        { action: "dismiss", title: "Dismiss"     },
      ],
    })
  );
});

self.addEventListener("notificationclick", (e) => {
  e.notification.close();
  if (e.action === "dismiss") return;
  e.waitUntil(
    clients.matchAll({ type: "window", includeUncontrolled: true }).then((clientList) => {
      for (const c of clientList) {
        if (c.url.includes("index.html") && "focus" in c) return c.focus();
      }
      return clients.openWindow("/static/index.html");
    })
  );
});

// ── Background Sync ───────────────────────────────────────────
self.addEventListener("sync", (e) => {
  if (e.tag === "wisdom-sync") {
    e.waitUntil(Promise.resolve());
  }
});

// ── Message from page ─────────────────────────────────────────
self.addEventListener("message", (e) => {
  if (e.data === "skipWaiting") self.skipWaiting();
});
