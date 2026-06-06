// WISDOM Service Worker v1
// Handles: offline caching, background sync, push notifications

const CACHE_NAME = "wisdom-v1";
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

// ── Fetch — serve from cache, fallback to network ─────────────
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);

  // Never cache API calls
  if (url.pathname.startsWith("/chat") || url.pathname.startsWith("/health") || url.pathname.startsWith("/generate")) {
    return;
  }

  // Cache-first for static assets
  if (e.request.method === "GET") {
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
  }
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
