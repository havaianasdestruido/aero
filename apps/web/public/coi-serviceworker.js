// Cross-origin isolation for static hosts that cannot set COOP/COEP
// headers (GitHub Pages). The service worker rewrites same-origin
// responses to add the headers SharedArrayBuffer requires, then the
// page reloads once under its control and becomes crossOriginIsolated.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;

  const url = new URL(request.url);
  // wasm-bindgen imports this shim by absolute path; under a Pages
  // project subpath (/aero/) it actually lives inside the SW scope.
  let fetchRequest = request;
  if (url.origin === self.location.origin && url.pathname === "/js/persistent_cache_shim.js") {
    fetchRequest = new Request(new URL("js/persistent_cache_shim.js", self.registration.scope), request);
  }

  event.respondWith(
    fetch(fetchRequest)
      .then((response) => {
        if (response.status === 0) return response;
        const headers = new Headers(response.headers);
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        headers.set("Cross-Origin-Embedder-Policy", "require-corp");
        headers.set("Cross-Origin-Resource-Policy", "same-origin");
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      })
      .catch((error) => {
        console.error("coi-serviceworker fetch failed:", error);
        throw error;
      }),
  );
});
