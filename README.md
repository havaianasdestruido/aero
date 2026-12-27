# Aero

A Windows 7 SP1 (32/64-bit) system emulator that runs entirely in the
browser: Rust → WASM core, Web Workers + SharedArrayBuffer, D3D9/10/11 →
WebGPU translation, virtio Windows guest drivers.

**This repository is greenfield and agent-owned.** The wiki is the source of
truth for what the project is, where it stands, and how work happens here:

- Start: [`wiki/README.md`](./wiki/README.md)
- The system in one page: [`wiki/overview.md`](./wiki/overview.md)
- Repo state & structure: [`wiki/state/repo-state-and-structure.md`](./wiki/state/repo-state-and-structure.md)
- Resume the Windows 7 bring-up: [`wiki/state/repo-state-and-structure.md`](./wiki/state/repo-state-and-structure.md)
- Working agreements: [`wiki/meta/working-agreements.md`](./wiki/meta/working-agreements.md)
- Agents: see [`AGENTS.md`](./AGENTS.md)

## Build and deploy

Prerequisites: Node 24 (see `.nvmrc`; `engines` requires `>=24 <25`), pnpm
(`packageManager` pins the version), `rustup`, and `just`. One-time setup
installs the pinned Rust toolchains (stable from `rust-toolchain.toml` plus
the nightly in `scripts/toolchains.json` needed for the threaded WASM build),
checks for `wasm-pack`, and installs JS dependencies:

```bash
just setup
```

Local development (builds the single-threaded and threaded WASM variants,
then starts the Vite dev server for the repo-root app, usually at
<http://localhost:5173>):

```bash
just dev
```

Production build (WASM variants + Vite bundle into `dist/`), then serve that
bundle locally with the cross-origin-isolation headers the threaded build
needs for `SharedArrayBuffer`:

```bash
just build
pnpm run preview   # vite preview, COOP/COEP headers set by the Vite config
```

### Static hosting / GitHub Pages

Deploy is just the static contents of `dist/` — there is no server component.
Two constraints matter:

- **Cross-origin isolation.** The threaded WASM variant requires
  `crossOriginIsolated === true`, i.e. `Cross-Origin-Opener-Policy:
  same-origin` and `Cross-Origin-Embedder-Policy: require-corp` (canonical
  values in `scripts/headers.json`). Hosts that can set response headers
  should send those. GitHub Pages cannot set headers, so a Pages deploy needs
  a service-worker shim (e.g. coi-serviceworker) registered before the app
  loads to inject them.
- **Base path.** The Vite config sets no `base`, so the bundle assumes it is
  served from the domain root. For a project Pages site served from a
  subpath, build with a matching base, e.g.
  `pnpm exec vite build --config vite.harness.config.ts --base=/aero/`
  (after `just wasm`), or serve it from a custom domain root.

**No guest image is hosted.** Neither this repo nor any deploy of it ships a
Windows ISO or disk image. The site is only the emulator: each visitor
selects their own image file in the browser, and it stays on their device.
