# Web / shared runtime + WASM build tooling

> Note: The canonical browser host app lives at the repo root (`npm run dev`, `just dev`).
> The Vite app entrypoint in this directory (`apps/web/bringup.html`, `npm -w web run dev`) is
> legacy/experimental and is not used by CI/Playwright.

This directory contains shared runtime modules (`apps/web/src/...`) and the developer-facing WASM build
scripts used by the browser host.

## Useful pages (manual / diagnostics)

When serving the repo-root harness (`npm run dev` / `npm run dev:harness`) these are available under `/web/…`:

- `web/wddm-scanout-debug.html` — interactive WDDM scanoutState validation (guest RAM vs BAR1/VRAM backing, base_paddr/pitch/XRGB alpha forcing)
- `web/wddm-scanout-smoke.html` — non-interactive smoke harness used by Playwright (`tests/e2e/wddm_scanout_smoke.spec.ts`)
- `web/wddm-scanout-vram-smoke.html` — WDDM scanout smoke harness for BAR1/VRAM-backed scanout buffers (`tests/e2e/wddm_scanout_vram_smoke.spec.ts`)

## Commands

From the repo root:

```bash
npm run wasm:build:dev
npm run wasm:build:release
npm run wasm:size
```

Or from `web/` directly:

```bash
npm run wasm:build:dev
npm run wasm:build:release
npm run wasm:size
```

## Outputs

The build produces **two** WASM variants (**single-threaded** and **threaded/shared-memory**).

Each variant emits multiple wasm-pack packages under `apps/web/src/wasm/`:

- Core VM/runtime (`aero-wasm`):
  - **Single-threaded**: `apps/web/src/wasm/pkg-single/`
  - **Threaded** (shared memory + atomics): `apps/web/src/wasm/pkg-threaded/`
- GPU runtime (`aero-gpu-wasm`):
  - **Single-threaded**: `apps/web/src/wasm/pkg-single-gpu/`
  - **Threaded**: `apps/web/src/wasm/pkg-threaded-gpu/`
- Tier-1 compiler / JIT support (`aero-jit-wasm`):
  - **Canonical (always single-threaded)**: `apps/web/src/wasm/pkg-jit-single/`
  - Note: the runtime loader (`apps/web/src/runtime/jit_wasm_loader.ts`) intentionally uses the
    **single-threaded** package even in `crossOriginIsolated` / WASM-threads-capable environments,
    because a shared-memory build combined with a large `--max-memory` can cause eager allocation
    of a multi‑GiB `SharedArrayBuffer` during instantiation. The `threaded` build invocation
    writes this same artifact instead of a second, identical copy.
- D3D11 shader-cache demo (`aero-d3d11-wasm`):
  - **Canonical (always single-threaded)**: `apps/web/src/wasm/pkg-single-d3d11/`

Dev builds are written to:

- `apps/web/src/wasm/*-dev/` (e.g. `pkg-single-dev/`, `pkg-threaded-gpu-dev/`)

## Toolchains

- **Stable** (default): pinned in [`rust-toolchain.toml`](../rust-toolchain.toml).
- **Threaded/shared-memory WASM**: requires nightly `-Z build-std` and therefore uses the **pinned nightly**
  toolchain declared in [`scripts/toolchains.json`](../scripts/toolchains.json) (`rust.nightlyWasm`) plus
  `rust-src`. `just setup` installs the correct toolchains automatically (see
  [Rust toolchain policy](wiki/decisions/0009-rust-toolchain-policy.md)).

## Build modes

Build orchestration lives in `apps/web/scripts/build_wasm.mjs`.

- **Dev** (`npm run wasm:build:dev`): fast incremental build (`wasm-pack --dev`) with debug info.
- **Release** (`npm run wasm:build:release`): tuned for runtime performance. In addition to
  `wasm-pack --release`, the build injects explicit Rust codegen flags:
  - `-C opt-level=3`
  - `-C codegen-units=1`

WASM target features are injected via `RUSTFLAGS` (scoped to the build command only):

- Always: `+simd128,+bulk-memory`
- Threaded: `+atomics,+mutable-globals` plus shared-memory link args.

Threaded/shared-memory packages also enable the `wasm-threaded` Cargo feature to ensure the Rust
codebase takes the shared-memory-safe paths (byte-granular atomic loads/stores, shared scanout
state, etc).

## Optional `wasm-opt`

If `wasm-opt` (Binaryen) is available (on `PATH` or in `node_modules/.bin`), release builds are
post-processed with `-O4` plus the feature enables required by the chosen memory model (threads
vs single), and the per-package size delta is logged.

If it is not installed, the build still succeeds and prints a warning — the shipped WASM is then
roughly 10–25% larger. CI/deploy must install Binaryen and set `AERO_REQUIRE_WASM_OPT=1` so a
missing tool fails the build instead of silently bloating the bundle.

## Artifact size reporting

`npm run wasm:size` prints the raw + gzip sizes for:

- the `.wasm` binary
- the JS glue

for each available variant.
