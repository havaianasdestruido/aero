// Ensure the persistent GPU cache API is installed on `globalThis` before any WASM code tries to
// open it (used for D3D11 DXBC->WGSL shader translation caching).
import "../../gpu-cache/persistent_cache.ts";

type RawAeroD3d11WasmModule = any;

// The D3D11 package is always built single-threaded with private memory (see
// `apps/web/scripts/build_wasm.mjs`); both the `single` and `threaded` build
// invocations write the same canonical `pkg-single-d3d11` artifact. The glob
// is deliberately narrow so a stale `pkg-threaded-d3d11` directory from an
// older build is not bundled as a second, identical copy of the module.
const wasmImporters = import.meta.glob("./pkg-single-d3d11*/aero_d3d11_wasm.js");
const IS_DEV = (import.meta as { env?: { DEV?: boolean } }).env?.DEV === true;

let loaded: RawAeroD3d11WasmModule | null = null;

function requireLoaded(): RawAeroD3d11WasmModule {
  if (!loaded) {
    throw new Error("aero-d3d11 wasm module not initialized. Call the default init() export first.");
  }
  return loaded;
}

async function loadPackage(): Promise<RawAeroD3d11WasmModule> {
  const releasePath = "./pkg-single-d3d11/aero_d3d11_wasm.js";
  const devPath = "./pkg-single-d3d11-dev/aero_d3d11_wasm.js";

  const importer = wasmImporters[releasePath] ?? wasmImporters[devPath];
  if (!importer) {
    if (IS_DEV) {
      const tryDynamicImport = async (path: string): Promise<RawAeroD3d11WasmModule | null> => {
        try {
          return (await import(/* @vite-ignore */ path)) as RawAeroD3d11WasmModule;
        } catch {
          return null;
        }
      };
      const mod = (await tryDynamicImport(releasePath)) ?? (await tryDynamicImport(devPath));
      if (mod) {
        await mod.default();
        return mod;
      }
    }
    throw new Error(
      [
        "Missing aero-d3d11 WASM package.",
        "",
        "Build it with:",
        "  cd web",
        "  npm run wasm:build:single",
        "",
        "(The threaded build writes the same canonical pkg-single-d3d11 artifact.)"
      ].join("\n"),
    );
  }

  const mod = (await importer()) as RawAeroD3d11WasmModule;
  await mod.default();
  return mod;
}

export default async function init(): Promise<void> {
  if (loaded) return;
  loaded = await loadPackage();
}

export async function run_d3d11_shader_cache_demo(capsHash?: string | null): Promise<unknown> {
  const mod = requireLoaded();
  return (await mod.run_d3d11_shader_cache_demo(capsHash ?? null)) as unknown;
}
