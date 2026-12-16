import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { resolve } from "node:path";

const distDir = resolve("node_modules/onnxruntime-web/dist");
const outDir = resolve("public/ort");

// Copy only standard CPU WASM binaries (~14.2 MB, well under Cloudflare Pages' 25 MiB limit).
const NEEDED = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
];

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

for (const name of NEEDED) {
  const src = resolve(distDir, name);
  if (existsSync(src)) {
    cpSync(src, resolve(outDir, name));
  }
}
console.log("Copied standard ONNX Runtime Web WASM assets to public/ort/");
