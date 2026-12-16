import { cpSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

const distDir = resolve("node_modules/onnxruntime-web/dist");
const outDir = resolve("public/ort");
mkdirSync(outDir, { recursive: true });

if (existsSync(distDir)) {
  for (const name of readdirSync(distDir)) {
    if (name.endsWith(".wasm") || name.endsWith(".mjs")) {
      cpSync(resolve(distDir, name), resolve(outDir, name));
    }
  }
  console.log("Copied ONNX Runtime Web assets to public/ort/");
}
