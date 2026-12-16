/**
 * Client-side ONNX Runtime Web inference for PawFund.
 * Runs 100% in browser memory (zero server-side ML calls):
 *  - pawpularity.onnx (4.6 MB INT8): image -> Pawpularity score + 12 composition flag probs
 *  - adoption.onnx (0.38 MB): 26 numeric pet features -> P(AdoptionSpeed == 4)
 */

import type * as OrtType from "onnxruntime-web";

export interface ModelConfig {
  adoption_feature_names: string[];
  pawpularity_flags: string[];
  imagenet_mean: [number, number, number];
  imagenet_std: [number, number, number];
  breeds: { id: number; type: number; name: string }[];
  colors: { id: number; name: string }[];
  states: { id: number; name: string }[];
  care_cost_formula: {
    base_monthly_usd: Record<string, number>;
    age_multipliers: { lt_6m: number; "6_to_84m": number; gte_84m: number };
    health_multipliers: Record<string, number>;
  };
}

export interface PhotoScoreResult {
  fileName: string;
  previewUrl: string;
  pawpularity: number;
  flags: Record<string, number>;
  tips: string[];
}

export interface PetProfileInput {
  petName: string;
  species: number; // 1 = Dog, 2 = Cat
  ageMonths: number | "";
  breed1: number;
  breed2: number;
  gender: number;
  color1: number;
  maturitySize: number;
  furLength: number;
  vaccinated: number;
  dewormed: number;
  sterilized: number;
  health: number;
  quantity: number | "";
  fee: number | "";
  state: number;
  videoAmt: number | "";
  photoAmt: number | "";
  description: string;
  rescuerListingCount?: number | "";
}

let ortPromise: Promise<typeof OrtType> | null = null;
let configPromise: Promise<ModelConfig> | null = null;
let pawSessionPromise: Promise<OrtType.InferenceSession> | null = null;
let adoptSessionPromise: Promise<OrtType.InferenceSession> | null = null;

async function getOrt(): Promise<typeof OrtType> {
  if (!ortPromise) {
    ortPromise = import("onnxruntime-web/wasm").then((mod) => {
      mod.env.wasm.wasmPaths = "/ort/";
      mod.env.wasm.numThreads = 1;
      return mod as unknown as typeof OrtType;
    });
  }
  return ortPromise;
}

export async function loadModelConfig(): Promise<ModelConfig> {
  if (!configPromise) {
    configPromise = fetch("/models/model_config.json").then((r) => {
      if (!r.ok) throw new Error(`Failed to load model_config.json (${r.status})`);
      return r.json() as Promise<ModelConfig>;
    });
  }
  return configPromise;
}

async function getPawSession(): Promise<OrtType.InferenceSession> {
  if (!pawSessionPromise) {
    const ort = await getOrt();
    pawSessionPromise = ort.InferenceSession.create("/models/pawpularity.onnx", {
      executionProviders: ["wasm"],
    });
  }
  return pawSessionPromise;
}

async function getAdoptSession(): Promise<OrtType.InferenceSession> {
  if (!adoptSessionPromise) {
    const ort = await getOrt();
    adoptSessionPromise = ort.InferenceSession.create("/models/adoption.onnx", {
      executionProviders: ["wasm"],
    });
  }
  return adoptSessionPromise;
}

function buildPhotoTips(flags: Record<string, number>): string[] {
  // Thresholds anchored to training-set flag prevalences (Eyes 0.77, Face 0.90, Near 0.86, Occlusion 0.17, Blur 0.07).
  const tips: string[] = [];
  if ((flags["Blur"] ?? 0) >= 0.08) {
    tips.push("Photo appears soft or blurred — try brighter natural light or hold the camera steady.");
  }
  if ((flags["Occlusion"] ?? 0) >= 0.2) {
    tips.push("Remove bars, hands, or objects blocking the pet so the full body and face are clear.");
  }
  if ((flags["Near"] ?? 0) < 0.78) {
    tips.push("Step closer so the pet fills more of the frame.");
  }
  if ((flags["Eyes"] ?? 0) < 0.72) {
    tips.push("Capture clear eye contact at the pet's eye level.");
  }
  if ((flags["Face"] ?? 0) < 0.88) {
    tips.push("Center the pet's face clearly toward the camera.");
  }
  if ((flags["Collage"] ?? 0) >= 0.12) {
    tips.push("Use a single clear portrait instead of a multi-photo collage for the cover slot.");
  }
  if ((flags["Info"] ?? 0) >= 0.12) {
    tips.push("Avoid overlaying text or banners on the cover image.");
  }
  if (tips.length === 0) {
    tips.push("No major framing issues detected.");
  }
  return tips.slice(0, 4);
}

async function imageFileToTensor(
  ort: typeof OrtType,
  file: File,
  mean: [number, number, number],
  std: [number, number, number]
): Promise<{ tensor: OrtType.Tensor; previewUrl: string }> {
  if (!file.type.startsWith("image/") && !/\.(png|jpe?g|webp|gif|bmp)$/i.test(file.name)) {
    throw new Error(`"${file.name}" is not a supported image file (use JPG, PNG, or WebP).`);
  }

  const previewUrl = URL.createObjectURL(file);
  const img = await new Promise<HTMLImageElement>((resolveImg, rejectImg) => {
    const el = new Image();
    el.onload = () => resolveImg(el);
    el.onerror = () => {
      URL.revokeObjectURL(previewUrl);
      rejectImg(new Error(`Could not decode "${file.name}". The file may be corrupt or unsupported.`));
    };
    el.src = previewUrl;
  });

  const size = 224;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Browser canvas 2D context is unavailable.");
  }
  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  const chw = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;
    chw[i] = (r - mean[0]) / std[0];
    chw[plane + i] = (g - mean[1]) / std[1];
    chw[2 * plane + i] = (b - mean[2]) / std[2];
  }

  return {
    tensor: new ort.Tensor("float32", chw, [1, 3, size, size]),
    previewUrl,
  };
}

export async function scorePhotoInBrowser(file: File): Promise<PhotoScoreResult> {
  if (!file.type.startsWith("image/") && !/\.(png|jpe?g|webp|gif|bmp)$/i.test(file.name)) {
    throw new Error(`"${file.name}" is not a supported image file (use JPG, PNG, or WebP).`);
  }
  const [ort, cfg, session] = await Promise.all([getOrt(), loadModelConfig(), getPawSession()]);
  const { tensor, previewUrl } = await imageFileToTensor(ort, file, cfg.imagenet_mean, cfg.imagenet_std);
  const outputs = await session.run({ image: tensor });

  const scoreArr = outputs.pawpularity_score.data as Float32Array;
  const flagArr = outputs.flag_probs.data as Float32Array;
  const pawpularity = Math.max(1, Math.min(100, Math.round(scoreArr[0] * 1000) / 10));

  const flags: Record<string, number> = {};
  cfg.pawpularity_flags.forEach((name, idx) => {
    flags[name] = Number((flagArr[idx] ?? 0).toFixed(3));
  });

  return {
    fileName: file.name,
    previewUrl,
    pawpularity,
    flags,
    tips: buildPhotoTips(flags),
  };
}

function safeNum(val: number | "" | undefined, fallback: number, min = 0): number {
  if (val === "" || val === undefined || !Number.isFinite(Number(val))) return fallback;
  return Math.max(min, Number(val));
}

export function estimateMonthlyCareUsd(
  cfg: ModelConfig,
  species: number,
  ageMonths: number,
  health: number
): number {
  const base = cfg.care_cost_formula.base_monthly_usd[String(species)] ?? 40.0;
  const ageMult =
    ageMonths < 6
      ? cfg.care_cost_formula.age_multipliers.lt_6m
      : ageMonths >= 84
        ? cfg.care_cost_formula.age_multipliers.gte_84m
        : cfg.care_cost_formula.age_multipliers["6_to_84m"];
  const healthMult = cfg.care_cost_formula.health_multipliers[String(health)] ?? 1.0;
  return Math.round(base * ageMult * healthMult * 100) / 100;
}

export async function scorePetProfileInBrowser(
  input: PetProfileInput
): Promise<{ riskScore: number; estimatedMonthlyCareUsd: number }> {
  const [ort, cfg, session] = await Promise.all([getOrt(), loadModelConfig(), getAdoptSession()]);

  const age = safeNum(input.ageMonths, 12, 0);
  const qty = safeNum(input.quantity, 1, 1);
  const fee = safeNum(input.fee, 0, 0);
  const videoAmt = safeNum(input.videoAmt, 0, 0);
  const photoAmt = safeNum(input.photoAmt, 1, 0);
  const rescuerCount = safeNum(input.rescuerListingCount, 1, 1);
  const desc = (input.description || "").trim();
  const descWords = desc ? desc.split(/\s+/).length : 0;

  // Must match ADOPTION_BROWSER_FEATURES (26 float32 columns) from model_config.json.
  const vec = new Float32Array([
    input.species || 1,
    age,
    input.breed1 || 307,
    input.breed2 || 0,
    input.gender || 1,
    input.color1 || 1,
    0, // Color2
    0, // Color3
    input.maturitySize || 2,
    input.furLength || 1,
    input.vaccinated || 2,
    input.dewormed || 2,
    input.sterilized || 2,
    input.health || 1,
    qty,
    fee,
    input.state || 41326,
    videoAmt,
    photoAmt,
    fee === 0 ? 1 : 0, // is_free
    input.breed1 === 307 || input.breed2 > 0 ? 1 : 0, // is_mixed_breed
    photoAmt > 0 ? 1 : 0, // has_photo
    input.petName.trim().length > 0 ? 1 : 0, // has_name
    desc.length,
    descWords,
    rescuerCount,
  ]);

  const tensor = new ort.Tensor("float32", vec, [1, 26]);
  const outputs = await session.run({ input: tensor });
  const probs = outputs.probabilities.data as Float32Array;
  const riskScore = Math.max(0, Math.min(1, Number((probs[1] ?? 0.5).toFixed(4))));

  return {
    riskScore,
    estimatedMonthlyCareUsd: estimateMonthlyCareUsd(cfg, input.species || 1, age, input.health || 1),
  };
}
