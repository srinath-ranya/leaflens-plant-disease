// Client for the LeafLens FastAPI backend (backend/main.py). Types mirror the JSON it returns.

// empty = same address as the page (the built site, served by the backend)
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8082").replace(/\/$/, "");

export type ClassInfo = {
  label: string;
  crop: string;
  disease: string;
  crop_name: string;
  disease_name: string;
  healthy: boolean;
};

export type TopItem = ClassInfo & { prob: number };

export type Verdict = "confident" | "likely" | "unsure" | "out_of_scope";

export type Prediction = {
  model: { id: string; name: string };
  verdict: Verdict;
  in_scope: boolean;
  scope: { score: number; threshold: number; ratio: number | null };
  prediction: TopItem;
  confidence: number;
  top: TopItem[];
  photo_type: { field_prob: number; label: "field" | "lab" };
  temperature: number;
  reliability: { precision: number; n: number } | null;
  studied_crops: string[];
  advice: { name: string; advice: string } | null;
  heatmap?: string;
  heatmap_kind?: string;
  latency_ms: number;
  truth?: ClassInfo & { source: string };
  correct?: boolean;
  crop_given?: string | null; // the user's crop restricted the answer to that crop's diseases
  lookalike?: Lookalike | null; // the top two are diseases that look alike on field photos
  crop_ignored?: string | null; // the user's crop is not one this model studied
  support?: Support | null; // how the photo compares with the training photos
};

// the photo's 10 most similar training photos (model's own features) and how often answers this close were right
export type Support = {
  neighbours: (TopItem & { count: number })[];
  k: number;
  neighbours_field: number;
  closest_answer: number;
  closest_truth?: number | null;
  level: "close" | "similar" | "loose" | "unlike";
  level_name: string;
  test_acc: number;
  test_n: number;
};

export type Lookalike = { other: TopItem; look_for: Record<string, string | null> };

export type LeafStatus = "diseased" | "healthy" | "unsure";

export type LeafItem = {
  id: number;
  box: [number, number, number, number]; // x1, y1, x2, y2 as fractions of the photo
  det_score: number;
  status: LeafStatus;
  prediction: TopItem;
  confidence: number;
  top: TopItem[];
  verdict: "confident" | "likely" | "unsure";
  advice: { name: string; advice: string } | null;
  lookalike?: Lookalike | null;
};

export type LeafDetectorInfo = {
  arch: string;
  onnx_mb: number;
  conf: number;
  max_leaves: number;
  test_recall: number | null;
  test_precision: number | null;
  test_ap50: number | null;
  loaded: boolean;
};

export type LeafReport = {
  whole: Prediction;
  image: { width: number; height: number };
  leaves: LeafItem[];
  detector: LeafDetectorInfo;
  summary: {
    n_leaves: number;
    diseased: number;
    healthy: number;
    unsure: number;
    diseases: (TopItem & { leaves: number[] })[];
    note: "out_of_scope" | "no_leaves" | null;
  };
  leaf_ms?: number;
  leaf_model?: { id: string; name: string };
  truth?: ClassInfo & { source: string };
};

export type SourceMetric = { acc: number; macro_f1: number; n: number };

export type ModelCard = {
  id: string;
  name: string;
  description: string;
  arch: string;
  run_id: string;
  trained_on: string;
  n_classes: number;
  crops: string[];
  heatmap: string;
  onnx_mb: number;
  test_metrics: Record<string, SourceMetric>;
  calibration_ece: Record<string, { raw: number; calibrated: number }>;
  out_of_scope_eval: Record<string, { n: number; flagged: number; auroc_knn_vs_test: number; auroc_maxprob_vs_test: number }>;
  in_scope_test_flagged: number | null;
  loaded?: boolean;
  verdict_bands: Record<string, Record<"confident" | "likely" | "unsure", { share: number; acc: number | null }>>;
};

export type GalleryImage = ClassInfo & {
  id: string;
  file: string;
  source: string;
  domain: string;
  url: string;
};

export type Credit = { name: string; licence: string; licence_url: string; text: string; url: string };

export type GalleryPage = {
  total: number;
  page: number;
  per_page: number;
  facets: { sources: string[]; crops: string[] };
  credits: Record<string, Credit>;
  images: GalleryImage[];
};

async function asJson<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j?.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {}
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => fetch(`${API_URL}/health`, { cache: "no-store" }).then(asJson<{ status: string; models: string[]; default_model: string; gallery_images: number }>),
  models: () =>
    fetch(`${API_URL}/api/models`).then(
      asJson<{ default: string; scope_model: string | null; leaf_detector: LeafDetectorInfo | null; leaf_model: string | null; models: ModelCard[] }>,
    ),
  gallery: (q: { source?: string; crop?: string; page?: number; per_page?: number }) => {
    const p = new URLSearchParams();
    Object.entries(q).forEach(([k, v]) => v !== undefined && v !== "" && p.set(k, String(v)));
    return fetch(`${API_URL}/api/gallery?${p}`).then(asJson<GalleryPage>);
  },
  imageUrl: (img: GalleryImage) => `${API_URL}${img.url}`,
  // crop (optional): the user's crop; only that crop's diseases compete
  predictFile: (file: Blob, modelId: string, crop = "") => {
    const f = new FormData();
    f.append("file", file, "photo.jpg");
    f.append("model_id", modelId);
    if (crop) f.append("crop", crop);
    return fetch(`${API_URL}/api/predict`, { method: "POST", body: f }).then(asJson<Prediction>);
  },
  predictGallery: (id: string, modelId: string, crop = "") =>
    fetch(`${API_URL}/api/predict/gallery/${id}?model_id=${encodeURIComponent(modelId)}${crop ? `&crop=${encodeURIComponent(crop)}` : ""}`, {
      method: "POST",
    }).then(asJson<Prediction>),
  leavesFile: (file: Blob, modelId: string, crop = "") => {
    const f = new FormData();
    f.append("file", file, "photo.jpg");
    f.append("model_id", modelId);
    if (crop) f.append("crop", crop);
    return fetch(`${API_URL}/api/predict/leaves`, { method: "POST", body: f }).then(asJson<LeafReport>);
  },
  leavesGallery: (id: string, modelId: string, crop = "") =>
    fetch(
      `${API_URL}/api/predict/gallery/${id}/leaves?model_id=${encodeURIComponent(modelId)}${crop ? `&crop=${encodeURIComponent(crop)}` : ""}`,
      { method: "POST" },
    ).then(asJson<LeafReport>),
  compare: (file: Blob) => {
    const f = new FormData();
    f.append("file", file, "photo.jpg");
    return fetch(`${API_URL}/api/compare`, { method: "POST", body: f }).then(asJson<{ results: Prediction[] }>);
  },
};

/** Shrink a photo in the browser before upload (keeps uploads small; the model only needs 256 px). */
export async function shrinkImage(file: File, maxSide = 768): Promise<Blob> {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" } as ImageBitmapOptions).catch(() => null);
  if (!bmp) return file;
  const s = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s);
  c.height = Math.round(bmp.height * s);
  c.getContext("2d")!.drawImage(bmp, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob((b) => res(b || file), "image/jpeg", 0.9));
}

export const SOURCE_NAMES: Record<string, string> = {
  pv38: "PlantVillage (lab)",
  plantdoc: "PlantDoc (field)",
  paddy_doctor: "Paddy Doctor (field)",
  cotton: "Cotton (field)",
  ALL: "All test images",
};

export const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const titleCase = (s: string) => s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
