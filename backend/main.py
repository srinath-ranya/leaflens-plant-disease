"""LeafLens API: FastAPI backend that serves every model in the registry.

    REGISTRY_DIR=path/to/registry uvicorn main:app --port 8082            # local
    (or run_app.py in the repository root, which also opens the website)

Environment:
  REGISTRY_DIR      folder of exported models (scripts/export_registry.py); default ../models
  SITE_DIR          the built website, served at / when present (default ../site)
  DEFAULT_MODEL     model id used when the request names none (default: first in the registry)
  SCOPE_MODEL       model id whose out-of-scope check gates every prediction (default: convnext-combined if loaded,
                    else each model checks itself)
  MODELS            optional comma list: only load these model ids
  MAX_LOADED        models kept in memory besides the default and the scope model (LRU; default 1). Others load on first use
  ALLOWED_ORIGINS   comma list for CORS (default: http://localhost:3000)
  MAX_UPLOAD_MB     default 10
  RATE_PER_MIN      requests per minute per IP on the predict endpoints (default 60)
  LEAF_DETECTOR     leaf detector folder (model.onnx + meta.json): a name inside the registry or a full path
                    (default leaf-detector). Missing -> the per-leaf endpoints answer 503
  EXTRA_MODELS      optional comma list of extra model folders (e.g. trial models outside the registry)
  LEAF_MODEL        classifier for each leaf: a registry model id, or a model folder (name inside the registry or a
                    full path). Default: the hidden folder _leaf-classifier if present (a model fine-tuned on leaf crops,
                    not listed among the models), else the scope model (one shared leaf classifier for every model
                    choice; since 9 Dec 2026 the leaf-trained ConvNeXt), else the requested model
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from inference import Model, Registry, open_image, pretty
from leaves import LeafFinder, leaf_report

HERE = Path(__file__).resolve().parent
REGISTRY_DIR = Path(os.getenv("REGISTRY_DIR", HERE.parent / "models"))
SITE_DIR = Path(os.getenv("SITE_DIR", HERE.parent / "site"))      # the built website (web/, "npm run build")
MAX_UPLOAD = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
RATE = int(os.getenv("RATE_PER_MIN", "60"))
STATE: dict = {}


def load_registry():
    only = [m for m in os.getenv("MODELS", "").split(",") if m] or None
    extra = [Path(p) for p in os.getenv("EXTRA_MODELS", "").split(",") if p]
    reg = Registry(REGISTRY_DIR, only, max_loaded=int(os.getenv("MAX_LOADED", "1")), extra=extra)
    default = os.getenv("DEFAULT_MODEL", "convnext-combined")   # 80.3% vs 74.6% on field photos without rice
    STATE["registry"] = reg
    STATE["default"] = default if default in reg.models else next(iter(reg.models))
    gate = os.getenv("SCOPE_MODEL", "convnext-combined")
    STATE["gate"] = reg.models.get(gate)
    reg.pin(STATE["default"], *([gate] if STATE["gate"] else []))
    if STATE["gate"] is not None:
        STATE["gate"].bank()
    det = Path(os.getenv("LEAF_DETECTOR", "leaf-detector"))
    det = det if det.is_absolute() else REGISTRY_DIR / det
    STATE["leaf_finder"] = LeafFinder(det) if (det / "model.onnx").exists() else None   # loads on first use
    lm = os.getenv("LEAF_MODEL", "_leaf-classifier")
    lp = Path(lm) if Path(lm).is_absolute() else REGISTRY_DIR / lm
    STATE["leaf_model"] = (reg.models.get(lm) or (Model(lp) if (lp / "labels.json").exists() else None)
                           or STATE["gate"])
    adv = HERE / "data" / "advice.json"
    STATE["advice"] = json.loads(adv.read_text(encoding="utf-8")) if adv.exists() else {}
    gdir = REGISTRY_DIR / "gallery"
    STATE["gallery_dir"] = gdir
    if (gdir / "gallery.json").exists():
        g = json.loads((gdir / "gallery.json").read_text(encoding="utf-8"))
        STATE["gallery"] = {it["id"]: it for it in g["images"]}
        STATE["credits"] = g.get("credits", {})
    else:
        STATE["gallery"], STATE["credits"] = {}, {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_registry()
    yield


app = FastAPI(title="LeafLens API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware,
                   allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")],
                   allow_origin_regex=os.getenv("ALLOWED_ORIGIN_REGEX") or None,
                   allow_methods=["GET", "POST"], allow_headers=["*"])

_hits: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE:
        raise HTTPException(429, "Too many requests; try again in a minute.")
    q.append(now)


def model_or_404(model_id: str | None):
    reg = STATE["registry"]
    mid = model_id or STATE["default"]
    if mid not in reg.models:
        raise HTTPException(404, f"unknown model '{mid}'. Available: {', '.join(reg.models)}")
    return reg.models[mid]


async def read_upload(file: UploadFile):
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD // 2**20} MB.")
    try:
        return open_image(data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "That file is not an image we can read (use JPEG, PNG or WebP).")


@app.get("/health")
def health():
    reg = STATE.get("registry")
    return {"status": "ok" if reg else "loading", "models": list(reg.models) if reg else [],
            "default_model": STATE.get("default"), "scope_model": getattr(STATE.get("gate"), "id", None),
            "gallery_images": len(STATE.get("gallery", {})), "time": time.time(),
            "loaded_models": [i for i, m in reg.models.items() if m.loaded] if reg else [], "memory_mb": memory_mb(),
            "leaf_detector": STATE["leaf_finder"].info() if STATE.get("leaf_finder") else None}


def memory_mb() -> dict | None:
    """current and peak resident memory (Linux only): useful on small hosts."""
    try:
        s = Path("/proc/self/status").read_text()
    except OSError:
        return None
    get = lambda k: int(s.split(f"{k}:")[1].split()[0]) // 1024
    return {"rss": get("VmRSS"), "peak": get("VmHWM")}


@app.get("/api/models")
def models():
    reg = STATE["registry"]
    gate = STATE.get("gate")
    lf, lm = STATE.get("leaf_finder"), STATE.get("leaf_model")
    return {"default": STATE["default"], "scope_model": gate.id if gate else None,
            "leaf_detector": lf.info() if lf else None, "leaf_model": lm.id if lm else None,
            "models": [m.card() for m in reg.models.values()]}


@app.get("/api/models/{model_id}/report")
def model_report(model_id: str):
    m = model_or_404(model_id)
    return {"card": m.card(), "report": m.report, "reliability": m.meta.get("reliability", {}),
            "temperatures": m.meta["calibration"]["temperatures"]}


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...), model_id: str | None = Form(None),
                  top_k: int = Form(5), heatmap: bool = Form(True), crop: str | None = Form(None)):
    rate_limit(request)
    m = model_or_404(model_id)
    im = await read_upload(file)
    return m.predict(im, top_k=max(1, min(top_k, 10)), want_heatmap=heatmap, advice=STATE["advice"], gate=STATE["gate"],
                     crop=crop or None)


@app.post("/api/compare")
async def compare(request: Request, file: UploadFile = File(...), crop: str | None = Form(None)):
    rate_limit(request)
    im = await read_upload(file)
    return {"results": [m.predict(im, top_k=3, want_heatmap=True, advice=STATE["advice"], gate=STATE["gate"],
                                  crop=crop or None)
                        for m in STATE["registry"].models.values()]}


@app.get("/api/gallery")
def gallery(source: str | None = None, crop: str | None = None, label: str | None = None,
            page: int = Query(1, ge=1), per_page: int = Query(24, ge=1, le=100)):
    items = list(STATE["gallery"].values())
    if source:
        items = [i for i in items if i["source"] == source]
    if crop:
        items = [i for i in items if i["crop"] == crop]
    if label:
        items = [i for i in items if i["label"] == label]
    allv = list(STATE["gallery"].values())
    facets = {"sources": sorted({i["source"] for i in allv}), "crops": sorted({i["crop"] for i in allv})}
    start = (page - 1) * per_page
    return {"total": len(items), "page": page, "per_page": per_page, "facets": facets, "credits": STATE["credits"],
            "images": [i | pretty(i["label"]) | {"url": f"/api/gallery/{i['id']}/image"}
                       for i in items[start:start + per_page]]}


@app.get("/api/gallery/{image_id}/image")
def gallery_image(image_id: str):
    it = STATE["gallery"].get(image_id)
    if not it:
        raise HTTPException(404, "no such gallery image")
    return FileResponse(STATE["gallery_dir"] / it["file"], media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/predict/gallery/{image_id}")
def predict_gallery(request: Request, image_id: str, model_id: str | None = Query(None), heatmap: bool = True,
                    crop: str | None = Query(None)):
    rate_limit(request)
    it = STATE["gallery"].get(image_id)
    if not it:
        raise HTTPException(404, "no such gallery image")
    m = model_or_404(model_id)
    im = open_image((STATE["gallery_dir"] / it["file"]).read_bytes())
    res = m.predict(im, want_heatmap=heatmap, advice=STATE["advice"], gate=STATE["gate"], crop=crop or None,
                    truth=it["label"])
    res["truth"] = pretty(it["label"]) | {"source": it["source"]}
    res["correct"] = res["prediction"]["label"] == it["label"]
    return res


def leaves_for(im, model_id: str | None, crop: str | None = None) -> dict:
    lf = STATE.get("leaf_finder")
    if lf is None:
        raise HTTPException(503, "The leaf finder is not installed on this server.")
    m = model_or_404(model_id)
    whole = m.predict(im, top_k=3, want_heatmap=False, advice=STATE["advice"], gate=STATE["gate"], crop=crop)
    lm = STATE.get("leaf_model") or m
    res = leaf_report(lf, lm, im, whole, advice=STATE["advice"], crop=crop)
    res["leaf_model"] = {"id": lm.id, "name": lm.meta["name"]}
    return res


@app.post("/api/predict/leaves")
async def predict_leaves(request: Request, file: UploadFile = File(...), model_id: str | None = Form(None),
                         crop: str | None = Form(None)):
    """per-leaf mode: find each leaf, classify it, summarise (how many leaves look diseased, with what)."""
    rate_limit(request)
    im = await read_upload(file)
    return leaves_for(im, model_id, crop or None)


@app.post("/api/predict/gallery/{image_id}/leaves")
def predict_gallery_leaves(request: Request, image_id: str, model_id: str | None = Query(None),
                           crop: str | None = Query(None)):
    rate_limit(request)
    it = STATE["gallery"].get(image_id)
    if not it:
        raise HTTPException(404, "no such gallery image")
    res = leaves_for(open_image((STATE["gallery_dir"] / it["file"]).read_bytes()), model_id, crop or None)
    res["truth"] = pretty(it["label"]) | {"source": it["source"]}
    return res


# last, so that /api, /health and /docs are matched first
if (SITE_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=SITE_DIR, html=True), name="site")
else:
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=int(os.getenv("PORT", "8082")))
