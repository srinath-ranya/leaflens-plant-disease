"""API tests against a real registry: REGISTRY_DIR=path/to/registry pytest backend/tests -q
Skipped when no registry is available (CI without model files)."""
import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REG = Path(os.getenv("REGISTRY_DIR", Path(__file__).resolve().parents[2] / "models"))
# test photos are not shipped; build them with scripts/build_gallery.py to run the accuracy tests too
needs_gallery = pytest.mark.skipif(not (REG / "gallery" / "gallery.json").exists(), reason="no test photos (models/gallery)")
pytestmark = pytest.mark.skipif(not any(REG.glob("*/meta.json")), reason="no model registry")


@pytest.fixture(scope="module")
def client():
    os.environ["REGISTRY_DIR"] = str(REG)
    os.environ["RATE_PER_MIN"] = "100000"
    import main
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        yield c


def jpeg(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health_and_models(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["models"]
    ms = client.get("/api/models").json()
    assert ms["default"] in [m["id"] for m in ms["models"]]


@needs_gallery
def test_gallery_prediction_matches_truth_mostly(client):
    g = client.get("/api/gallery", params={"source": "pv38", "per_page": 20}).json()
    assert g["total"] > 0 and "pv38" in g["credits"]
    res = [client.post(f"/api/predict/gallery/{i['id']}").json() for i in g["images"]]
    # the threshold keeps 95% of in-scope val images, so a few real leaves are flagged by design
    assert np.mean([r["in_scope"] for r in res]) >= 0.85, "too many lab test leaves flagged out of scope"
    assert np.mean([r["correct"] for r in res]) >= 0.9
    r = res[0]
    assert abs(sum(t["prob"] for t in r["top"]) - 1) < 0.2 and r["heatmap"].startswith("data:image/jpeg;base64,")


def test_upload_and_out_of_scope(client):
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (300, 400, 3))
    r = client.post("/api/predict", files={"file": ("x.jpg", jpeg(noise), "image/jpeg")}).json()
    assert r["verdict"] == "out_of_scope" and not r["in_scope"]
    grey = np.full((256, 256, 3), 128)
    r = client.post("/api/predict", files={"file": ("g.jpg", jpeg(grey), "image/jpeg")}).json()
    assert r["verdict"] == "out_of_scope"


def test_bad_inputs(client):
    assert client.post("/api/predict", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/api/predict", data={"model_id": "nope"},
                       files={"file": ("x.jpg", jpeg(np.zeros((64, 64, 3))), "image/jpeg")}).status_code == 404
    assert client.get("/api/gallery/doesnotexist/image").status_code == 404


def test_crop_restricts_answer(client):
    """a crop given by the user limits the answer to that crop's classes; an unknown crop is ignored."""
    y, x = np.mgrid[0:300, 0:300]
    leaf = np.full((300, 300, 3), 190.0)
    leaf[((x - 150) / 70) ** 2 + ((y - 150) / 120) ** 2 < 1] = (70, 130, 50)   # a drawn leaf: no dataset photo needed

    def ask(**params):
        return client.post("/api/predict", files={"file": ("leaf.jpg", jpeg(leaf), "image/jpeg")}, data=params).json()

    for crop in ("potato", "tomato"):
        r = ask(crop=crop)
        assert r["crop_given"] == crop
        assert r["prediction"]["crop"] == crop and all(t["crop"] == crop for t in r["top"])
    r2 = ask(crop="mango")
    assert r2["crop_given"] is None and r2["crop_ignored"] == "mango"
    r3 = ask()
    assert r3["crop_given"] is None and r3["crop_ignored"] is None


def test_each_leaf_upload(client):
    """'Each leaf' mode answers for an uploaded photo."""
    img = np.full((300, 400, 3), 128)
    r = client.post("/api/predict/leaves", files={"file": ("x.jpg", jpeg(img), "image/jpeg")})
    assert r.status_code == 200


def test_lookalike_pairs():
    """a known look-alike pair as the two best answers names the other disease and what to look for."""
    from inference import lookalike, pretty
    top = [pretty("potato__early_blight") | {"prob": 0.6}, pretty("potato__late_blight") | {"prob": 0.3}]
    la = lookalike(top)
    assert la and la["other"]["label"] == "potato__late_blight"
    assert la["look_for"]["potato__early_blight"] and la["look_for"]["potato__late_blight"]
    assert lookalike([pretty("potato__early_blight") | {"prob": 0.6}, pretty("potato__healthy") | {"prob": 0.3}]) is None
    assert lookalike(top[:1]) is None


@needs_gallery
def test_support_on_gallery_image(client):
    """the default model compares the photo with its training photos (needs backend/data/bank_labels)."""
    g = client.get("/api/gallery").json()
    item = next(i for i in g["images"] if i["source"] in ("plantdoc", "cotton"))
    r = client.post(f"/api/predict/gallery/{item['id']}").json()
    if r["verdict"] == "out_of_scope":
        return
    s = r["support"]
    assert s is not None and sum(n["count"] for n in s["neighbours"]) == s["k"]
    assert 0 <= s["closest_answer"] <= 1.0001 and s["level"] in ("close", "similar", "loose", "unlike")
    assert s.get("closest_truth") is not None
