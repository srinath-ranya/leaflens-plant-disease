#!/usr/bin/env python3
"""Start LeafLens on this computer and open it in the browser.

    python run_app.py                 # http://127.0.0.1:8000
    python run_app.py --port 9000 --no-browser

Needs: pip install -r backend/requirements.txt, and the models/ and site/ folders from the release download.
"""
import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASES = "https://github.com/srinath-ranya/leaflens-plant-disease/releases"


def main():
    ap = argparse.ArgumentParser(description="Start LeafLens on this computer.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    a = ap.parse_args()

    missing = [n for n, ok in (("models", any((ROOT / "models").glob("*/model.onnx"))),
                               ("site", (ROOT / "site" / "index.html").exists())) if not ok]
    if missing:
        sys.exit(f"Missing folder(s): {', '.join(missing)}.\nDownload leaflens-app-v1.0.zip from {RELEASES}\n"
                 f"and unzip it into {ROOT}")
    try:
        import uvicorn
        import fastapi, multipart, numpy, onnxruntime, PIL  # noqa: E401,F401
    except ImportError as e:
        sys.exit(f"Missing Python package ({e.name}). Run:  pip install -r backend/requirements.txt")

    os.environ.setdefault("REGISTRY_DIR", str(ROOT / "models"))
    os.environ.setdefault("SITE_DIR", str(ROOT / "site"))
    sys.path.insert(0, str(ROOT / "backend"))
    url = f"http://127.0.0.1:{a.port}"
    print(f"LeafLens is starting at {url}  (press Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(4, webbrowser.open, [url]).start()
    uvicorn.run("main:app", host="127.0.0.1", port=a.port, log_level="warning")   # this computer only


if __name__ == "__main__":
    main()
