"""Start FitSense – Intelligent Body Measurement System:   python run.py     then open http://127.0.0.1:5000"""
import logging
import os
import threading
import webbrowser

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from app.engine.vision import _get_landmarker
from app.server import PRODUCTS, create_app

if __name__ == "__main__":
    try:
        _get_landmarker()                                   # load the pose model now, not on the first request
    except FileNotFoundError as e:
        raise SystemExit(f"\nSET-UP PROBLEM: {e}\n")
    if not PRODUCTS.is_dir():
        print(f"\nNote: products folder not found at {PRODUCTS}. Run: python tools/make_sample_products.py\n")
    port = int(os.environ.get("PORT", 5000))
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    print(f"\nFitSense running at http://127.0.0.1:{port}   (Ctrl+C to stop)\n")
    create_app().run(host="127.0.0.1", port=port, threaded=True, debug=False)
