"""Flask backend:  POST /api/analyze (photos -> measurements, body shape, sizes),  POST /api/recommend (edited numbers -> sizes)."""
import base64
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from .engine import learned
from .engine.pipeline import InputError, TYPICAL_ERR_CM, measure_person
from .engine.vision import PhotoError
from .sizing.recommend import recommend
from .sizing.warehouse import Warehouse

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = Path(os.environ.get("FITSENSE_PRODUCTS", ROOT / "products"))
MEASUREMENT_OUTPUTS = Path(os.environ.get("FITSENSE_MEASUREMENT_OUTPUTS", ROOT / "measurement_outputs"))
log = logging.getLogger("fitsense")
ERRORS = {k: (v or 0) for k, v in TYPICAL_ERR_CM.items()}


def save_measurement_outputs(overlays):
    """Save one analysis's pictures to measurement_outputs/<timestamp>/ (e.g. lines_front.jpg
    shows exactly where shoulder/chest/waist/hip were read). Returns the subfolder path,
    or None if there is nothing to save; a disk failure must never fail the analysis."""
    if not overlays:
        return None
    try:
        folder = MEASUREMENT_OUTPUTS / datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        folder.mkdir(parents=True, exist_ok=True)
        for name, b64 in overlays.items():
            if b64:
                (folder / f"{name}.jpg").write_bytes(base64.b64decode(b64))
    except Exception:
        log.exception("could not save measurement output photos")
        return None
    return str(folder)


def create_app():
    app = Flask(__name__, static_folder=str(Path(__file__).with_name("static")), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
    app.json.sort_keys = False       # keep the measurements in a sensible order (shoulder, chest, waist, ...)
    warehouse = Warehouse(PRODUCTS)
    busy = threading.Lock()          # one analysis at a time: keeps memory use predictable
    last_result = {}                 # most recent analysis, so the separate /results page can load (and refresh) it

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/results")
    def results():
        return send_from_directory(app.static_folder, "results.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", products_folder=str(PRODUCTS), products_folder_exists=PRODUCTS.is_dir(),
                       measurement_outputs_folder=str(MEASUREMENT_OUTPUTS))

    @app.get("/api/last-result")
    def last_result_view():
        if "data" not in last_result:
            return jsonify(error="No results yet. Please add your photos on the home page first.", kind="input"), 404
        return jsonify(last_result["data"])

    @app.get("/api/model-info")
    def model_info():
        """Transparency endpoint: what the measurements were trained on and their honest errors."""
        return jsonify(learned.model_info())

    @app.get("/products/<path:p>")
    def product_file(p):
        return send_from_directory(PRODUCTS, p)

    @app.post("/api/analyze")
    def analyze():
        front, side = request.files.get("front"), request.files.get("side")
        if not front or not side:
            raise InputError("Please upload both a front photo and a side photo.")
        fb, sb = front.read(), side.read()
        if not fb or not sb:
            raise InputError("One of the photos is empty. Please choose the files again.")
        fit = (request.form.get("fit") or "regular").lower()
        if fit not in ("slim", "regular", "relaxed"):
            raise InputError("Fit must be slim, regular or relaxed.")
        with busy:
            result = measure_person(fb, sb, request.form.get("height_cm"), request.form.get("weight_kg"),
                                    request.form.get("gender"),
                                    use_prior=request.form.get("use_prior", request.form.get("use_dataset", "1")) != "0")
        result["recommendations"] = recommend(result["input"]["gender"], result["values_cm"], ERRORS, warehouse, fit=fit)
        result["measurement_outputs_folder"] = save_measurement_outputs(result.get("overlays"))
        result["fit"] = fit
        last_result["data"] = result    # the /results page reads this after the redirect from the input page
        return jsonify(result)

    @app.post("/api/recommend")
    def recommend_from_numbers():
        data = request.get_json(silent=True) or {}
        gender = (data.get("gender") or "").lower()
        if gender not in ("male", "female"):
            raise InputError("gender must be 'male' or 'female'.")
        values = {}
        for k, v in (data.get("values") or {}).items():
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise InputError(f"{k} must be a number.")
            if not 20 <= v <= 250:
                raise InputError(f"{k} = {v:g} cm is outside the believable range (20-250).")
            values[k] = v
        if not values:
            raise InputError("No measurements were sent.")
        fit = (data.get("fit") or "regular").lower()
        if fit not in ("slim", "regular", "relaxed"):
            raise InputError("fit must be slim, regular or relaxed.")
        return jsonify(recommendations=recommend(gender, values, ERRORS, warehouse, fit=fit))

    @app.errorhandler(PhotoError)
    def photo_error(e):
        return jsonify(error=str(e), kind="photo"), 422

    @app.errorhandler(InputError)
    def input_error(e):
        return jsonify(error=str(e), kind="input"), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(e):
        return jsonify(error="The photos are too large (limit 40 MB in total). Please use smaller photos.", kind="input"), 413

    @app.errorhandler(FileNotFoundError)
    def missing_file(e):
        log.exception("missing file")
        return jsonify(error=f"Server set-up problem: {e}", kind="server"), 500

    @app.errorhandler(Exception)
    def unexpected(e):
        if hasattr(e, "code") and isinstance(e.code, int) and e.code < 500:     # 404 etc.
            return jsonify(error=getattr(e, "description", str(e)), kind="http"), e.code
        log.exception("unexpected error")
        return jsonify(error="Something went wrong while analysing the photos. Please try different photos.", kind="server"), 500

    return app
