"""
app.py — HouseVision AI
─────────────────────────────────────────────────────────────────
Production Flask application.

Pipeline (image-first):
  1. MobileNetV2 → house type classification  (STEP 1 — primary)
  2. OpenCV       → 6 visual quality features  (STEP 2)
  3. XGBoost      → price regression           (STEP 3)
  4. Currency     → live USD/INR conversion    (STEP 4)

sq.ft is OPTIONAL — if not provided, estimated from house type.
"""

import os, uuid, base64, logging
from pathlib import Path

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config.settings import Config
from models.house_classifier import classify_house_image
from models.price_model import get_price_model
from utils.image_processor import analyze_image
from utils.price_engine import build_price_result
from utils.currency_converter import get_usd_to_inr

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(Config)
CORS(app)
Path(Config.UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)

# ── Pre-load models at startup ────────────────────────────────────────────────
logger.info("═" * 55)
logger.info("  HouseVision AI — Starting up")
logger.info("═" * 55)
logger.info("Loading XGBoost price model...")
_price_model = get_price_model()
logger.info(f"XGBoost ready  R²={_price_model.r2:.4f}")
logger.info("MobileNetV2 classifier will load on first request")
logger.info("═" * 55)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _save_b64(b64: str) -> str:
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    path = os.path.join(Config.UPLOAD_FOLDER, f"cap_{uuid.uuid4().hex}.jpg")
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64))
    return path


def _allowed(fname: str) -> bool:
    return "." in fname and fname.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _run_pipeline(image_path: str, sq_ft: float | None) -> dict:
    """
    Full 4-step pipeline.
    Returns JSON-serialisable result dict.
    """

    # ── STEP 1: House Classification ──────────────────────────────────────────
    logger.info("STEP 1 → MobileNetV2 classification")
    cls_result = classify_house_image(image_path)
    house_type = cls_result["house_type"]
    logger.info(f"  → {house_type}  conf={cls_result['confidence']:.3f}  via {cls_result['classifier']}")

    # ── STEP 2: OpenCV Feature Analysis ──────────────────────────────────────
    logger.info("STEP 2 → OpenCV visual analysis")
    cv_features = analyze_image(image_path)
    logger.info(f"  → brightness={cv_features['brightness_score']:.2f}  "
                f"edge={cv_features['edge_complexity_score']:.2f}  "
                f"context={cv_features['room_context']}")

    # ── STEP 3: XGBoost Price Prediction ─────────────────────────────────────
    logger.info(f"STEP 3 → XGBoost price prediction  sq_ft={sq_ft}")
    model_result = _price_model.predict(house_type, cv_features, sq_ft)
    logger.info(f"  → base=${model_result['price_usd']:,.0f}  "
                f"grade={model_result['grade']}  conf={model_result['confidence']}%")

    # ── STEP 4: Currency Conversion ───────────────────────────────────────────
    logger.info("STEP 4 → Currency conversion")
    inr_rate = get_usd_to_inr()
    logger.info(f"  → 1 USD = {inr_rate} INR")

    # ── Build final result ────────────────────────────────────────────────────
    prices = build_price_result(model_result, cv_features, house_type, sq_ft, inr_rate)

    return {
        "success": True,
        "classification": {
            "house_type":  house_type,
            "confidence":  cls_result["confidence"],
            "classifier":  cls_result["classifier"],
            "top_labels":  cls_result.get("top_labels", []),
            "type_scores": cls_result.get("type_scores", {}),
        },
        "prices":  prices,
        "model_r2": round(_price_model.r2 * 100, 1),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict/upload", methods=["POST"])
def predict_upload():
    """Handle file upload prediction."""
    # Optional sq_ft
    sq_ft = None
    raw = request.form.get("sq_ft", "").strip()
    if raw:
        try:
            v = float(raw)
            sq_ft = max(50, min(v, 50_000))
        except ValueError:
            return jsonify({"success": False, "error": "Square footage must be a number."}), 400

    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded."}), 400

    file = request.files["image"]
    if not _allowed(file.filename):
        return jsonify({"success": False, "error": "Unsupported file type. Use JPG/PNG/WEBP."}), 400

    filepath = os.path.join(Config.UPLOAD_FOLDER,
                            f"{uuid.uuid4().hex}_{secure_filename(file.filename)}")
    file.save(filepath)
    try:
        return jsonify(_run_pipeline(filepath, sq_ft))
    except Exception as e:
        logger.error(f"Upload pipeline error: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/predict/capture", methods=["POST"])
def predict_capture():
    """Handle live camera base64 prediction."""
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data received."}), 400

    sq_ft = None
    raw = str(data.get("sq_ft", "")).strip()
    if raw and raw not in ("", "null", "undefined"):
        try:
            v = float(raw)
            sq_ft = max(50, min(v, 50_000))
        except ValueError:
            pass

    b64 = data.get("image_data", "")
    if not b64:
        return jsonify({"success": False, "error": "No image data received."}), 400

    filepath = None
    try:
        filepath = _save_b64(b64)
        return jsonify(_run_pipeline(filepath, sq_ft))
    except Exception as e:
        logger.error(f"Capture pipeline error: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)


@app.route("/health")
def health():
    return jsonify({
        "status":     "ok",
        "model_r2":   round(_price_model.r2, 4),
        "classifier": "MobileNetV2+EfficientNetV2S",
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=Config.DEBUG)
