"""
models/house_classifier.py
─────────────────────────────────────────────────────────────────
STEP 1 — House Type Classification

Pipeline:
  1. CV-based Indian room classifier (rule-based, runs first, no ML needed)
     Detects signals specific to Indian spaces:
       - Ceiling fans, blue/bright painted walls, concrete floors
       - Pillar/columns, grille windows, mosaic tiles, marble floors
       - Furniture type, room proportions, wall finish
  2. MobileNetV2 + EfficientNetV2S ensemble (ImageNet-based)
     Used only as fallback or to BOOST confidence of CV result.

Final decision:
  - If CV confidence >= 0.55 → use CV result directly
  - If CV confidence 0.30–0.55 → blend CV + MobileNet
  - If CV confidence < 0.30 → use MobileNet (fallback)

House types:
  luxury_villa, modern_house, apartment, townhouse,
  cottage, old_house, commercial, unknown
"""

import logging
import numpy as np
import os
import cv2

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PART 1: CV-BASED INDIAN ROOM CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

def _cv_classify_indian_room(image_path: str) -> dict:
    """
    Rule-based classifier using OpenCV visual signals tuned for Indian spaces.
    Returns {house_type, confidence, signals, method}
    """
    img = cv2.imread(image_path)
    if img is None:
        return {"house_type": "unknown", "confidence": 0.0, "signals": {}, "method": "cv_failed"}

    h, w = img.shape[:2]
    if w > 1024:
        img = cv2.resize(img, (1024, int(h * 1024 / w)))
        h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    signals = {}

    # ── 1. Ceiling Fan Detection ───────────────────────────────────────────────
    # Ceiling fans are ubiquitous in Indian spaces (residential + commercial)
    # They appear as circular/radial structures in the top 35% of frame
    top_gray = gray[:int(h * 0.35), :]
    top_blur = cv2.GaussianBlur(top_gray, (9, 9), 2)
    circles  = cv2.HoughCircles(top_blur, cv2.HOUGH_GRADIENT, dp=1.2,
                                minDist=50, param1=50, param2=22,
                                minRadius=15, maxRadius=130)
    fan_count = 0 if circles is None else min(int(circles.shape[1]), 5)
    signals["ceiling_fans"] = fan_count

    # ── 2. Wall Color Analysis ─────────────────────────────────────────────────
    wall_zone = hsv[int(h*0.20):int(h*0.70), :, :]
    hue_wall  = wall_zone[:, :, 0].astype(float)
    sat_wall  = wall_zone[:, :, 1].astype(float)
    val_wall  = wall_zone[:, :, 2].astype(float)
    mean_sat  = float(np.mean(sat_wall))
    mean_val  = float(np.mean(val_wall))

    # Blue/cyan walls (very common in Indian budget commercial/residential)
    blue_mask  = ((hue_wall >= 88) & (hue_wall <= 135)) & (sat_wall > 55)
    signals["blue_wall_ratio"] = float(np.sum(blue_mask) / blue_mask.size)

    # Green walls
    green_mask = ((hue_wall >= 35) & (hue_wall <= 88)) & (sat_wall > 50)
    signals["green_wall_ratio"] = float(np.sum(green_mask) / green_mask.size)

    # Yellow/cream walls (common in old Indian houses)
    yellow_mask = ((hue_wall >= 15) & (hue_wall <= 35)) & (sat_wall > 30)
    signals["yellow_wall_ratio"] = float(np.sum(yellow_mask) / yellow_mask.size)

    # White/off-white walls (modern apartments, premium)
    white_mask = (sat_wall < 30) & (val_wall > 160)
    signals["white_wall_ratio"] = float(np.sum(white_mask) / white_mask.size)

    # ── 3. Floor Material Detection ────────────────────────────────────────────
    floor_zone = gray[int(h * 0.72):, :]
    floor_std  = float(np.std(floor_zone))
    floor_mean = float(np.mean(floor_zone))
    # Concrete/cement: low texture variance, dark
    signals["concrete_floor"] = (floor_std < 22) and (floor_mean < 110)
    # Tile/mosaic: moderate variance, reflective
    signals["tile_floor"]     = (22 <= floor_std <= 55) and (floor_mean > 80)
    # Marble/polished: low variance, bright
    signals["marble_floor"]   = (floor_std < 20) and (floor_mean > 140)

    # ── 4. Ceiling & Height Signals ────────────────────────────────────────────
    ceiling_zone  = gray[:int(h * 0.18), :]
    ceiling_mean  = float(np.mean(ceiling_zone))
    ceiling_std   = float(np.std(ceiling_zone))
    signals["high_ceiling"]  = ceiling_mean > 150 and ceiling_std < 30
    signals["ceiling_bright"] = ceiling_mean > 180

    # Detect ceiling lines for height estimation
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 40, 120)
    lines   = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=55,
                               minLineLength=int(w * 0.10), maxLineGap=15)
    h_lines_y = []
    v_line_count = 0
    if lines is not None:
        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            angle  = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            if (angle < 12 or angle > 168) and length > w * 0.12:
                h_lines_y.append((y1 + y2) / 2)
            elif 75 < angle < 105 and length > h * 0.25:
                v_line_count += 1

    signals["v_line_count"] = v_line_count
    ceiling_y_line = min(h_lines_y) if h_lines_y else None
    signals["ceiling_frac"] = float(ceiling_y_line / h) if ceiling_y_line else 0.25

    # ── 5. Sharpness & Photo Quality ───────────────────────────────────────────
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    signals["sharpness"]    = lap_var
    signals["blurry"]       = lap_var < 80

    # ── 6. Overexposure (blown light source in frame) ─────────────────────────
    signals["overexposed_ratio"] = float(np.sum(lab[:, :, 0] > 228) / lab[:, :, 0].size)
    signals["overexposed"]       = signals["overexposed_ratio"] > 0.04

    # ── 7. Window/Light source detection ──────────────────────────────────────
    bright_mask = (lab[:, :, 0] > 200)
    bright_in_walls = float(np.sum(bright_mask[:int(h*0.7), :]) / (h * w * 0.7))
    signals["bright_spots"] = bright_in_walls

    # ── 8. Texture Richness (premium finishes) ─────────────────────────────────
    k   = np.ones((8, 8), np.float32) / 64
    sq  = cv2.filter2D((gray.astype(float))**2, -1, k)
    mn  = cv2.filter2D(gray.astype(float), -1, k)
    tex = float(np.mean(np.sqrt(np.maximum(sq - mn**2, 0))))
    signals["texture_richness"] = tex
    signals["premium_texture"]  = tex > 25

    # ── 9. Person/Object presence (affects classification confidence) ──────────
    dark_ratio = float(np.sum(hsv[:, :, 2] < 55) / (h * w))
    signals["dark_foreground_ratio"] = dark_ratio

    # ─────────────────────────────────────────────────────────────────────────
    # SCORING: assign scores to each house type based on signals
    # ─────────────────────────────────────────────────────────────────────────
    scores = {t: 0.0 for t in
              ["luxury_villa", "modern_house", "apartment",
               "townhouse", "cottage", "old_house", "commercial", "unknown"]}

    # ── COMMERCIAL signals ─────────────────────────────────────────────────────
    # Budget commercial hall: fans + blue walls + concrete + stacked furniture
    if fan_count >= 2:
        scores["commercial"] += 0.35
        scores["apartment"]  -= 0.10
    if signals["blue_wall_ratio"] > 0.15:
        scores["commercial"] += 0.20
        scores["old_house"]  += 0.10
    if signals["concrete_floor"]:
        scores["commercial"] += 0.15
        scores["old_house"]  += 0.10
        scores["luxury_villa"] -= 0.20
    if v_line_count >= 2:                     # pillar/column → commercial hall
        scores["commercial"] += 0.15
    if signals["overexposed"]:
        scores["commercial"] += 0.05          # typical of budget commercial photo
        scores["luxury_villa"] -= 0.15

    # ── APARTMENT signals ─────────────────────────────────────────────────────
    if signals["white_wall_ratio"] > 0.30:
        scores["apartment"]     += 0.25
        scores["modern_house"]  += 0.15
    if signals["tile_floor"] and not signals["concrete_floor"]:
        scores["apartment"]     += 0.20
        scores["modern_house"]  += 0.10
    if fan_count == 1 and signals["white_wall_ratio"] > 0.20:
        scores["apartment"]     += 0.15
    if signals["ceiling_frac"] > 0.30:        # lower ceiling → apartment
        scores["apartment"]     += 0.10

    # ── MODERN HOUSE signals ────────────────────────────────────────────────────
    if signals["marble_floor"]:
        scores["modern_house"]  += 0.20
        scores["luxury_villa"]  += 0.10
    if tex > 30 and signals["white_wall_ratio"] > 0.25:
        scores["modern_house"]  += 0.20
    if signals["premium_texture"] and not signals["blue_wall_ratio"] > 0.10:
        scores["modern_house"]  += 0.10

    # ── LUXURY VILLA signals ───────────────────────────────────────────────────
    if signals["marble_floor"] and tex > 35 and ceiling_mean > 170:
        scores["luxury_villa"]  += 0.35
    if signals["white_wall_ratio"] > 0.45 and tex > 40:
        scores["luxury_villa"]  += 0.20
    if lap_var > 300 and mean_val > 160 and mean_sat < 30:
        scores["luxury_villa"]  += 0.15

    # ── OLD HOUSE signals ──────────────────────────────────────────────────────
    if signals["yellow_wall_ratio"] > 0.20:
        scores["old_house"]     += 0.25
        scores["cottage"]       += 0.10
    if signals["concrete_floor"] and fan_count <= 1 and mean_val < 100:
        scores["old_house"]     += 0.20
    if signals["blurry"] and mean_val < 90:
        scores["old_house"]     += 0.10

    # ── COTTAGE signals ────────────────────────────────────────────────────────
    if signals["green_wall_ratio"] > 0.15:
        scores["cottage"]       += 0.20
    if signals["yellow_wall_ratio"] > 0.10 and signals["concrete_floor"]:
        scores["cottage"]       += 0.10

    # ── PENALISE "unknown" — we want a definitive answer ──────────────────────
    scores["unknown"] = max(0.0, 0.10 - max(scores.values()) * 0.5)

    # Clip and normalise
    scores = {k: max(0.0, v) for k, v in scores.items()}
    total  = sum(scores.values())
    if total > 0:
        scores = {k: v / total for k, v in scores.items()}

    best_type  = max(scores, key=scores.get)
    best_score = scores[best_type]

    logger.info(f"CV classifier → {best_type} ({best_score:.3f}) | signals: fans={fan_count}, "
                f"blue={signals['blue_wall_ratio']:.2f}, concrete={signals['concrete_floor']}, "
                f"tex={tex:.1f}, sharpness={lap_var:.1f}")

    return {
        "house_type":  best_type,
        "confidence":  round(best_score, 4),
        "type_scores": {k: round(v, 4) for k, v in scores.items()},
        "signals":     signals,
        "method":      "cv_indian_classifier",
    }


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: IMAGENET KEYWORD MAPPING (fallback)
# ─────────────────────────────────────────────────────────────────────────────

HOUSE_TYPE_KEYWORDS = {
    "luxury_villa": [
        "palace", "villa", "mansion", "castle", "chateau",
        "greenhouse", "fountain", "column", "balcony", "porch",
        "veranda", "gazebo", "marble", "chandelier",
    ],
    "modern_house": [
        "house", "building", "home", "residence", "dwelling",
        "window", "door", "roof", "facade", "brick",
        "steel", "glass", "sliding_door", "curtain_wall",
        "construction", "crane", "scaffolding",
        "foundation", "concrete", "cement", "architecture",
        "structure", "exterior", "driveway", "garage",
    ],
    "apartment": [
        "apartment", "flat", "condo", "condominium",
        "high_rise", "skyscraper", "tower_block", "tenement",
        "balcony_railing", "corridor", "lobby",
    ],
    "cottage": [
        "cottage", "cabin", "bungalow", "farmhouse",
        "barn", "wood", "thatched", "rural",
        "countryside", "garden", "picket_fence",
        "land", "plot", "field", "grass", "soil",
        "landscape", "terrain", "vacant", "open",
    ],
    "commercial": [
        "office", "mall", "shop", "store", "supermarket",
        "restaurant", "hotel", "lobby", "reception", "conference",
        "warehouse", "factory", "hangar", "canteen", "hall",
    ],
    "old_house": [
        "ruin", "old", "victorian", "colonial", "tudor",
        "heritage", "historic", "antique", "worn", "weathered",
    ],
}

INDOOR_HOUSE_LABELS = {
    "living_room", "dining_room", "bedroom", "kitchen", "bathroom",
    "fireplace", "staircase", "corridor", "library", "study",
    "sitting_room", "drawing_room", "family_room",
}


def _map_imagenet_to_house_type(predictions_top10: list) -> dict:
    scores = {k: 0.0 for k in HOUSE_TYPE_KEYWORDS}
    scores["unknown"] = 0.0
    for label, score in predictions_top10:
        label_lower = label.lower().replace(" ", "_")
        matched = False
        for htype, keywords in HOUSE_TYPE_KEYWORDS.items():
            if any(kw in label_lower for kw in keywords):
                scores[htype] += score
                matched = True
                break
        if not matched:
            if any(ind in label_lower for ind in INDOOR_HOUSE_LABELS):
                scores["modern_house"] += score * 0.8
            else:
                scores["unknown"] += score * 0.3
    best_type  = max(scores, key=scores.get)
    best_score = scores[best_type]
    if best_score < 0.02:
        best_type = "unknown"
    return {
        "house_type":  best_type,
        "confidence":  round(float(best_score), 4),
        "type_scores": {k: round(v, 4) for k, v in scores.items()},
        "top_labels":  [(l, round(float(s), 4)) for l, s in predictions_top10[:5]],
    }


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: IMAGENET MODELS (lazy-loaded)
# ─────────────────────────────────────────────────────────────────────────────

class HouseClassifier:
    _instance = None

    def __init__(self):
        self._mobilenet    = None
        self._efficientnet = None
        self._loaded       = False

    def _load(self):
        if self._loaded:
            return
        logger.info("Loading MobileNetV2 (primary deep classifier)...")
        try:
            import tensorflow as tf
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            tf.get_logger().setLevel("ERROR")

            from tensorflow.keras.applications import MobileNetV2, EfficientNetV2S
            from tensorflow.keras.applications.mobilenet_v2 import (
                preprocess_input as mv2_preprocess,
                decode_predictions as mv2_decode,
            )
            from tensorflow.keras.applications.efficientnet_v2 import (
                preprocess_input as eff_preprocess,
                decode_predictions as eff_decode,
            )
            self._mobilenet = MobileNetV2(weights="imagenet")
            self._mv2_pre   = mv2_preprocess
            self._mv2_dec   = mv2_decode
            logger.info("MobileNetV2 loaded ✓")
            try:
                self._efficientnet = EfficientNetV2S(weights="imagenet")
                self._eff_pre      = eff_preprocess
                self._eff_dec      = eff_decode
                logger.info("EfficientNetV2S loaded ✓")
            except Exception as e:
                logger.warning(f"EfficientNetV2S skipped: {e}")
            self._tf     = tf
            self._loaded = True
        except ImportError as e:
            logger.error(f"TensorFlow not available: {e}")
            raise RuntimeError("TensorFlow required. Run: pip install tensorflow")

    def _imagenet_classify(self, image_path: str) -> dict:
        self._load()
        tf = self._tf
        img_mv2 = tf.keras.utils.load_img(image_path, target_size=(224, 224))
        x_mv2   = tf.keras.utils.img_to_array(img_mv2)
        x_mv2   = np.expand_dims(x_mv2, 0)
        x_mv2   = self._mv2_pre(x_mv2)
        preds   = self._mobilenet.predict(x_mv2, verbose=0)
        decoded = self._mv2_dec(preds, top=10)[0]
        top10   = [(item[1], float(item[2])) for item in decoded]
        result  = _map_imagenet_to_house_type(top10)
        result["classifier"] = "MobileNetV2"

        if self._efficientnet is not None:
            try:
                img_eff = tf.keras.utils.load_img(image_path, target_size=(384, 384))
                x_eff   = tf.keras.utils.img_to_array(img_eff)
                x_eff   = np.expand_dims(x_eff, 0)
                x_eff   = self._eff_pre(x_eff)
                preds_e = self._efficientnet.predict(x_eff, verbose=0)
                dec_e   = self._eff_dec(preds_e, top=10)[0]
                top10_e = [(item[1], float(item[2])) for item in dec_e]
                res_e   = _map_imagenet_to_house_type(top10_e)

                # Ensemble: MobileNet 0.45 + EfficientNet 0.55
                ens = {}
                for htype in result["type_scores"]:
                    ens[htype] = (result["type_scores"].get(htype, 0) * 0.45 +
                                  res_e["type_scores"].get(htype, 0) * 0.55)
                best      = max(ens, key=ens.get)
                result    = {
                    "house_type":  best,
                    "confidence":  round(ens[best], 4),
                    "type_scores": {k: round(v, 4) for k, v in ens.items()},
                    "top_labels":  top10[:5],
                    "classifier":  "MobileNetV2+EfficientNetV2S ensemble",
                }
            except Exception as e:
                logger.warning(f"EfficientNet inference failed: {e}")

        return result

    def classify(self, image_path: str) -> dict:
        """
        Two-stage classification:
          Stage 1: CV-based Indian room classifier (fast, no GPU needed)
          Stage 2: ImageNet ensemble (used to validate or as fallback)

        Decision logic:
          - CV confidence >= 0.55 → CV result is definitive
          - CV confidence 0.30–0.55 → blend with ImageNet if it agrees
          - CV confidence < 0.30 → ImageNet fallback
        """
        # Stage 1: CV classifier
        cv_result = _cv_classify_indian_room(image_path)
        cv_conf   = cv_result["confidence"]
        cv_type   = cv_result["house_type"]

        logger.info(f"CV classifier: {cv_type} @ {cv_conf:.3f}")

        # High CV confidence → trust it directly
        if cv_conf >= 0.55:
            return {
                "house_type":  cv_type,
                "confidence":  cv_conf,
                "type_scores": cv_result["type_scores"],
                "top_labels":  [],
                "classifier":  "CV-Indian-Classifier (high confidence)",
                "cv_signals":  cv_result["signals"],
            }

        # Medium/low CV confidence → run ImageNet and blend
        try:
            ml_result = self._imagenet_classify(image_path)
            ml_type   = ml_result["house_type"]
            ml_conf   = ml_result["confidence"]

            logger.info(f"ImageNet: {ml_type} @ {ml_conf:.3f}")

            if cv_conf >= 0.30:
                # Blend: CV 0.65 + ImageNet 0.35
                blended = {}
                all_types = set(cv_result["type_scores"]) | set(ml_result.get("type_scores", {}))
                for t in all_types:
                    blended[t] = (cv_result["type_scores"].get(t, 0) * 0.65 +
                                  ml_result.get("type_scores", {}).get(t, 0) * 0.35)
                best_type  = max(blended, key=blended.get)
                best_score = blended[best_type]
                return {
                    "house_type":  best_type,
                    "confidence":  round(best_score, 4),
                    "type_scores": {k: round(v, 4) for k, v in blended.items()},
                    "top_labels":  ml_result.get("top_labels", []),
                    "classifier":  "CV-Indian+ImageNet blend",
                    "cv_signals":  cv_result["signals"],
                }
            else:
                # Low CV confidence → ImageNet leads, CV used as tiebreaker
                if ml_type == cv_type:
                    # Both agree → boost confidence
                    boosted = min(ml_conf + 0.15, 0.75)
                    ml_result["confidence"] = boosted
                ml_result["cv_signals"] = cv_result["signals"]
                ml_result["classifier"] += " (CV-verified)" if ml_type == cv_type else " (CV-fallback)"
                return ml_result

        except Exception as e:
            logger.warning(f"ImageNet classification failed, using CV result: {e}")
            cv_result["classifier"] = "CV-Indian-Classifier (ImageNet unavailable)"
            return cv_result


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON
# ─────────────────────────────────────────────────────────────────────────────

_classifier_instance = None

def get_classifier() -> HouseClassifier:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = HouseClassifier()
    return _classifier_instance

def classify_house_image(image_path: str) -> dict:
    """Public API: classify a house image."""
    return get_classifier().classify(image_path)