"""
utils/image_processor.py
─────────────────────────────────────────────────────────────────
STEP 2 — OpenCV Visual Feature Extraction + Geometric Room Sizing

Extracts 6 quality signals + perspective-based sq.ft estimation.
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class HouseImageAnalyzer:

    def __init__(self, image_path: str):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        h, w = img.shape[:2]
        if w > 1024:
            img = cv2.resize(img, (1024, int(h * 1024 / w)))
        self.img    = img
        self.gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.img.shape[:2]

    # ── Quality Scores ─────────────────────────────────────────────────────────

    def brightness_score(self) -> float:
        lab = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
        L   = lab[:, :, 0].astype(float)
        mean_L = np.mean(L)
        overexposed_ratio  = np.sum(L > 230) / L.size
        underexposed_ratio = np.sum(L < 40)  / L.size
        overexpose_penalty  = min(overexposed_ratio * 3.0, 0.4)
        underexpose_penalty = min(underexposed_ratio * 2.0, 0.3)
        base_score = 1.0 - abs(mean_L - 130) / 130.0
        return float(np.clip(base_score - overexpose_penalty - underexpose_penalty, 0, 1))

    def edge_complexity_score(self) -> float:
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 0)
        e1 = cv2.Canny(blurred, 30,  90)
        e2 = cv2.Canny(blurred, 80, 200)
        d  = (np.sum(e1 > 0) * 0.6 + np.sum(e2 > 0) * 0.4) / e1.size
        return float(np.clip(d * 10, 0, 1))

    def color_quality_score(self) -> float:
        hsv      = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        sat      = hsv[:, :, 1].astype(float)
        val      = hsv[:, :, 2].astype(float)
        hue      = hsv[:, :, 0].astype(float)
        mean_sat = np.mean(sat)
        mean_val = np.mean(val)

        if mean_sat > 80:
            sat_score = np.clip(1.0 - (mean_sat - 80) / 120, 0, 0.5)
        else:
            sat_score = np.clip(1.0 - abs(mean_sat - 35) / 80, 0, 1)

        blue_cyan_mask = ((hue >= 90) & (hue <= 130)) & (sat > 60)
        blue_ratio     = np.sum(blue_cyan_mask) / hue.size
        blue_penalty   = min(blue_ratio * 1.5, 0.35)

        val_score = np.clip((mean_val - 60) / 150, 0, 1)
        score = sat_score * 0.40 + val_score * 0.60 - blue_penalty
        return float(np.clip(score, 0, 1))

    def sharpness_score(self) -> float:
        lap_var = cv2.Laplacian(self.gray, cv2.CV_64F).var()
        return float(np.clip(lap_var / 800, 0, 1))

    def texture_richness_score(self) -> float:
        k   = np.ones((8, 8), np.float32) / 64
        sq  = cv2.filter2D((self.gray.astype(float))**2, -1, k)
        mn  = cv2.filter2D(self.gray.astype(float), -1, k)
        std = np.sqrt(np.maximum(sq - mn**2, 0))
        return float(np.clip(np.mean(std) / 55, 0, 1))

    def space_openness_score(self) -> float:
        """
        Improved: uses background segmentation instead of largest contour.
        Contour method fails when furniture/people dominate the frame.
        """
        hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        # Dark foreground objects (people, furniture) have low value
        dark_mask = (hsv[:, :, 2] < 65)
        dark_ratio = np.sum(dark_mask) / dark_mask.size

        # Visible background (walls, floor, ceiling) = space indicator
        background_ratio = 1.0 - dark_ratio

        # Also use horizontal spread of bright regions (open space → wide bright band)
        bright_mask = (hsv[:, :, 2] > 100)
        bright_cols = np.sum(bright_mask, axis=0)
        spread = np.sum(bright_cols > (self.h * 0.1)) / self.w   # fraction of cols that are bright

        score = background_ratio * 0.6 + spread * 0.4
        return float(np.clip(score, 0, 1))

    # ── Geometric Room Size Estimation ────────────────────────────────────────

    def estimate_room_sqft(self) -> float:
        """
        Perspective-geometry based sq.ft estimation.

        Uses:
          1. Ceiling line detection (y-position → room depth signal)
          2. Horizontal FOV of typical phone camera (70°)
          3. Assumed camera-to-far-wall distance (calibrated to typical room photos)
          4. Detected structural lines for room width estimation

        Returns estimated sq.ft (clamped 200–6000).
        """
        h, w = self.h, self.w
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 0)
        edges   = cv2.Canny(blurred, 40, 120)
        lines   = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                  threshold=60, minLineLength=80, maxLineGap=15)

        # ── 1. Find ceiling / top structural horizontal line ──────────────────
        ceiling_y = None
        if lines is not None:
            h_lines_y = []
            for ln in lines:
                x1, y1, x2, y2 = ln[0]
                angle  = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                if (angle < 12 or angle > 168) and length > w * 0.12:
                    h_lines_y.append((y1 + y2) / 2)
            if h_lines_y:
                ceiling_y = min(h_lines_y)   # topmost strong horizontal = ceiling edge

        # ── 2. Geometry-based width & depth ───────────────────────────────────
        # Phone camera typical horizontal FOV = 68–72°, use 70°
        fov_h_rad = np.radians(70)

        # Estimate camera-to-far-wall distance from ceiling position
        # If ceiling appears at top 10% of frame → camera is far from wall (large room)
        # If ceiling appears at 30%+ of frame  → camera is close (small room)
        if ceiling_y is not None:
            ceil_frac = ceiling_y / h           # 0 = very top, 1 = bottom
            # Calibrated: ceil_frac ~0.10 → ~15ft, ~0.30 → ~8ft, ~0.50 → ~5ft
            assumed_dist_ft = max(5.0, 18.0 * (1.0 - ceil_frac) - 2.0)
        else:
            assumed_dist_ft = 10.0   # fallback

        # Room width from FOV
        room_width_ft = 2.0 * assumed_dist_ft * np.tan(fov_h_rad / 2.0)

        # Room depth = camera distance + estimated depth behind camera sight-line
        floor_visible_frac = max(0.1, (h - (ceiling_y or h * 0.15)) / h)
        room_depth_ft = assumed_dist_ft * (1.0 + floor_visible_frac * 0.5)

        geo_sqft = room_width_ft * room_depth_ft

        # ── 3. Sanity corrections ──────────────────────────────────────────────
        # Real ceiling fans = room is at least ~200 sqft per fan (Indian standard)
        fan_count = self._count_ceiling_fans()
        fan_minimum = fan_count * 200   # minimum floor area per fan
        geo_sqft  = max(geo_sqft, fan_minimum)

        geo_sqft = float(np.clip(geo_sqft, 200, 6000))
        logger.info(f"Geometric sqft estimate: {geo_sqft:.0f} "
                    f"(ceiling_y={ceiling_y}, dist={assumed_dist_ft:.1f}ft, "
                    f"W={room_width_ft:.1f}ft, D={room_depth_ft:.1f}ft, fans={fan_count})")
        return round(geo_sqft)

    def _count_ceiling_fans(self) -> int:
        """
        Detect ceiling fans in upper 35% of image.
        Filters out glare blobs by checking that the circle centre is NOT
        in an overexposed (blown highlight) region.
        Real ceiling fans are dark/grey against a bright ceiling.
        """
        h, w = self.h, self.w
        top_region = self.gray[:int(h * 0.35), :]
        blurred    = cv2.GaussianBlur(top_region, (9, 9), 2)
        circles    = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=80, param1=60, param2=28,
            minRadius=25, maxRadius=100
        )
        if circles is None:
            return 0

        # Filter: real fan centres should be dark-to-mid, not blown bright
        real_fans = 0
        lab_top = cv2.cvtColor(self.img[:int(h * 0.35), :], cv2.COLOR_BGR2LAB)
        for cx, cy, r in circles[0]:
            cx, cy = int(cx), int(cy)
            # Sample brightness at circle centre (5x5 patch)
            y1 = max(0, cy - 5); y2 = min(lab_top.shape[0], cy + 5)
            x1 = max(0, cx - 5); x2 = min(lab_top.shape[1], cx + 5)
            patch_L = lab_top[y1:y2, x1:x2, 0]
            if patch_L.size == 0:
                continue
            centre_brightness = float(np.mean(patch_L))
            # Glare blobs are very bright (>210), real fans are dark (<160)
            if centre_brightness < 165:
                real_fans += 1
                logger.info(f"Real fan at ({cx},{cy}) r={r:.0f} brightness={centre_brightness:.0f}")
            else:
                logger.info(f"Glare blob filtered at ({cx},{cy}) brightness={centre_brightness:.0f}")

        real_fans = min(real_fans, 4)
        logger.info(f"Ceiling fans after glare filter: {real_fans}")
        return real_fans

    # ── Context & Finish ──────────────────────────────────────────────────────

    def detect_finish_quality(self) -> str:
        hsv      = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        mean_sat = np.mean(hsv[:, :, 1])
        mean_val = np.mean(hsv[:, :, 2])
        lap_var  = cv2.Laplacian(self.gray, cv2.CV_64F).var()
        lab      = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
        overexposed_ratio = np.sum(lab[:, :, 0] > 230) / lab[:, :, 0].size

        if overexposed_ratio > 0.05:
            return "budget"
        if mean_sat > 75 and mean_val < 130:
            return "budget"
        elif lap_var < 80 and mean_val < 100:
            return "bare"
        elif lap_var > 400 and mean_sat < 50 and mean_val > 150:
            return "premium"
        elif mean_val > 130 and mean_sat < 65:
            return "standard"
        return "budget"

    def detect_room_context(self) -> str:
        h, w   = self.h, self.w
        ratio  = w / h
        bright = np.mean(self.gray)
        lab    = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
        overexposed_ratio = np.sum(lab[:, :, 0] > 235) / lab[:, :, 0].size

        if overexposed_ratio > 0.04:
            return "overexposed"
        elif bright > 155 and ratio > 1.3:
            return "interior_bright"
        elif bright < 70:
            return "low_light"
        elif ratio > 1.6:
            return "wide_angle"
        elif ratio < 0.9:
            return "portrait"
        return "standard"

    # ── Main Extract ───────────────────────────────────────────────────────────

    def extract(self) -> dict:
        finish   = self.detect_finish_quality()
        geo_sqft = self.estimate_room_sqft()

        f = {
            "brightness_score":       self.brightness_score(),
            "edge_complexity_score":  self.edge_complexity_score(),
            "color_quality_score":    self.color_quality_score(),
            "sharpness_score":        self.sharpness_score(),
            "texture_richness_score": self.texture_richness_score(),
            "space_openness_score":   self.space_openness_score(),
            "room_context":           self.detect_room_context(),
            "finish_quality":         finish,
            "geometric_sqft":         geo_sqft,   # NEW: perspective-based sq.ft
        }
        logger.info(f"CV features: { {k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()} }")
        return f


def analyze_image(image_path: str) -> dict:
    return HouseImageAnalyzer(image_path).extract()