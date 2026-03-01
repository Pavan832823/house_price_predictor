"""
utils/price_engine.py
─────────────────────────────────────────────────────────────────
Formats prices and computes India market estimates.

India market rates — REAL DATA 2025-26:
  Sources: JLL Q1 2025, Knight Frank H1 2025, 99acres, NoBroker, Magicbricks

  Tier 1 (Mumbai, Delhi, Bengaluru):
    Mumbai:    ₹15,000–28,000/sqft (avg mid-segment ₹20,000)
    Delhi NCR: ₹18,000/sqft
    Bengaluru: ₹6,500–13,000/sqft (avg ₹9,500)
    → Tier 1 base: ₹18,000/sqft

  Tier 2 (Hyderabad, Chennai, Pune):
    Hyderabad: ₹7,000–10,000/sqft residential, HITEC City office ₹72/sqft/mo
    Chennai:   ₹6,500–9,000/sqft
    Pune:      ₹7,000–9,500/sqft
    → Tier 2 base: ₹8,500/sqft

  Tier 3 (Other cities — Jaipur, Lucknow, Coimbatore etc):
    ₹4,000–6,000/sqft → Tier 3 base: ₹4,500/sqft

  Finish quality multiplier applied on top.
"""

import logging
from config.settings import Config

logger = logging.getLogger(__name__)


# CV room context → India price context bonus/penalty
CONTEXT_BONUS = {
    "interior_bright": 1.10,
    "wide_angle":      1.05,
    "standard":        1.00,
    "portrait":        0.90,
    "low_light":       0.80,
    "overexposed":     0.65,
}

# House type → India multiplier (relative to tier base)
TYPE_INDIA_MULT = {
    "luxury_villa":  2.50,
    "modern_house":  1.10,
    "apartment":     1.00,
    "townhouse":     0.90,
    "cottage":       0.65,
    "old_house":     0.55,
    "commercial":    1.30,
    "unknown":       0.80,
}

# Finish quality → India price multiplier
# Budget/bare interiors dramatically reduce market value
FINISH_INDIA_MULT = {
    "premium":  1.30,
    "standard": 1.00,
    "budget":   0.50,
    "bare":     0.28,
}


def compute_cv_multiplier(cv_features: dict) -> float:
    """6-feature weighted quality multiplier with finish penalty."""
    b  = cv_features.get("brightness_score", 0.5)
    e  = cv_features.get("edge_complexity_score", 0.5)
    c  = cv_features.get("color_quality_score", 0.5)
    sh = cv_features.get("sharpness_score", 0.5)
    t  = cv_features.get("texture_richness_score", 0.5)
    s  = cv_features.get("space_openness_score", 0.5)
    finish = cv_features.get("finish_quality", "standard")

    norm = (b*0.18 + e*0.20 + c*0.22 + sh*0.16 + t*0.14 + s*0.10)
    finish_m = {"premium": 1.00, "standard": 0.78, "budget": 0.50, "bare": 0.30}.get(finish, 0.70)
    raw_mult = 0.70 + norm * 0.85
    return float(max(0.20, raw_mult * finish_m))


def format_usd(amount: float) -> str:
    return f"${amount:,.0f}"


def format_inr(amount: float) -> dict:
    return {
        "raw":    round(amount, 2),
        "str":    f"₹{amount:,.0f}",
        "lakhs":  f"₹{amount/1e5:.2f} L",
        "crores": f"₹{amount/1e7:.3f} Cr" if amount >= 1e7 else None,
    }


def _india_sqft_rate(tier: int, house_type: str) -> float:
    """
    Return real-market ₹/sqft for a given tier and house type.
    Uses type-specific rates from settings if available,
    falls back to generic tier rate.
    """
    type_map = {
        1: Config.INDIA_SQFT_BY_TYPE_TIER1,
        2: Config.INDIA_SQFT_BY_TYPE_TIER2,
        3: Config.INDIA_SQFT_BY_TYPE_TIER3,
    }
    rates = type_map.get(tier, Config.INDIA_SQFT_BY_TYPE_TIER2)
    generic = {
        1: Config.INR_PER_SQFT_TIER1,
        2: Config.INR_PER_SQFT_TIER2,
        3: Config.INR_PER_SQFT_TIER3,
    }.get(tier, Config.INR_PER_SQFT_TIER2)
    return rates.get(house_type, generic)


def build_price_result(
    model_result: dict,
    cv_features:  dict,
    house_type:   str,
    sq_ft:        float | None,
    inr_rate:     float,
) -> dict:
    """
    Final price computation combining model + CV + real India market estimates.
    """
    price_usd  = model_result["price_usd"]
    low_usd    = model_result["price_low_usd"]
    high_usd   = model_result["price_high_usd"]

    cv_mult    = compute_cv_multiplier(cv_features)
    ctx_bonus  = CONTEXT_BONUS.get(cv_features.get("room_context", "standard"), 1.0)
    finish     = cv_features.get("finish_quality", "standard")
    finish_m   = FINISH_INDIA_MULT.get(finish, 1.0)

    final_usd  = price_usd  * cv_mult * ctx_bonus
    final_low  = low_usd    * cv_mult * ctx_bonus
    final_high = high_usd   * cv_mult * ctx_bonus

    # Clamp USD
    final_usd  = max(Config.MIN_PRICE_USD, min(final_usd,  Config.MAX_PRICE_USD))
    final_low  = max(Config.MIN_PRICE_USD, min(final_low,  Config.MAX_PRICE_USD))
    final_high = max(Config.MIN_PRICE_USD, min(final_high, Config.MAX_PRICE_USD))

    # USD → INR conversion
    inr_main = format_inr(final_usd  * inr_rate)
    inr_low  = format_inr(final_low  * inr_rate)
    inr_high = format_inr(final_high * inr_rate)

    # ── India direct market estimate (real ₹/sqft data) ───────────────────────
    used_sqft    = sq_ft if sq_ft else _default_sqft(house_type, cv_features)
    geo_sqft     = cv_features.get("geometric_sqft") if cv_features else None
    india_type_m = TYPE_INDIA_MULT.get(house_type, 0.80)

    # Use type-specific real market rates per tier
    rate_t1 = _india_sqft_rate(1, house_type)
    rate_t2 = _india_sqft_rate(2, house_type)
    rate_t3 = _india_sqft_rate(3, house_type)

    # Apply finish quality and CV multiplier on top of real market rates
    tier1 = used_sqft * rate_t1 * finish_m * ctx_bonus
    tier2 = used_sqft * rate_t2 * finish_m * ctx_bonus
    tier3 = used_sqft * rate_t3 * finish_m * ctx_bonus

    return {
        "usd": {
            "main":  format_usd(final_usd),
            "low":   format_usd(final_low),
            "high":  format_usd(final_high),
            "raw":   round(final_usd, 2),
        },
        "inr": {
            "main":   inr_main["str"],
            "lakhs":  inr_main["lakhs"],
            "crores": inr_main["crores"],
            "low":    inr_low["lakhs"],
            "high":   inr_high["lakhs"],
            "raw":    inr_main["raw"],
        },
        "india_market": {
            "tier1": format_inr(tier1),
            "tier2": format_inr(tier2),
            "tier3": format_inr(tier3),
            "sq_ft_used":      round(used_sqft),
            "sq_ft_estimated": sq_ft is None,
            "sq_ft_geometric": round(geo_sqft) if geo_sqft else None,
        },
        "meta": {
            "cv_multiplier":  round(cv_mult, 4),
            "ctx_bonus":      round(ctx_bonus, 4),
            "room_context":   cv_features.get("room_context", "standard"),
            "finish_quality": finish,
            "grade":          model_result.get("grade", "C"),
            "quality_score":  model_result.get("quality_score", 50),
            "confidence":     model_result.get("confidence", 70),
            "exchange_rate":  round(inr_rate, 2),
        },
        "cv_scores": {
            "brightness":   round(cv_features.get("brightness_score", 0), 4),
            "edge_detail":  round(cv_features.get("edge_complexity_score", 0), 4),
            "color":        round(cv_features.get("color_quality_score", 0), 4),
            "sharpness":    round(cv_features.get("sharpness_score", 0), 4),
            "texture":      round(cv_features.get("texture_richness_score", 0), 4),
            "spaciousness": round(cv_features.get("space_openness_score", 0), 4),
        },
    }


def _default_sqft(house_type: str, cv_features: dict = None) -> float:
    """
    Room sq.ft estimation — priority order:
      1. geometric_sqft from perspective-geometry analysis (most accurate)
      2. House-type base adjusted by visual signals (fallback)
      3. Flat house-type default (last resort)
    """
    # ── Type base sizes (Indian residential/commercial context) ───────────────
    base = {
        "luxury_villa": 4500, "modern_house": 1800,
        "apartment":     850, "townhouse":    1400,
        "cottage":       900, "old_house":    1200,
        "commercial":   2500, "unknown":       800,
    }.get(house_type, 800)

    if not cv_features:
        return base

    # ── Priority 1: Use geometric (perspective-based) estimate if available ───
    geo_sqft = cv_features.get("geometric_sqft")
    if geo_sqft and geo_sqft > 0:
        # Use realistic MEDIAN sizes (not large theoretical maxes) as the type prior
        # so commercial (real median ~700 sqft for Indian small offices) doesn't bloat result
        realistic_median = {
            "luxury_villa": 3000, "modern_house": 1400,
            "apartment":     750, "townhouse":    1100,
            "cottage":       700, "old_house":     900,
            "commercial":    700, "unknown":       600,
        }.get(house_type, 600)
        # Geo dominates strongly (90%) — type median is just a small anchor
        blended = geo_sqft * 0.90 + realistic_median * 0.10
        blended = max(200, min(blended, 6000))
        logger.info(f"sq.ft: geo={geo_sqft}, median={realistic_median}, blended={blended:.0f}")
        return round(blended)

    # ── Priority 2: Visual signal adjustment ─────────────────────────────────
    space   = cv_features.get("space_openness_score", 0.5)
    edge    = cv_features.get("edge_complexity_score", 0.5)
    context = cv_features.get("room_context", "standard")
    finish  = cv_features.get("finish_quality", "standard")

    space_factor = 0.70 + space * 0.65
    edge_factor  = 0.90 + edge  * 0.22

    context_mult = {
        "wide_angle":      1.15,
        "interior_bright": 1.05,
        "standard":        1.00,
        "portrait":        0.85,
        "low_light":       0.80,
        "overexposed":     0.75,
    }.get(context, 1.0)

    finish_size_mult = {
        "premium":  1.10,
        "standard": 1.00,
        "budget":   0.75,
        "bare":     0.55,
    }.get(finish, 0.80)

    estimated = base * space_factor * edge_factor * context_mult * finish_size_mult
    return round(max(250, min(estimated, 7000)))