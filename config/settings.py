"""config/settings.py"""
import os
from dotenv import load_dotenv
load_dotenv()

class Config:
    SECRET_KEY           = os.getenv("SECRET_KEY", "housevision-prod-2024")
    DEBUG                = os.getenv("DEBUG", "false").lower() == "true"
    MAX_CONTENT_LENGTH   = 16 * 1024 * 1024
    BASE_DIR             = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    UPLOAD_FOLDER        = os.path.join(BASE_DIR, "static", "uploads")
    ALLOWED_EXTENSIONS   = {"png", "jpg", "jpeg", "webp"}

    # Currency
    USD_TO_INR_FALLBACK  = 86.5   # Updated: USD/INR as of March 2026
    EXCHANGE_API_URL     = "https://api.exchangerate-api.com/v4/latest/USD"

    # Price bounds (INR)
    MIN_PRICE_USD        = 5_000
    MAX_PRICE_USD        = 50_000_000

    # ── India ₹ per sq.ft — REAL MARKET RATES 2025-26 ────────────────────────
    # Sources: JLL Q1 2025, Knight Frank H1 2025, 99acres, NoBroker, Magicbricks
    #
    # Tier 1 — Mumbai (₹15,000–28,000), Delhi NCR (₹18,000), Bengaluru (₹6,500–13,000)
    #   Weighted average across mid & premium segments → ₹18,000/sqft
    INR_PER_SQFT_TIER1   = 18_000

    # Tier 2 — Hyderabad (₹7,000–10,000 avg ₹8,500), Chennai, Pune
    #   Hyderabad HITEC City Grade-A office ₹72/sqft/mo; residential avg ₹7,000–10,000
    INR_PER_SQFT_TIER2   = 8_500

    # Tier 3 — Other cities (Jaipur, Lucknow, Coimbatore: ₹4,000–6,000/sqft)
    INR_PER_SQFT_TIER3   = 4_500

    # ── House type → base USD per sqft (US market reference) ─────────────────
    HOUSE_TYPE_USD_SQFT = {
        "luxury_villa":  450,
        "modern_house":  280,
        "apartment":     220,
        "townhouse":     200,
        "cottage":       180,
        "old_house":     140,
        "commercial":    300,
        "unknown":       180,
    }

    # ── India house-type specific ₹/sqft overrides ───────────────────────────
    # These replace the generic tier rates for specific property types.
    # Based on 2025 Indian market data per property category.
    #
    # Residential (sale price ₹/sqft):
    #   Luxury villa:     Mumbai ₹50,000+, Hyd ₹15,000–25,000 → mid ₹25,000
    #   Modern apartment: Mumbai ₹20,000, Hyd ₹8,500, Bengaluru ₹9,000 → mid ₹12,000
    #   Old/budget house: ₹5,000–8,000 → ₹6,000
    # Commercial (₹/sqft rent per month × 120 months capitalisation):
    #   Office Hyderabad: ₹55–120/sqft/mo, avg ₹72 → sale ≈ ₹8,000–12,000
    INDIA_SQFT_BY_TYPE_TIER1 = {
        "luxury_villa":  45_000,
        "modern_house":  20_000,
        "apartment":     18_000,
        "townhouse":     15_000,
        "cottage":       10_000,
        "old_house":      8_000,
        "commercial":    22_000,
        "unknown":       12_000,
    }
    INDIA_SQFT_BY_TYPE_TIER2 = {
        "luxury_villa":  18_000,
        "modern_house":   9_000,
        "apartment":      8_500,
        "townhouse":      7_500,
        "cottage":        5_500,
        "old_house":      4_500,
        "commercial":    10_000,
        "unknown":        6_000,
    }
    INDIA_SQFT_BY_TYPE_TIER3 = {
        "luxury_villa":   9_000,
        "modern_house":   5_000,
        "apartment":      4_500,
        "townhouse":      4_000,
        "cottage":        3_200,
        "old_house":      2_800,
        "commercial":     5_500,
        "unknown":        3_500,
    }