"""utils/currency_converter.py"""
import requests, logging, time
from config.settings import Config

logger = logging.getLogger(__name__)
_cache = {"rate": None, "ts": 0}

def get_usd_to_inr() -> float:
    if _cache["rate"] and (time.time() - _cache["ts"]) < 3600:
        return _cache["rate"]
    try:
        r = requests.get(Config.EXCHANGE_API_URL, timeout=5)
        rate = r.json()["rates"]["INR"]
        _cache.update({"rate": rate, "ts": time.time()})
        logger.info(f"Live USD→INR: {rate}")
        return rate
    except Exception as e:
        logger.warning(f"Exchange API failed: {e}. Using fallback.")
        return Config.USD_TO_INR_FALLBACK
