# import os
# import redis
# import json

# REDIS_HOST = os.getenv("REDIS_HOST", "redis")
# REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

# try:
#     redis_client = redis.Redis(
#         host=REDIS_HOST,
#         port=REDIS_PORT,
#         decode_responses=True
#     )
#     redis_client.ping()
#     print("✅ Redis connected")
# except Exception as e:
#     print("⚠ Redis not available:", e)
#     redis_client = None


# def get_cache(key: str):
#     if redis_client is None:
#         return None

#     data = redis_client.get(key)
#     if data:
#         return json.loads(data)
#     return None


# def set_cache(key: str, value: dict, expire: int = 3600):
#     if redis_client is None:
#         return

#     redis_client.setex(key, expire, json.dumps(value))





import redis
import json
import os
import logging

logger = logging.getLogger(__name__)

# Connect to your Docker Redis container
REDIS_HOST = os.getenv("REDIS_HOST", "ruleexplain-redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

try:
    redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    redis_client.ping()
    print("✅ Connected to Redis Cache successfully!")
except Exception as e:
    redis_client = None
    print(f"⚠ Could not connect to Redis. Caching disabled. Error: {e}")

def get_cached_response(query: str):
    """Check if we already answered this exact question recently."""
    if not redis_client:
        return None
    
    import re as _re
    # Normalize: lowercase, collapse spaces, strip punctuation for consistent cache hits
    normalized_key = _re.sub(r'[^\w\s]', '', query.strip().lower())
    normalized_key = _re.sub(r'\s+', ' ', normalized_key).strip()
    cache_key = f"explain_cache:{normalized_key}"
    try:
        cached_data = redis_client.get(cache_key)
        if cached_data:
            print("⚡ CACHE HIT: Returning lightning fast answer from Redis!")
            return json.loads(cached_data)
    except Exception as e:
        print(f"Redis GET error: {e}")
    
    return None

def set_cached_response(query: str, response_dict: dict, expire_time: int = 3600):
    """Save the slow AI answer into Redis for 1 hour."""
    if not redis_client:
        return
        
    # 👇 THE FIX: Never cache errors or empty explanations
    explanation = response_dict.get("explanation", "").lower()
    if "error" in explanation or "failed" in explanation or not explanation:
        print("🚫 AI Explanation failed. Refusing to save bad answer to Redis cache.")
        return

    import re as _re
    # Normalize: lowercase, collapse spaces, strip punctuation for consistent cache hits
    normalized_key = _re.sub(r'[^\w\s]', '', query.strip().lower())
    normalized_key = _re.sub(r'\s+', ' ', normalized_key).strip()
    cache_key = f"explain_cache:{normalized_key}"
    try:
        redis_client.setex(cache_key, expire_time, json.dumps(response_dict))
        print("💾 Saved new, successful AI answer to Redis cache.")
    except Exception as e:
        print(f"Redis SET error: {e}")