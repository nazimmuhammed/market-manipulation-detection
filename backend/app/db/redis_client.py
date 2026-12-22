"""
Redis cache client with automatic in-memory fallback.
Caches news headlines and FinBERT sentiment scores. If Redis is not running
(or the redis package is missing), it falls back to a normal dictionary.
"""
import json
from app.core.config import REDIS_URL

_client = None
_disabled = False
_memory = {}


def _get_client():
    global _client, _disabled
    if _disabled:
        return None
    if _client is None:
        try:
            import redis
            _client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=0.5, socket_timeout=0.5)
            _client.ping()
            print("[redis] connected - caching enabled")
        except Exception as e:
            print(f"[redis] unavailable ({e}) - using in-memory cache instead")
            _client = None
            _disabled = True
    return _client


def cache_set(key, value, ttl_seconds=60):
    _memory[key] = value
    client = _get_client()
    if client is not None:
        try:
            client.set(key, json.dumps(value), ex=ttl_seconds)
        except Exception as e:
            print(f"[redis] set failed for {key}: {e}")


def cache_get(key):
    client = _get_client()
    if client is not None:
        try:
            raw = client.get(key)
            if raw is not None:
                return json.loads(raw)
        except Exception as e:
            print(f"[redis] get failed for {key}: {e}")
    return _memory.get(key)


def is_enabled():
    return _get_client() is not None