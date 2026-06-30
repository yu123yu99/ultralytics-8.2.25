from yolov8.utils.common.cache_manager import CacheFactory


class _DisabledCacheConfig:
    def get(self, key: str, default=None):
        if key in {"vlm.enable_cache", "prediction.enable_cache", "inference.enable_cache"}:
            return False
        return default


def test_disabled_cache_clear_is_explicit_noop() -> None:
    cache = CacheFactory(_DisabledCacheConfig()).create_prediction_cache()

    assert cache.clear() is None
    assert cache.get_stats() == {"backend": "null", "enabled": False}
