"""Windows are deterministic, so build each one once instead of once per epoch."""
from functools import wraps


def cached_item(getitem):
    @wraps(getitem)
    def wrapper(self, idx):
        cache = self.__dict__.setdefault('_items', {})
        if idx not in cache:
            cache[idx] = getitem(self, idx)
        return cache[idx]
    return wrapper
