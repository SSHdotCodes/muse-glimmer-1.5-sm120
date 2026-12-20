"""SM120 batch-size adaptive DFlash-2 target verify width helper."""
from __future__ import annotations
import os

_CACHE = None

def _parse_map():
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    raw = os.environ.get("SGLANG_SM120_ADAPTIVE_DFLASH_MAP", "2:16,16:8,64:4")
    items = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        items.append((int(k), int(v)))
    items.sort(key=lambda x: x[0])
    _CACHE = items
    return _CACHE

def adaptive_dflash_enabled() -> bool:
    return os.environ.get("SGLANG_SM120_ADAPTIVE_DFLASH") == "1"

def adaptive_verify_width(bs: int, max_width: int) -> int:
    if not adaptive_dflash_enabled():
        return max_width
    for thresh, width in _parse_map():
        if bs <= thresh:
            return min(width, max_width)
    return min(_parse_map()[-1][1], max_width)
