import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np


def tier_key(**fields: object) -> str:
    """Stable hash of the keyword fields that invalidate a cache tier.

    Pass exactly the config fields a tier depends on (e.g. MeshConfig's fields for
    Tier A); any change to any field value changes the key. Shared across tiers, so
    this stays generic rather than mesh-specific.
    """
    canonical = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_or_build(
    key: str,
    cache_dir: Path | str,
    builder: Callable[[], dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Load `{cache_dir}/{key}.npz` if present, else call `builder()` and persist its
    result there before returning it.

    `builder` must return a flat dict of numpy arrays (np.savez's contract) — any
    non-array tier state (e.g. a scipy.spatial.Delaunay) must be reconstructed by the
    caller from the cached arrays rather than stored here.
    """
    cache_path = Path(cache_dir) / f"{key}.npz"
    if cache_path.exists():
        with np.load(cache_path) as data:
            return {name: data[name] for name in data.files}

    result = builder()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    return result
