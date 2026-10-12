import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np


def tier_key(**fields: object) -> str:
    canonical = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_or_build(
    key: str,
    cache_dir: Path | str,
    builder: Callable[[], dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    cache_path = Path(cache_dir) / f"{key}.npz"
    if cache_path.exists():
        with np.load(cache_path) as data:
            return {name: data[name] for name in data.files}

    result = builder()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    return result
