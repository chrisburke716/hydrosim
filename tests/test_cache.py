from pathlib import Path

import numpy as np

from hydrosim import cache


def test_tier_key_deterministic_and_sensitive_to_fields():
    key_a = cache.tier_key(mesh_seed=0, r=50.0, R=1000.0)
    key_b = cache.tier_key(mesh_seed=0, r=50.0, R=1000.0)
    key_c = cache.tier_key(mesh_seed=1, r=50.0, R=1000.0)

    assert key_a == key_b
    assert key_a != key_c


def test_load_or_build_round_trip_and_skips_rebuild(tmp_path: Path):
    calls = {"n": 0}

    def builder() -> dict[str, np.ndarray]:
        calls["n"] += 1
        return {"x": np.array([1.0, 2.0, 3.0])}

    first = cache.load_or_build("k", tmp_path, builder)
    second = cache.load_or_build("k", tmp_path, builder)

    assert calls["n"] == 1
    assert np.array_equal(first["x"], second["x"])
