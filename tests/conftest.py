"""Shared mesh fixtures for the Tier B/C/D tests.

Session-scoped so each mesh is built once per test run (the r = 15 m one takes ~7 s
cold). Each is built inside its own temp CWD: the mesh cache is CWD-relative, and
session/module fixtures run before any function-scoped chdir, so without this they
would read (and could be stale in) the repo's cache/. test_mesh.py keeps its own
`mesh` fixture, which overrides this one there.
"""
import os

import pytest

from hydrosim.config import MeshConfig
from hydrosim.mesh.state import MeshState, build_mesh

# Test files that use these fixtures restate R as their own MESH_R constant.
TEST_MESH_R = 1000.0


def _build_in_tmp(tmp_path_factory: pytest.TempPathFactory, name: str, r: float) -> MeshState:
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp(name))
    try:
        return build_mesh(MeshConfig(mesh_seed=0, r=r, R=TEST_MESH_R))
    finally:
        os.chdir(previous)


@pytest.fixture(scope="session")
def mesh(tmp_path_factory: pytest.TempPathFactory) -> MeshState:
    """R = 1000 m, r = 50 m (~870 points): the default small test mesh."""
    return _build_in_tmp(tmp_path_factory, "mesh_cache", 50.0)


@pytest.fixture(scope="session")
def fine_mesh(tmp_path_factory: pytest.TempPathFactory) -> MeshState:
    """R = 1000 m, r = 15 m (~9k points): resolves cone_pit's sub-sea disc (radius
    ~0.04 R = 40 m) as 15-18 vertices, where the r = 50 m mesh gives only 1-3."""
    return _build_in_tmp(tmp_path_factory, "fine_mesh_cache", 15.0)
