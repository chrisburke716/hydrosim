"""Contract tests for run recording (hydrosim.record): round trip, bit-identical
resume, torn-tail recovery, run-key coverage."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from hydrosim.config import HydroConfig, PartitionConfig, RecordConfig, TerrainConfig
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain
from hydrosim.hydro.stepper import Problem, run
from hydrosim.record import SCALARS, Recording, open_run, run_key
from hydrosim.terrain.state import build_terrain

HYDRO = HydroConfig(rain_mm_hr=50.0)
FRAME = 600.0


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Terrain cache and runs/ are CWD-relative; keep test writes out of the repo."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def tiers(mesh):
    terrain = build_terrain(mesh, TerrainConfig(generator="cone_pit"))
    return mesh, terrain, build_partition(mesh, terrain, PartitionConfig(sea_level=0.0))


def _rain() -> UniformRain:
    return UniformRain(HYDRO.rain_mm_hr, HYDRO.rain_ramp_s)


def _record(tiers, n_frames: int, root: str = "runs") -> Path:
    """Open (or resume) the run and append frames until it holds n_frames."""
    sim, rec = open_run(*tiers, HYDRO, _rain(), RecordConfig(frame_interval_s=FRAME, root=root))
    with rec:
        while sim.k < n_frames - 1:
            frame = sim.advance()
            rec.append(frame, sim.checkpoint())
    return rec.run_dir


def _files(run_dir: Path) -> dict:
    out = {name: (run_dir / name).read_bytes() for name in ("frames.f32", "scalars.f64")}
    with np.load(run_dir / "head.npz") as head:
        out.update({f"head.{k}": head[k] for k in head.files})
    return out


def test_round_trip_matches_in_memory_run(tiers):
    """A recording read back equals run() over the same frames, field for field,
    and a Recording opened mid-run sees new frames after refresh()."""
    run_dir = _record(tiers, 1)
    recording = Recording(run_dir)
    assert recording.n_frames == 1
    _record(tiers, 5)
    assert recording.refresh() == 5

    expected = run(Problem.from_tiers(*tiers), HYDRO, _rain(), 4 * FRAME, FRAME)
    got = recording.to_run_result()
    for field in dataclasses.fields(got):
        np.testing.assert_array_equal(getattr(got, field.name), getattr(expected, field.name))
    assert set(recording.scalars) == set(SCALARS)


def test_resume_is_bit_identical(tiers):
    """2 frames, close, reopen, extend to 9 == 9 frames straight (frames, scalars,
    and the float64 head). 9 > the 6-frame dq window, so the rolling discharge
    history crosses the resume."""
    _record(tiers, 2, root="split")
    split = _record(tiers, 9, root="split")
    straight = _record(tiers, 9, root="straight")
    assert np.isfinite(Recording(split).scalars["dq_rel_window"][-1])
    a, b = _files(split), _files(straight)
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=name)


def test_torn_tail_is_dropped_on_reopen(tiers):
    """A crash mid-append leaves partial/extra rows past the head; reopening truncates
    back to the head frame and the continued run matches an uninterrupted one."""
    torn = _record(tiers, 3, root="torn")
    with open(torn / "frames.f32", "ab") as f:
        f.write(b"\x00" * 4 * 7)  # a partial h row
    with open(torn / "scalars.f64", "ab") as f:
        f.write(b"\x00" * 8 * len(SCALARS))  # a whole stray scalars row
    assert Recording(torn).n_frames == 3  # partial rows never surface to readers
    _record(tiers, 5, root="torn")
    straight = _record(tiers, 5, root="straight")
    a, b = _files(torn), _files(straight)
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=name)


def test_reopen_rejects_mismatched_meta(tiers):
    run_dir = _record(tiers, 1)
    meta = json.loads((run_dir / "meta.json").read_text())
    meta["n_active"] += 1
    (run_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="meta"):
        _record(tiers, 2)


def test_meta_records_configs_and_version(tiers):
    meta = Recording(_record(tiers, 1)).meta
    assert meta["configs"]["hydro"] == dataclasses.asdict(HYDRO)
    assert set(meta["configs"]) == {"mesh", "terrain", "partition", "hydro"}
    assert meta["frame_interval"] == FRAME and meta["rain"] == "UniformRain"
    assert set(meta["git"]) == {"commit", "dirty"}


ALTERNATES = {
    "manning_n": 0.05, "K_max": 750.0, "floor_mode": "hard", "h_min": 2e-3,
    "rain_mm_hr": 1.0, "cfl": 1.0, "rain_ramp_s": 0.0, "prefill": True,
}


def test_run_key_covers_the_parameter_set(tiers, mesh):
    """Every HydroConfig field, the frame interval and the partition key change the
    key (a field missing from it would let a resume extend the wrong run)."""
    _, terrain, partition = tiers
    assert set(ALTERNATES) == {f.name for f in dataclasses.fields(HydroConfig)}
    base = run_key(partition, HYDRO, _rain(), FRAME)
    keys = {base}
    for name, value in ALTERNATES.items():
        keys.add(run_key(partition, dataclasses.replace(HYDRO, **{name: value}), _rain(), FRAME))
    keys.add(run_key(partition, HYDRO, _rain(), 2 * FRAME))
    other = build_partition(mesh, terrain, PartitionConfig(sea_level=-5.0))
    keys.add(run_key(other, HYDRO, _rain(), FRAME))
    assert len(keys) == len(ALTERNATES) + 3
    assert run_key(partition, HYDRO, _rain(), FRAME) == base  # deterministic


@pytest.mark.parametrize("interval", [0.0, -1.0, float("inf"), float("nan")])
def test_record_config_rejects_bad_interval(interval):
    with pytest.raises(ValueError):
        RecordConfig(frame_interval_s=interval)


def test_append_rejects_out_of_order_frame(tiers):
    """A frame that isn't the next row (e.g. a stale Simulation) must not be written."""
    sim, rec = open_run(*tiers, HYDRO, _rain(), RecordConfig(frame_interval_s=FRAME))
    with rec, pytest.raises(ValueError, match="expected frame 1"):
        rec.append(sim.initial_frame(), sim.checkpoint())


def test_second_writer_is_refused(tiers):
    """Two writers on one run would interleave frames; the lock refuses the second
    until the first closes."""
    config = RecordConfig(frame_interval_s=FRAME)
    _, first = open_run(*tiers, HYDRO, _rain(), config)
    with pytest.raises(RuntimeError, match="another process"):
        open_run(*tiers, HYDRO, _rain(), config)
    first.close()
    _, second = open_run(*tiers, HYDRO, _rain(), config)
    second.close()
