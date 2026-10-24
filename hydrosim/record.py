"""Run recording and replay (docs/HYDROSIM_DECISIONS.md #7).

One directory per run, ./<root>/<run_key>/ (CWD-relative, like the tier caches):

    meta.json    run and partition keys, every config (asdict), rain class, frame
                 interval, n_active, scalar column names, git commit + dirty flag.
    static.npz   z (N), active_idx, dirichlet, sea_level -- stored once per run.
    frames.f32   raw float32 rows of h[active_idx], one per frame, appended.
    scalars.f64  raw float64 rows of SCALARS, one per frame, appended.
    head.npz     float64 Checkpoint of the last complete frame, replaced atomically.

Frames are append-only raw rows rather than an .npy (whose header fixes the shape),
so an open-ended run grows without reallocation and a reader maps however many
complete rows exist. Every frame is a valid (float32) restart point; the float64
head is what makes resuming bit-identical to an uninterrupted run. Write order per
frame is frames, scalars, head: after a crash the head names the last frame known
complete, and reopening truncates both row files back to it.

One writer per run: open_run takes an exclusive flock on <run_dir>/lock, held by the
Recorder until close() (released by the OS if the process dies), so a second writer
-- e.g. hydro_run.py and a live view_run.py on the same parameters -- fails fast
instead of interleaving frames. Readers (Recording) don't lock.

Durability is against the process dying (files are flushed, not fsynced); a power
loss can still lose or tear the tail, which reopening then detects as short rows.
"""
import dataclasses
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from hydrosim import cache
from hydrosim.config import HydroConfig, RecordConfig
from hydrosim.hydro.partition import PartitionState
from hydrosim.hydro.rain import Rain
from hydrosim.hydro.stepper import (
    _STEPPER_CODE_VERSION,
    Checkpoint,
    Frame,
    Problem,
    RunResult,
    Simulation,
)
from hydrosim.mesh.state import MeshState
from hydrosim.terrain.state import TerrainState

# Per-frame sidecar columns (Frame field names), in on-disk order.
SCALARS = (
    "t", "storage", "cum_in", "cum_out", "n_steps", "dt_bound_min",
    "adv_bound_min", "max_dt", "max_limited", "max_dhdt", "dq_rel",
    "dq_rel_window",
)
_INT_SCALARS = ("n_steps", "max_limited")  # stored as float64, exact below 2^53


def run_key(
    partition: PartitionState, hydro: HydroConfig, rain: Rain, frame_interval: float
) -> str:
    """Hash of the whole parameter set (#7): the inherited Tier C key (so mesh,
    terrain and partition), every HydroConfig field (rain rate and ramp included),
    the rain class, the frame interval and _STEPPER_CODE_VERSION. Not t_end: a run
    is open-ended and is extended in place."""
    return cache.tier_key(
        partition_key=partition.key,
        stepper_code_version=_STEPPER_CODE_VERSION,
        rain=type(rain).__name__,
        frame_interval=float(frame_interval),  # 600 and 600.0 must key the same run
        **dataclasses.asdict(hydro),
    )


def git_version() -> dict:
    """{"commit": sha or None, "dirty": bool or None} of the checkout holding this
    package; None fields if git or the repo isn't available."""
    repo = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def _rows(path: Path, row_bytes: int) -> int:
    return path.stat().st_size // row_bytes if path.exists() else 0


class Recorder:
    """Appends frames to one run directory. Use open_run() rather than constructing
    directly; close() (or use as a context manager) when done."""

    def __init__(
        self, run_dir: Path, n_active: int, active_idx: np.ndarray, next_k: int, lock
    ) -> None:
        self.run_dir = Path(run_dir)
        self._lock = lock  # open file holding the run's exclusive flock
        self.next_k = next_k  # frame index the next append must carry (= rows on disk)
        self.n_active, self.active_idx = n_active, active_idx
        self._frames = open(self.run_dir / "frames.f32", "ab")
        self._scalars = open(self.run_dir / "scalars.f64", "ab")

    def append(self, frame: Frame, checkpoint: Checkpoint) -> None:
        """Write one frame's h and scalars, then replace the head checkpoint (which
        must be the Simulation state at this same frame)."""
        if checkpoint.k != frame.k:
            raise ValueError(f"checkpoint is frame {checkpoint.k}, frame is {frame.k}")
        if frame.k != self.next_k:
            raise ValueError(f"expected frame {self.next_k}, got {frame.k}")
        self._frames.write(frame.h[self.active_idx].astype(np.float32).tobytes())
        self._frames.flush()
        row = np.array([getattr(frame, name) for name in SCALARS], dtype=np.float64)
        self._scalars.write(row.tobytes())
        self._scalars.flush()
        tmp = self.run_dir / "head.tmp.npz"
        np.savez(tmp, **dataclasses.asdict(checkpoint))
        os.replace(tmp, self.run_dir / "head.npz")  # atomic: never a half-written head
        self.next_k += 1

    def close(self) -> None:
        """Close the row files (appends after this fail) and release the lock."""
        self._frames.close()
        self._scalars.close()
        self._lock.close()

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _load_head(path: Path) -> Checkpoint:
    with np.load(path) as data:
        return Checkpoint(
            k=int(data["k"]),
            h=data["h"],
            total_in=float(data["total_in"]),
            total_out=float(data["total_out"]),
            steps=int(data["steps"]),
            q_hist=data["q_hist"],
        )


def open_run(
    mesh: MeshState,
    terrain: TerrainState,
    partition: PartitionState,
    hydro: HydroConfig,
    rain: Rain,
    record: RecordConfig,
) -> tuple[Simulation, Recorder]:
    """Start or resume the run keyed by run_key(...) under record.root.

    New key: creates the directory, writes meta/static and frame 0 (dry start).
    Existing key: validates meta, truncates frames/scalars to the head checkpoint's
    frame count (dropping any torn tail) and returns a Simulation resumed from it,
    so the caller just keeps calling sim.advance() + recorder.append(...).
    """
    problem = Problem.from_tiers(mesh, terrain, partition)
    key = run_key(partition, hydro, rain, record.frame_interval_s)
    run_dir = Path(record.root) / key
    n_active = len(problem.active_idx)
    head_path = run_dir / "head.npz"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir / "lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"{run_dir} is already being written by another process") from None
    try:
        return _open_locked(problem, mesh, terrain, partition, hydro, rain, record, key, lock)
    except BaseException:
        lock.close()
        raise


def _open_locked(problem, mesh, terrain, partition, hydro, rain, record, key, lock):
    """open_run's body, with the run's lock held."""
    run_dir = Path(record.root) / key
    n_active = len(problem.active_idx)
    head_path = run_dir / "head.npz"
    if head_path.exists():
        meta = json.loads((run_dir / "meta.json").read_text())
        if meta["run_key"] != key or meta["n_active"] != n_active:
            raise ValueError(f"{run_dir}: meta does not match this run (key or n_active)")
        start = _load_head(head_path)
        n_rows = start.k + 1
        for name, row_bytes in (("frames.f32", 4 * n_active), ("scalars.f64", 8 * len(SCALARS))):
            path = run_dir / name
            if _rows(path, row_bytes) < n_rows:
                raise ValueError(f"{path}: fewer rows than the head checkpoint (frame {start.k})")
            os.truncate(path, n_rows * row_bytes)
        sim = Simulation(problem, hydro, rain, record.frame_interval_s, start=start)
        return sim, Recorder(run_dir, n_active, problem.active_idx, n_rows, lock)

    # No head: a fresh run, or one that died before frame 0 completed -- start over.
    for name in ("frames.f32", "scalars.f64"):
        (run_dir / name).unlink(missing_ok=True)
    meta = {
        "run_key": key,
        "partition_key": partition.key,
        "configs": {
            "mesh": dataclasses.asdict(mesh.config),
            "terrain": dataclasses.asdict(terrain.config),
            "partition": dataclasses.asdict(partition.config),
            "hydro": dataclasses.asdict(hydro),
        },
        "rain": type(rain).__name__,
        "stepper_code_version": _STEPPER_CODE_VERSION,
        "frame_interval": record.frame_interval_s,
        "n_active": n_active,
        "scalars": list(SCALARS),
        "git": git_version(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    np.savez(
        run_dir / "static.npz",
        z=problem.z,
        active_idx=problem.active_idx,
        dirichlet=problem.dirichlet,
        sea_level=np.float64(problem.sea_level),
    )
    sim = Simulation(problem, hydro, rain, record.frame_interval_s)
    recorder = Recorder(run_dir, n_active, problem.active_idx, 0, lock)
    recorder.append(sim.initial_frame(), sim.checkpoint())
    return sim, recorder


class Recording:
    """Read-only view of a run directory, safe to hold while a Recorder appends.

    meta: parsed meta.json. z, active_idx, dirichlet, sea_level: from static.npz.
    h: (n_frames, n_active) float32 np.memmap over the complete rows on disk at the
        last refresh(). scalars: dict of SCALARS columns, (n_frames,) float64.
    """

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)
        self.meta = json.loads((self.run_dir / "meta.json").read_text())
        with np.load(self.run_dir / "static.npz") as data:
            self.z, self.active_idx = data["z"], data["active_idx"]
            self.dirichlet, self.sea_level = data["dirichlet"], float(data["sea_level"])
        self.n_active = int(self.meta["n_active"])
        self.columns = tuple(self.meta["scalars"])
        self.refresh()

    def refresh(self) -> int:
        """Re-map to include frames appended since the last call; returns n_frames.
        Counts only rows complete in *both* files, so a reader racing an append
        never sees a frame without its scalars (or vice versa)."""
        frames, scalars = self.run_dir / "frames.f32", self.run_dir / "scalars.f64"
        n = min(_rows(frames, 4 * self.n_active), _rows(scalars, 8 * len(self.columns)))
        if n == 0:
            self.h = np.empty((0, self.n_active), dtype=np.float32)
            table = np.empty((0, len(self.columns)))
        else:
            self.h = np.memmap(frames, dtype=np.float32, mode="r", shape=(n, self.n_active))
            table = np.array(
                np.memmap(scalars, dtype=np.float64, mode="r", shape=(n, len(self.columns)))
            )
        self.scalars = {name: table[:, i] for i, name in enumerate(self.columns)}
        return n

    @property
    def n_frames(self) -> int:
        """Complete frames visible as of the last refresh()."""
        return self.h.shape[0]

    @property
    def frame_interval(self) -> float:
        """Simulated time between frames (s)."""
        return float(self.meta["frame_interval"])

    def to_run_result(self) -> RunResult:
        """The recording as an in-memory RunResult (h loaded into RAM)."""
        cols = {
            name: self.scalars[name].astype(np.int64) if name in _INT_SCALARS else self.scalars[name]
            for name in self.columns
        }
        return RunResult(h=np.array(self.h), active_idx=self.active_idx, **cols)
