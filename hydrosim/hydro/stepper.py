"""Tier D: explicit diffusive-wave finite-volume loop (docs/HYDROSIM_DECISIONS.md #2/#3).

    eta_i = z_i + h_i
    d eta_i / dt = (1/A_i) sum_j w_ij K_ij (eta_j - eta_i) + rain_i      (active i)

Forward Euler, one global dt per substep, substeps landing exactly on frame times.
The prognostic variable is depth h; eta = z + h is derived each substep and fluxes
use eta differences (the DECISIONS #2 "eta formulation"). Chosen over storing eta
(decided in build step 4): storing eta loses increments below ulp(eta) ~ 1e-13 m at
eta ~ 1 km, a mass error that *accumulates* with step count (~6e-12 relative per
hour measured), whereas storing h conserves mass to ~1e-14 per ~1k substeps
(still growing slowly with step count: ~2e-13 after ~9k) and only costs
flatness: z + h rounds to within ~1 ulp of a flat eta, so a lake at rest carries
spurious flux ~ w K ulp(eta) that is bounded, not accumulating. (A lake at
eta = 0 is still bit-exact: z + (-z) == 0.) Dirichlet (ocean) vertices keep
h = sea_level - z and eta pinned to exactly sea_level; they are never updated.

Assembly vs. evaluation (HYDROSIM_PLAN #4 seam): the CSR pattern, w and A come
from Tier A untouched, the active masks from Tier C; per step only the per-entry
coefficient w K alpha changes. Net inflow is summed per row from per-entry fluxes
w K alpha (eta_j - eta_i) rather than as the matvec C eta - rowsum(C) eta that
DECISIONS #3 sketches: the matvec form rounds sum(c eta) and sum(c) eta
differently and so is not exactly zero on a flat surface.
"""
from dataclasses import dataclass

import numpy as np

from hydrosim.config import HydroConfig
from hydrosim.hydro.conductance import edge_conductance
from hydrosim.hydro.partition import (
    PartitionState,
    active_edges,
    csr_rows,
    partition_key,
)
from hydrosim.hydro.rain import Rain
from hydrosim.mesh.state import MeshState
from hydrosim.terrain.state import TerrainState, terrain_key


@dataclass(frozen=True)
class Problem:
    """Everything the solver reads, assembled once per (mesh, terrain, partition).

    points: (N, 2) vertex positions (m), for Rain.prepare.
    z: (N,) bed elevation (m).
    A: (N,) Voronoi cell area (m^2); must be finite on active vertices (NaN is
        allowed on Dirichlet ones, which are never divided by).
    indptr, indices, w: Tier A CSR pattern and parallel edge weights.
    rows: (nnz,) row index of each CSR entry (np.repeat of indptr), so entry e is
        the directed pair (rows[e], indices[e]).
    dirichlet: (N,) bool; active_idx: ascending non-Dirichlet indices.
    edge_mask: (nnz,) Tier C active-edge mask.
    sea_level: eta pinned on Dirichlet vertices (m).
    """

    points: np.ndarray
    z: np.ndarray
    A: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    rows: np.ndarray
    w: np.ndarray
    dirichlet: np.ndarray
    active_idx: np.ndarray
    edge_mask: np.ndarray
    sea_level: float

    @classmethod
    def from_arrays(
        cls,
        points: np.ndarray,
        z: np.ndarray,
        A: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        w: np.ndarray,
        dirichlet: np.ndarray,
        sea_level: float,
    ) -> "Problem":
        """Build from raw arrays (used directly by hand-built test systems). The
        active set and edge mask are derived from `dirichlet` with the Tier C rule
        (partition.active_edges). Raises ValueError if A is not finite and positive
        on every active vertex (the solver divides by it)."""
        rows = csr_rows(indptr)
        active = ~dirichlet
        _check_active_areas(A, active)
        return cls(
            points=points,
            z=z,
            A=A,
            indptr=indptr,
            indices=indices,
            rows=rows,
            w=w,
            dirichlet=dirichlet,
            active_idx=np.flatnonzero(active),
            edge_mask=active_edges(dirichlet, rows, indices),
            sea_level=sea_level,
        )

    @classmethod
    def from_tiers(
        cls, mesh: MeshState, terrain: TerrainState, partition: PartitionState
    ) -> "Problem":
        """Assemble from the Tier A/B/C artifacts, reusing Tier C's masks as-is.
        Raises ValueError if the three weren't built on each other (equal-N
        mismatches would otherwise pair one terrain's z with another's ocean)."""
        if terrain.key != terrain_key(mesh, terrain.config):
            raise ValueError("terrain was not built on this mesh (terrain key mismatch)")
        if partition.key != partition_key(terrain, partition.config):
            raise ValueError("partition was not built on this terrain (key mismatch)")
        indptr, indices = mesh.csr_pattern
        _check_active_areas(mesh.A, ~partition.dirichlet)
        return cls(
            points=mesh.points,
            z=terrain.z,
            A=mesh.A,
            indptr=indptr,
            indices=indices,
            rows=csr_rows(indptr),
            w=mesh.w,
            dirichlet=partition.dirichlet,
            active_idx=partition.active_idx,
            edge_mask=partition.active_edge_mask,
            sea_level=partition.config.sea_level,
        )


def _check_active_areas(A: np.ndarray, active: np.ndarray) -> None:
    a = A[active]
    if not (np.all(np.isfinite(a)) and np.all(a > 0.0)):
        raise ValueError("A must be finite and > 0 on every active vertex")


@dataclass(frozen=True)
class StepFluxes:
    """Per-substep budget terms (m^3/s) for mass-balance bookkeeping.

    Q_in: rain onto active cells, sum A_i rain_i.
    Q_out: net flux into Dirichlet cells, summed from the edge fluxes themselves
        (not inferred from storage, so the mass check is independent).
    n_limited: active cells whose outflow the positivity limiter scaled (alpha < 1).
    """

    Q_in: float
    Q_out: float
    n_limited: int


@dataclass(frozen=True)
class RunResult:
    """In-memory frames of one run (the memmap recorder is build step 6).

    Per frame k (shape (n_frames,) unless noted), at t[k] = k * frame_interval:
    h: (n_frames, n_active) float32 depth on active vertices (DECISIONS #7).
    storage: sum A h over active vertices (m^3), float64 (from the float64 state,
        not the float32 frames).
    cum_in, cum_out: integral of Q_in / Q_out from 0 to t[k] (m^3).
    n_steps: cumulative substep count. Over the substeps that ended in this
        frame's interval (NaN for frame 0):
        dt_bound_min: min of the diffusive stability bound stable_dt (inf if nothing
            conducted). This, not the smallest dt taken, is the stiffness measure:
            each interval's last substep is shortened to land on the frame time.
        max_dt: largest dt actually taken (<= frame_interval by construction).
        max_limited: max n_limited.
    active_idx: full-mesh index of each column of h.
    """

    t: np.ndarray
    h: np.ndarray
    storage: np.ndarray
    cum_in: np.ndarray
    cum_out: np.ndarray
    n_steps: np.ndarray
    dt_bound_min: np.ndarray
    max_dt: np.ndarray
    max_limited: np.ndarray
    active_idx: np.ndarray


def initial_h(problem: Problem) -> np.ndarray:
    """Dry island, wet ring (DECISIONS #4): h = 0 on active vertices,
    sea_level - z (> 0) on Dirichlet ones."""
    return np.where(problem.dirichlet, problem.sea_level - problem.z, 0.0)


def free_surface(problem: Problem, h: np.ndarray) -> np.ndarray:
    """eta = z + h, with Dirichlet vertices pinned to exactly sea_level (z + h
    there could round off it)."""
    return np.where(problem.dirichlet, problem.sea_level, problem.z + h)


def stable_dt(problem: Problem, K_edge: np.ndarray, cfl: float) -> float:
    """Explicit diffusive bound cfl * min_i A_i / sum_j w_ij K_ij over active i
    (DECISIONS #3). Returns inf when no active cell conducts (e.g. all dry)."""
    row_sum = np.bincount(
        problem.rows, weights=problem.w * K_edge, minlength=len(problem.z)
    )[problem.active_idx]
    conducting = row_sum > 0.0
    if not conducting.any():
        return np.inf
    return cfl * float(np.min(problem.A[problem.active_idx][conducting] / row_sum[conducting]))


def step(
    problem: Problem,
    h: np.ndarray,
    eta: np.ndarray,
    K_edge: np.ndarray,
    rain_rate: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, StepFluxes]:
    """One forward-Euler substep of length dt (s). Returns (h_new, fluxes); does
    not modify `h`.

    eta: free_surface(problem, h), passed in because K_edge was computed from it.
    rain_rate: (n_active,) m/s. Positivity limiter (DECISIONS #2): each active cell's
    outflow O_i = sum_j w K max(eta_i - eta_j, 0) is scaled by
    alpha_i = min(1, h_i A_i / (dt O_i)), and every entry uses its *donor's* alpha,
    so (i, j) and (j, i) carry equal and opposite flux and mass is conserved to
    roundoff. Hence h_new >= 0 up to roundoff (not clamped: clamping would break
    exact conservation) -- *provided rain_rate >= 0*: rain is added after the
    limiter, so a future negative sink (DECISIONS #5 hook) must be folded into
    `available` or a dry cell goes negative.
    """
    rows, cols = problem.rows, problem.indices
    n = len(eta)
    act = problem.active_idx

    coeff = problem.w * K_edge                     # m^2/s per directed entry
    d_eta = eta[cols] - eta[rows]                  # > 0: flow from col into row
    raw = coeff * d_eta                            # m^3/s into row

    outflow = np.bincount(rows, weights=np.maximum(-raw, 0.0), minlength=n)
    alpha = np.ones(n)
    available = np.maximum(h[act], 0.0) * problem.A[act] / dt
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha[act] = np.where(
            outflow[act] > available, available / outflow[act], 1.0
        )

    donor = np.where(d_eta < 0.0, rows, cols)
    flux = raw * alpha[donor]
    net = np.bincount(rows, weights=flux, minlength=n)

    h_new = h.copy()
    h_new[act] += dt * (net[act] / problem.A[act] + rain_rate)

    fluxes = StepFluxes(
        Q_in=float(np.sum(problem.A[act] * rain_rate)),
        Q_out=float(np.sum(net[problem.dirichlet])),
        n_limited=int(np.count_nonzero(alpha[act] < 1.0)),
    )
    return h_new, fluxes


def storage(problem: Problem, h: np.ndarray) -> float:
    """Water volume on active cells, sum A_i h_i (m^3)."""
    act = problem.active_idx
    return float(np.sum(problem.A[act] * h[act]))


def run(
    problem: Problem,
    config: HydroConfig,
    rain: Rain,
    t_end: float,
    frame_interval: float,
    h0: np.ndarray | None = None,
) -> RunResult:
    """Integrate from t = 0 (dry start unless `h0`, shape (N,), given) to t_end (s), recording a
    frame every `frame_interval` (s) of simulated time.

    Substeps take dt = min(stable_dt, rain.dt_cap(t), time to next frame)
    (DECISIONS #3), recomputed every substep from the current gated K; rain.dt_cap
    is the t_ramp / 10 onset cap, which is what bounds a dry start's first substeps
    (nothing conducts yet, so stable_dt is inf). The last substep of each interval is
    shortened so frames land exactly on k * frame_interval. t_end is rounded up to a
    whole number of frames.
    """
    if not (frame_interval > 0.0 and t_end >= 0.0):
        raise ValueError(
            f"need frame_interval > 0 and t_end >= 0, got {frame_interval}, {t_end}"
        )
    act = problem.active_idx
    x, y = problem.points[act, 0], problem.points[act, 1]
    rain.prepare(x, y, problem.z[act], problem.A[act])

    h_state = initial_h(problem) if h0 is None else np.array(h0, dtype=float)
    if h_state.shape != problem.z.shape or np.any(h_state < 0.0):
        raise ValueError("h0 must have shape (N,) (full mesh) and be >= 0")
    # Dirichlet h must stay sea_level - z: eta is pinned regardless, but gating reads
    # h, so e.g. a zeroed ocean would silently stop donating.
    if not np.allclose(
        h_state[problem.dirichlet], (problem.sea_level - problem.z)[problem.dirichlet]
    ):
        raise ValueError("h0 on Dirichlet vertices must equal sea_level - z")
    n_frames = int(np.ceil(t_end / frame_interval - 1e-9)) + 1

    t_arr = np.arange(n_frames) * frame_interval
    h = np.empty((n_frames, len(act)), dtype=np.float32)
    stor = np.empty(n_frames)
    cum_in = np.zeros(n_frames)
    cum_out = np.zeros(n_frames)
    n_steps = np.zeros(n_frames, dtype=np.int64)
    dt_bound_min = np.full(n_frames, np.nan)
    max_dt = np.full(n_frames, np.nan)
    max_limited = np.zeros(n_frames, dtype=np.int64)

    h[0] = h_state[act]
    stor[0] = storage(problem, h_state)

    t, total_in, total_out, steps = 0.0, 0.0, 0.0, 0
    for k in range(1, n_frames):
        t_target = t_arr[k]
        lo, hi, lim = np.inf, 0.0, 0
        while t < t_target:
            eta = free_surface(problem, h_state)
            K_edge = edge_conductance(
                eta, h_state, problem.rows, problem.indices, problem.edge_mask, config.K
            )
            remaining = t_target - t
            bound = stable_dt(problem, K_edge, config.cfl)
            dt = min(bound, rain.dt_cap(t), remaining)
            h_state, fl = step(problem, h_state, eta, K_edge, rain.rate(t), dt)
            # Snap onto the frame time when this substep (nearly) reaches it, so
            # roundoff in t never spawns a spurious sliver substep.
            t = t_target if remaining - dt <= 1e-9 * frame_interval else t + dt
            total_in += dt * fl.Q_in
            total_out += dt * fl.Q_out
            steps += 1
            lo, hi, lim = min(lo, bound), max(hi, dt), max(lim, fl.n_limited)

        h[k] = h_state[act]
        stor[k] = storage(problem, h_state)
        cum_in[k], cum_out[k], n_steps[k] = total_in, total_out, steps
        dt_bound_min[k], max_dt[k], max_limited[k] = lo, hi, lim

    return RunResult(
        t=t_arr,
        h=h,
        storage=stor,
        cum_in=cum_in,
        cum_out=cum_out,
        n_steps=n_steps,
        dt_bound_min=dt_bound_min,
        max_dt=max_dt,
        max_limited=max_limited,
        active_idx=act,
    )
