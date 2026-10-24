"""Tier D: explicit diffusive-wave finite-volume loop (docs/HYDROSIM_DECISIONS.md #2/#3).

    eta_i = z_i + h_i
    d eta_i / dt = (1/A_i) sum_j w_ij K_ij (eta_j - eta_i) + rain_i      (active i)

K_ij is the capped, floored Manning conductance (hydro.conductance, build step 5).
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
import dataclasses
from dataclasses import dataclass

import numpy as np

from hydrosim.config import HydroConfig
from hydrosim.diagnostics.depressions import spill_surface
from hydrosim.hydro import kernel
from hydrosim.hydro.conductance import _SQRT_S_EPS, EdgeFlow, edge_conductance
from hydrosim.hydro.partition import (
    PartitionState,
    active_edges,
    csr_rows,
    partition_key,
)
from hydrosim.hydro.rain import Rain
from hydrosim.mesh.state import MeshState
from hydrosim.terrain.state import TerrainState, terrain_key

# Bump when a change alters the trajectory for unchanged config (substep rule, flux,
# conductance, rain, frame diagnostics): recorded runs are keyed on config plus this
# (hydrosim.record.run_key), and resuming appends to an existing run -- without a bump
# new code would silently extend a run produced by old code.
_STEPPER_CODE_VERSION = 2  # 2: dq_rel_window frame diagnostic (step 6 review)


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
    d: (nnz,) edge length |x_i - x_j| (m); > 0 on every active edge. Symmetric
        bit-exactly (squared differences don't depend on direction).
    dirichlet: (N,) bool; active_idx: ascending non-Dirichlet indices.
    edge_mask: (nnz,) Tier C active-edge mask.
    sea_level: eta pinned on Dirichlet vertices (m).
    edges: the active edges as an undirected list for the numba kernels
        (hydro.kernel.EdgeList); derived from rows, indices, d and edge_mask, so
        build through the constructors -- dataclasses.replace of any of those would
        leave it stale (and only the numba backend would notice).
    """

    points: np.ndarray
    z: np.ndarray
    A: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    rows: np.ndarray
    d: np.ndarray
    w: np.ndarray
    dirichlet: np.ndarray
    active_idx: np.ndarray
    edge_mask: np.ndarray
    sea_level: float
    edges: kernel.EdgeList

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
        on every active vertex, or an active edge has zero length (the solver
        divides by both)."""
        rows = csr_rows(indptr)
        active = ~dirichlet
        _check_active_areas(A, active)
        edge_mask = active_edges(dirichlet, rows, indices)
        d = _edge_lengths(points, rows, indices, edge_mask)
        return cls(
            points=points,
            z=z,
            A=A,
            indptr=indptr,
            indices=indices,
            rows=rows,
            d=d,
            w=w,
            dirichlet=dirichlet,
            active_idx=np.flatnonzero(active),
            edge_mask=edge_mask,
            sea_level=sea_level,
            edges=kernel.build_edge_list(rows, indices, d, edge_mask, len(z)),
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
        rows = csr_rows(indptr)
        mask = partition.active_edge_mask
        d = _edge_lengths(mesh.points, rows, indices, mask)
        return cls(
            points=mesh.points,
            z=terrain.z,
            A=mesh.A,
            indptr=indptr,
            indices=indices,
            rows=rows,
            d=d,
            w=mesh.w,
            dirichlet=partition.dirichlet,
            active_idx=partition.active_idx,
            edge_mask=mask,
            sea_level=partition.config.sea_level,
            edges=kernel.build_edge_list(rows, indices, d, mask, len(terrain.z)),
        )


def _check_active_areas(A: np.ndarray, active: np.ndarray) -> None:
    a = A[active]
    if not (np.all(np.isfinite(a)) and np.all(a > 0.0)):
        raise ValueError("A must be finite and > 0 on every active vertex")


def _edge_lengths(
    points: np.ndarray, rows: np.ndarray, indices: np.ndarray, edge_mask: np.ndarray
) -> np.ndarray:
    delta = points[rows] - points[indices]
    d = np.sqrt(np.sum(delta * delta, axis=1))
    if not np.all(d[edge_mask] > 0.0):  # also rejects NaN (bad coordinates)
        raise ValueError("every active edge must have length > 0 (Manning slope divides by it)")
    return d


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
    """In-memory frames of one run (run() / frames_to_result; the on-disk equivalent
    is hydrosim.record).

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
        adv_bound_min: min of the advective bound advective_dt (inf if nothing
            flowed); whichever of the two is smaller is the one that bound.
        max_dt: largest dt actually taken (<= frame_interval by construction).
        max_limited: max n_limited.
        max_dhdt, dq_rel, dq_rel_window: steady-state candidates, see Frame.
    active_idx: full-mesh index of each column of h.
    """

    t: np.ndarray
    h: np.ndarray
    storage: np.ndarray
    cum_in: np.ndarray
    cum_out: np.ndarray
    n_steps: np.ndarray
    dt_bound_min: np.ndarray
    adv_bound_min: np.ndarray
    max_dt: np.ndarray
    max_limited: np.ndarray
    max_dhdt: np.ndarray
    dq_rel: np.ndarray
    dq_rel_window: np.ndarray
    active_idx: np.ndarray


def initial_h(problem: Problem, prefill: bool = False) -> np.ndarray:
    """Dry island, wet ring (DECISIONS #4): h = 0 on active vertices,
    sea_level - z (> 0) on Dirichlet ones.

    prefill: instead fill every closed depression to its spill level, h = fill - z
    with fill the priority flood inward from the ocean (pinned at sea_level), so
    the lakes start full and only throughflow remains to settle (HydroConfig.prefill).
    """
    h = np.where(problem.dirichlet, problem.sea_level - problem.z, 0.0)
    if prefill:
        fill = spill_surface(
            problem.z, problem.indptr, problem.indices, problem.dirichlet, problem.sea_level
        )
        if not np.all(np.isfinite(fill[problem.active_idx])):
            raise ValueError("prefill: some active vertices have no path to a Dirichlet vertex")
        lake = ~problem.dirichlet & (fill > problem.z)
        h[lake] = (fill - problem.z)[lake]
    return h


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


def advective_dt(problem: Problem, v: np.ndarray, cfl: float) -> float:
    """Advective / accuracy bound cfl * min_e d_e / v_e over entries that flow
    (v > 0) (DECISIONS #3's Delta x / v_max, taken per edge). Returns inf when
    nothing flows.

    The cfl factor is a step-5 deviation from #3 as written (which applies c to the
    diffusive term only), agreed after code review: a cell drains through several
    downhill edges at once, so a step at the bare per-edge d/v could export up to
    ~1.15x what the cell holds, and the positivity limiter -- meant as a rare
    backstop (#2) -- clipped ~20 hillslope cells every frame. At cfl = 0.5 the
    worst case is ~0.6x."""
    flowing = v > 0.0
    if not flowing.any():
        return np.inf
    return cfl * float(np.min(problem.d[flowing] / v[flowing]))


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


def discharge(problem: Problem, h: np.ndarray, config: HydroConfig) -> np.ndarray:
    """Per-entry discharge q_e = w K (eta_j - eta_i) (m^3/s into row i) at state h,
    before the positivity limiter (a diagnostic, DECISIONS #8: the field whose
    frame-to-frame change isolates "rivers settled"). 0 off the active-edge mask."""
    eta = free_surface(problem, h)
    flow = edge_conductance(
        eta, h, problem.rows, problem.indices, problem.d, problem.edge_mask, config
    )
    return problem.w * flow.K * (eta[problem.indices] - eta[problem.rows])


# DECISIONS #8 judges steady state over ~1 simulated hour, not per frame: the
# windowed discharge change spans the whole number of frames nearest to this.
DQ_WINDOW_S = 3600.0


@dataclass(frozen=True)
class Checkpoint:
    """Everything needed to continue a run bit-identically from frame k (the float64
    head the recorder keeps; frames themselves are float32).

    k: frame index; t = k * frame_interval exactly. h: (N,) float64 depth, Dirichlet
    vertices included. total_in, total_out: cumulative Q_in / Q_out integrals (m^3).
    steps: cumulative substep count. q_hist: (n, nnz) discharge at frames
    k - n + 1 .. k (oldest first, n <= the window in frames), the baselines for the
    next frame's dq_rel (newest row) and dq_rel_window (oldest, once full).
    """

    k: int
    h: np.ndarray
    total_in: float
    total_out: float
    steps: int
    q_hist: np.ndarray


@dataclass(frozen=True)
class Frame:
    """State and diagnostics at frame k (t = k * frame_interval).

    h: (N,) float64 copy of the state. storage, cum_in, cum_out, n_steps: as in
    RunResult. Over the substeps of the interval ending here (NaN for k = 0):
    dt_bound_min, adv_bound_min, max_dt, max_limited (as in RunResult), and the
    DECISIONS #8 steady-state candidates
        max_dhdt: max over active vertices of |h_k - h_{k-1}| / frame_interval (m/s),
            frame-averaged rather than per substep;
        dq_rel: ||q_k - q_{k-1}|| / ||q_k|| (2-norms over entries, q = discharge),
            NaN where ||q_k|| = 0. Depends on the frame cadence.
        dq_rel_window: ||q_k - q_{k-w}|| / ||q_k|| over w = Simulation.dq_window
            frames (~DQ_WINDOW_S, #8's ~1 h window); NaN until k >= w.
    """

    k: int
    t: float
    h: np.ndarray
    storage: float
    cum_in: float
    cum_out: float
    n_steps: int
    dt_bound_min: float
    adv_bound_min: float
    max_dt: float
    max_limited: int
    max_dhdt: float
    dq_rel: float
    dq_rel_window: float


class Simulation:
    """Frame-at-a-time Tier D integrator: the mutable runtime state of one run.

    Starts from `h0` (shape (N,); default initial_h(problem, config.prefill)) at frame 0, or
    from a Checkpoint (then h0 must be None). advance() integrates exactly one
    frame interval; consecutive advance() calls, and a checkpoint() / resume pair,
    give bit-identical results to an uninterrupted run (t is always
    k * frame_interval at frame boundaries, and rain depends only on t).
    dq_window: frames spanned by Frame.dq_rel_window, round(DQ_WINDOW_S /
    frame_interval) and at least 1.
    backend: "numba" (hydro.kernel, the default) or "numpy" (the reference
        functions above). Bit-identical by construction (tests/test_kernel.py), so
        it is deliberately not a config field and not in the run key; "numpy" exists
        for the benchmark and as the readable oracle.
    """

    def __init__(
        self,
        problem: Problem,
        config: HydroConfig,
        rain: Rain,
        frame_interval: float,
        h0: np.ndarray | None = None,
        start: Checkpoint | None = None,
        backend: str = "numba",
    ) -> None:
        if backend not in ("numba", "numpy"):
            raise ValueError(f"unknown backend {backend!r}")
        if not frame_interval > 0.0:
            raise ValueError(f"need frame_interval > 0, got {frame_interval}")
        if h0 is not None and start is not None:
            raise ValueError("pass h0 or a checkpoint, not both")
        self.problem, self.config, self.rain = problem, config, rain
        self.frame_interval = frame_interval
        self.backend = backend
        self.dq_window = max(1, round(DQ_WINDOW_S / frame_interval))
        act = problem.active_idx
        x, y = problem.points[act, 0], problem.points[act, 1]
        rain.prepare(x, y, problem.z[act], problem.A[act])

        if start is None:
            h = initial_h(problem, config.prefill) if h0 is None else np.array(h0, dtype=float)
        else:
            h = np.array(start.h, dtype=float)
        if h.shape != problem.z.shape:
            raise ValueError("h0 must have shape (N,) (full mesh)")
        # Sign check on user-supplied states only: the limiter guarantees h >= 0 only
        # to roundoff (a fully limited cell can land at ~-1e-19), and a checkpoint
        # carrying that must still resume.
        if start is None and np.any(h < 0.0):
            raise ValueError("h0 must be >= 0")
        # Dirichlet h must stay sea_level - z: eta is pinned regardless, but gating reads
        # h, so e.g. a zeroed ocean would silently stop donating.
        if not np.allclose(h[problem.dirichlet], (problem.sea_level - problem.z)[problem.dirichlet]):
            raise ValueError("h0 on Dirichlet vertices must equal sea_level - z")
        self.h = h
        if start is None:
            self.k, self.total_in, self.total_out, self.steps = 0, 0.0, 0.0, 0
            self.q_hist = discharge(problem, h, config)[None, :]
        else:
            self.k, self.total_in, self.total_out = start.k, start.total_in, start.total_out
            self.steps, self.q_hist = start.steps, np.array(start.q_hist, dtype=float)
            if self.q_hist.ndim != 2 or len(self.q_hist) > self.dq_window:
                raise ValueError("checkpoint q_hist doesn't match this frame interval")
        n_edges = len(problem.edges.ei)
        self._K_e, self._d_eta_e = np.empty(n_edges), np.empty(n_edges)
        self._net = np.empty(len(problem.z))
        # Hoisted out of the substep: same arrays, same element order, so the numpy
        # sums over them are unchanged.
        self._A_act = problem.A[problem.active_idx]
        self._dirichlet_idx = np.flatnonzero(problem.dirichlet)
        self._floor_code = kernel.FLOOR_CODES[config.floor_mode]

    @property
    def t(self) -> float:
        """Simulated time of the current state (s), k * frame_interval exactly."""
        return self.k * self.frame_interval

    def initial_frame(self) -> Frame:
        """Frame for the current state with no interval diagnostics (NaN), i.e.
        frame 0 of a fresh run."""
        nan = np.nan
        return Frame(
            k=self.k, t=self.t, h=self.h.copy(), storage=storage(self.problem, self.h),
            cum_in=self.total_in, cum_out=self.total_out, n_steps=self.steps,
            dt_bound_min=nan, adv_bound_min=nan, max_dt=nan, max_limited=0,
            max_dhdt=nan, dq_rel=nan, dq_rel_window=nan,
        )

    def checkpoint(self) -> Checkpoint:
        """The current state as a Checkpoint (copies), from which a new Simulation
        continues bit-identically."""
        return Checkpoint(
            k=self.k, h=self.h.copy(), total_in=self.total_in,
            total_out=self.total_out, steps=self.steps, q_hist=self.q_hist.copy(),
        )

    def _numpy_substep(self, h, t, remaining):
        """Reference substep: (h_new, fluxes, stable bound, advective bound, dt)."""
        problem, config, rain = self.problem, self.config, self.rain
        eta = free_surface(problem, h)
        flow: EdgeFlow = edge_conductance(
            eta, h, problem.rows, problem.indices, problem.d, problem.edge_mask, config,
        )
        bound = stable_dt(problem, flow.K, config.cfl)
        adv = advective_dt(problem, flow.v, config.cfl)
        dt = min(bound, adv, rain.dt_cap(t), remaining)
        h_new, fl = step(problem, h, eta, flow.K, rain.rate(t), dt)
        return h_new, fl, bound, adv, dt

    def _numba_substep(self, h, t, remaining):
        """_numpy_substep via hydro.kernel, bit-identical. Q_in / Q_out stay numpy
        sums (pairwise, as in step) over the kernel's per-vertex values."""
        p, c, e = self.problem, self.config, self.problem.edges
        bound, adv = kernel.edge_bounds(
            h, p.z, p.dirichlet, p.sea_level, p.A, p.active_idx, p.indptr, p.w,
            e.ei, e.ej, e.d, e.entry_edge, c.manning_n, c.K_max, self._floor_code,
            c.h_min, _SQRT_S_EPS, c.cfl, self._K_e, self._d_eta_e,
        )
        dt = min(bound, adv, self.rain.dt_cap(t), remaining)
        rain_rate = self.rain.rate(t)
        h_new = np.empty_like(h)
        n_limited = kernel.edge_flux(
            h, p.A, p.active_idx, p.indptr, p.indices, p.w, e.entry_edge, e.entry_sign,
            self._K_e, self._d_eta_e, rain_rate, dt, self._net, h_new,
        )
        fl = StepFluxes(
            Q_in=float(np.sum(self._A_act * rain_rate)),
            Q_out=float(np.sum(self._net[self._dirichlet_idx])),
            n_limited=int(n_limited),
        )
        return h_new, fl, bound, adv, dt

    def advance(self) -> Frame:
        """Integrate one frame interval with dt = min(stable_dt, advective_dt,
        rain.dt_cap(t), time to next frame) per substep (DECISIONS #3), recomputed
        every substep from the current Manning K and velocity. rain.dt_cap is the
        t_ramp / 10 onset cap, which is what bounds a dry start's first substeps
        (nothing conducts yet, so both bounds are typically inf). The last substep is
        shortened so the frame lands exactly on (k + 1) * frame_interval."""
        problem, config = self.problem, self.config
        h_state, h_start = self.h, self.h
        t, t_target = self.t, (self.k + 1) * self.frame_interval
        total_in, total_out, steps = self.total_in, self.total_out, self.steps
        lo, adv_lo, hi, lim = np.inf, np.inf, 0.0, 0
        substep = self._numba_substep if self.backend == "numba" else self._numpy_substep
        while t < t_target:
            remaining = t_target - t
            h_state, fl, bound, adv, dt = substep(h_state, t, remaining)
            # Snap onto the frame time when this substep (nearly) reaches it, so
            # roundoff in t never spawns a spurious sliver substep.
            t = t_target if remaining - dt <= 1e-9 * self.frame_interval else t + dt
            total_in += dt * fl.Q_in
            total_out += dt * fl.Q_out
            steps += 1
            lo, adv_lo = min(lo, bound), min(adv_lo, adv)
            hi, lim = max(hi, dt), max(lim, fl.n_limited)

        act = problem.active_idx
        q = discharge(problem, h_state, config)
        q_norm = float(np.linalg.norm(q))
        dq_rel = dq_window = np.nan
        if q_norm > 0.0:
            dq_rel = float(np.linalg.norm(q - self.q_hist[-1])) / q_norm
            if len(self.q_hist) == self.dq_window:  # oldest row is frame k + 1 - w
                dq_window = float(np.linalg.norm(q - self.q_hist[0])) / q_norm
        max_dhdt = float(np.max(np.abs(h_state[act] - h_start[act]), initial=0.0)) / self.frame_interval

        self.k += 1
        self.h = h_state
        self.q_hist = np.concatenate([self.q_hist, q[None, :]])[-self.dq_window:]
        self.total_in, self.total_out, self.steps = total_in, total_out, steps
        return Frame(
            k=self.k, t=t_target, h=h_state.copy(), storage=storage(problem, h_state),
            cum_in=total_in, cum_out=total_out, n_steps=steps,
            dt_bound_min=lo, adv_bound_min=adv_lo, max_dt=hi, max_limited=lim,
            max_dhdt=max_dhdt, dq_rel=dq_rel, dq_rel_window=dq_window,
        )


def run(
    problem: Problem,
    config: HydroConfig,
    rain: Rain,
    t_end: float,
    frame_interval: float,
    h0: np.ndarray | None = None,
) -> RunResult:
    """Integrate from t = 0 (dry start unless `h0`, shape (N,), given) to t_end (s),
    recording a frame every `frame_interval` (s) of simulated time, in memory: a
    Simulation driven for a fixed number of frames (see Simulation.advance for the
    substep rule). t_end is rounded up to a whole number of frames.
    """
    if not (frame_interval > 0.0 and t_end >= 0.0):
        raise ValueError(
            f"need frame_interval > 0 and t_end >= 0, got {frame_interval}, {t_end}"
        )
    sim = Simulation(problem, config, rain, frame_interval, h0=h0)
    n_frames = int(np.ceil(t_end / frame_interval - 1e-9)) + 1
    act = problem.active_idx
    h = np.empty((n_frames, len(act)), dtype=np.float32)
    frames = []
    for k in range(n_frames):
        frame = sim.initial_frame() if k == 0 else sim.advance()
        h[k] = frame.h[act]
        # Keep only the scalars: holding every frame's (N,) float64 h would cost ~5x
        # the float32 array.
        frames.append(dataclasses.replace(frame, h=None))
    return frames_to_result(frames, act, h)


def frames_to_result(frames: list[Frame], active_idx: np.ndarray, h: np.ndarray) -> RunResult:
    """Collect the scalars of Frames k = 0, 1, ... into a RunResult with the given
    (n_frames, n_active) float32 depth array."""
    def col(name: str, dtype=float) -> np.ndarray:
        return np.array([getattr(f, name) for f in frames], dtype=dtype)

    return RunResult(
        t=col("t"),
        h=h,
        storage=col("storage"),
        cum_in=col("cum_in"),
        cum_out=col("cum_out"),
        n_steps=col("n_steps", np.int64),
        dt_bound_min=col("dt_bound_min"),
        adv_bound_min=col("adv_bound_min"),
        max_dt=col("max_dt"),
        max_limited=col("max_limited", np.int64),
        max_dhdt=col("max_dhdt"),
        dq_rel=col("dq_rel"),
        dq_rel_window=col("dq_rel_window"),
        active_idx=active_idx,
    )
