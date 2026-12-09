"""Flow accumulation on the filled surface, compared with the simulated discharge
(build step 9; docs/HYDROSIM_DECISIONS.md #8).

A parallel, steady, purely geometric answer to "how much water passes each vertex":
route every cell's rain downhill over the priority-flood spill surface and sum it
up. The sim's own through-flow agrees with it in channels at steady state and
departs from it where storage matters -- lakes spreading flow over their surface,
basins still filling. That departure is the diagnostic.

Pipeline (build_accumulation):
  1. depressions.spill_tree: fill surface, pop order and parent tree, from the
     Dirichlet ocean pinned at sea level.
  2. routing: each active vertex splits its flow over its strictly lower neighbours
     on the fill surface in proportion to w_ij (fill_i - fill_j) -- the solver's own
     two-point flux with K held constant (w = L/d, so each share is face length x
     slope). Vertices with no lower neighbour (filled-lake interiors, exact ties)
     send everything to their flood parent, so a lake drains through its spill point.
  3. accumulate: (I - F) a = source, triangular in reverse pop order -> one sparse
     triangular solve, O(nnz).
  4. catchments: each vertex's parent-tree root on the ocean.

Diagnostic only: nothing here feeds the time loop, and nothing is persisted.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve_triangular

from hydrosim.config import HydroConfig
from hydrosim.diagnostics.depressions import basin_labels, spill_tree
from hydrosim.hydro.partition import csr_rows
from hydrosim.hydro.stepper import Problem, discharge


@dataclass(frozen=True)
class Routing:
    """A downhill routing as a list of weighted directed edges.

    src, dst: (m,) vertex indices; frac: (m,) share of src's outflow sent to dst.
    order: (N,) a permutation of all vertices, downstream first: every edge has src
        after dst in `order`, which is what makes the solve triangular.
    n: number of vertices.
    Every routing vertex's fracs sum to 1; sinks (Dirichlet) have no out-edges.
    """

    src: np.ndarray
    dst: np.ndarray
    frac: np.ndarray
    order: np.ndarray
    n: int


def routing(
    surface: np.ndarray,
    order: np.ndarray,
    parent: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    w: np.ndarray,
    sinks: np.ndarray,
) -> Routing:
    """MFD routing on a depression-free `surface` (step 9's rule; module docstring).

    surface: (N,) fill levels, with sinks at their outlet level (sea level for the
        ocean -- not its bed, which would overweight coastal edges).
    order, parent: from depressions.flood_tree on that surface; `order` must cover
        every vertex (a vertex the flood never reached has no downhill path).
    w: (nnz,) edge weights parallel to the CSR pattern; negative weights (only
        possible on hull edges) count as 0.
    sinks: (N,) bool, vertices that route nothing (the Dirichlet ocean).

    Raises ValueError if some vertex is unreachable, or a non-sink vertex has neither
    a lower neighbour nor a parent.
    """
    n = len(surface)
    if len(order) != n:
        raise ValueError(f"flood order covers {len(order)} of {n} vertices; some are unreachable")
    rows = csr_rows(indptr)
    drop = surface[rows] - surface[indices]
    weight = np.where(~sinks[rows] & (drop > 0.0), np.maximum(w, 0.0) * drop, 0.0)
    total = np.bincount(rows, weights=weight, minlength=n)

    mfd = weight > 0.0
    src, dst = rows[mfd], indices[mfd]
    frac = weight[mfd] / total[src]

    # Flats: lake interiors under one spill level, or exact ties. The parent tree
    # carries them to an earlier-popped vertex, so triangularity still holds.
    flat = np.flatnonzero(~sinks & (total <= 0.0))
    if np.any(parent[flat] < 0):
        raise ValueError("a non-sink vertex has no lower neighbour and no flood parent")
    return Routing(
        src=np.concatenate([src, flat]),
        dst=np.concatenate([dst, parent[flat]]),
        frac=np.concatenate([frac, np.ones(len(flat))]),
        order=np.asarray(order),
        n=n,
    )


def accumulate(r: Routing, source: np.ndarray) -> np.ndarray:
    """Solve a = source + F a, F[dst, src] = frac: a_i is everything leaving (or,
    for a sink, arriving at) vertex i -- its own source plus all routed inflow.

    Units follow `source`: A_i * rain (m^3/s) gives flow, A_i gives drainage area.
    Reverse pop order lists every vertex before all its receivers, so I - F is unit
    lower triangular in that permutation: one sparse triangular solve.
    """
    upstream_first = r.order[::-1]
    pos = np.empty(r.n, dtype=np.int64)
    pos[upstream_first] = np.arange(r.n)
    F = csr_matrix((r.frac, (pos[r.dst], pos[r.src])), shape=(r.n, r.n))
    M = (identity(r.n, format="csr") - F).tocsr()
    a_perm = spsolve_triangular(M, source[upstream_first], lower=True, unit_diagonal=True)
    a = np.empty(r.n)
    a[upstream_first] = a_perm
    return a


def discharge_routing(problem: Problem, q: np.ndarray) -> Routing:
    """The sim's own routing at state q (stepper.discharge, m^3/s into row): each
    active vertex sends its outflow to its downhill neighbours in proportion to
    max(-q, 0). Flux only runs from higher to lower eta, so the graph is acyclic. At steady state accumulate(discharge_routing, A rain) reproduces the
    sim's through-flow (step 9 acceptance check); unlike `routing` it is not a
    depression-free surface, so it is only meaningful at a state with flow."""
    rows, cols = problem.rows, problem.indices
    out = np.where(~problem.dirichlet[rows], np.maximum(-q, 0.0), 0.0)
    total = np.bincount(rows, weights=out, minlength=len(problem.z))
    e = out > 0.0
    return Routing(
        src=rows[e], dst=cols[e], frac=out[e] / total[rows[e]],
        order=_flow_order(problem, q), n=len(problem.z),
    )


def _flow_order(problem: Problem, q: np.ndarray) -> np.ndarray:
    """A downstream-first order consistent with q: topological sort of the flow
    graph (Kahn on its edges), since q's direction -- not a recomputed eta -- is
    what the routing follows."""
    n = len(problem.z)
    rows, cols = problem.rows, problem.indices
    e = ~problem.dirichlet[rows] & (q < 0.0)
    src, dst = rows[e], cols[e]
    # Process sinks of the flow graph first: count each vertex's out-edges.
    outdeg = np.bincount(src, minlength=n)
    by_dst = np.argsort(dst, kind="stable")
    dst_ptr = np.searchsorted(dst[by_dst], np.arange(n + 1))
    order = list(np.flatnonzero(outdeg == 0))
    k = 0
    while k < len(order):
        v = order[k]
        k += 1
        for u in src[by_dst[dst_ptr[v]:dst_ptr[v + 1]]]:
            outdeg[u] -= 1
            if outdeg[u] == 0:
                order.append(u)
    if len(order) != n:
        raise ValueError("discharge field has a cycle")
    return np.array(order, dtype=np.int64)


def throughflow(problem: Problem, h: np.ndarray, config: HydroConfig) -> np.ndarray:
    """The sim's counterpart of `a`, (N,) m^3/s at depth h: on an active vertex its
    total outflow sum_j max(-q_ij, 0); on a Dirichlet vertex what arrives from
    active neighbours. Pre-limiter (stepper.discharge). At steady state an active
    vertex passes on its own rain plus its inflow, which is exactly what `a` counts."""
    return _flow_from_q(problem, discharge(problem, h, config))


def _flow_from_q(problem: Problem, q: np.ndarray) -> np.ndarray:
    """throughflow given the discharge q already evaluated."""
    n = len(problem.z)
    out = np.bincount(problem.rows, weights=np.maximum(-q, 0.0), minlength=n)
    arrive = np.bincount(problem.rows, weights=np.maximum(q, 0.0), minlength=n)
    return np.where(problem.dirichlet, arrive, out)


def catchments(
    order: np.ndarray, parent: np.ndarray, sinks: np.ndarray, area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Label each non-sink vertex by the sink its parent-tree path ends at.

    Returns (labels, outlets): labels (N,) in 0..m-1 numbered by descending total
    `area` (ties by outlet index), -1 on sinks; outlets (m,) the sink vertex each
    catchment drains to. On open slopes a vertex's parent is its lowest neighbour,
    so this is a steepest-descent-like tree. Water does not respect it: MFD and the
    sim both spread flow across these divides, all along a river, so measure a
    catchment by its net flux across its whole boundary (catchment_balance), not
    by what it delivers to its own outlet.
    """
    root = np.full(len(parent), -1)
    for i in order:  # parents pop first, so root[parent[i]] is already set
        root[i] = i if sinks[i] else root[parent[i]]
    labelled = ~sinks
    outlets, inv = np.unique(root[labelled], return_inverse=True)
    totals = np.bincount(inv, weights=area[labelled], minlength=len(outlets))
    rank = np.lexsort((outlets, -totals))  # descending area, then outlet index
    new_id = np.empty(len(outlets), dtype=np.int64)
    new_id[rank] = np.arange(len(outlets))
    labels = np.full(len(parent), -1)
    labels[labelled] = new_id[inv]
    return labels, outlets[rank]


def catchment_balance(
    problem: Problem, q: np.ndarray, labels: np.ndarray, source: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per catchment c in 0..m-1, at the state q (stepper.discharge) was computed
    from: (source_in, net_out, to_ocean), m^3/s.

    source_in: the source (rain) over its vertices.
    net_out: the sim's net flux out across its whole boundary -- to the ocean and
        to neighbouring catchments. At steady state rain = net_out for any
        partition (mass conservation per region), so net_out / source_in -> 1:
        the per-catchment steady criterion (DECISIONS #8 candidate 4). Away from
        steady state rain - net_out only approximates the storage change: q is
        pre-limiter and source is the full rate (no onset ramp), unlike the
        sim's own cumulative Q_in / Q_out.
    to_ocean: the part of net_out going straight to Dirichlet vertices. Not a
        balance: rivers spread across tree-defined divides (the sim and MFD
        alike), so on real terrain much of a catchment's water reaches the sea
        through its neighbours' labels (step-9 QA).
    """
    act = problem.active_idx
    s_in = np.bincount(labels[act], weights=source[act], minlength=m)
    rows, cols = problem.rows, problem.indices
    src = ~problem.dirichlet[rows]
    cross = src & (labels[rows] != labels[cols])
    net_out = np.bincount(labels[rows[cross]], weights=-q[cross], minlength=m)
    coast = src & problem.dirichlet[cols]
    to_ocean = np.bincount(labels[rows[coast]], weights=-q[coast], minlength=m)
    return s_in, net_out, to_ocean


def sim_region_outflow(problem: Problem, q: np.ndarray, mask: np.ndarray) -> float:
    """Gross sim flux (m^3/s) leaving the vertex set `mask` across its boundary,
    sum of max(-q, 0) over crossing entries: the counterpart of
    routed_region_outflow (net flux would cancel the inflow and leave only the
    region's own rain)."""
    rows, cols = problem.rows, problem.indices
    cross = mask[rows] & ~mask[cols]
    return float(np.sum(np.maximum(-q[cross], 0.0)))


def routed_region_outflow(r: Routing, a: np.ndarray, mask: np.ndarray) -> float:
    """Accumulated flow (units of a) routed out of the vertex set `mask`."""
    cross = mask[r.src] & ~mask[r.dst]
    return float(np.sum(r.frac[cross] * a[r.src[cross]]))


@dataclass(frozen=True)
class AccumulationState:
    """Everything the comparison needs, built once per (terrain, partition, rain).

    surface: (N,) depression-free fill surface, ocean at sea level.
    fill: (N,) spill surface with ocean at its bed (depressions.spill_tree), so
        fill > z marks closed depressions.
    basins: (N,) depressions.basin_labels of fill (-1 off basins).
    routing: the MFD Routing on `surface`.
    source: (N,) A_i * rain on active vertices, 0 on Dirichlet (m^3/s).
    a: (N,) accumulated flow (m^3/s); on Dirichlet vertices, what arrives there.
    area: (N,) accumulated drainage area (m^2).
    catchments, outlets: from `catchments` (largest first).
    """

    surface: np.ndarray
    fill: np.ndarray
    basins: np.ndarray
    routing: Routing
    source: np.ndarray
    a: np.ndarray
    area: np.ndarray
    catchments: np.ndarray
    outlets: np.ndarray


def build_accumulation(problem: Problem, rain_m_s: float) -> AccumulationState:
    """Run the step-9 pipeline (module docstring) for uniform rain rain_m_s (m/s)."""
    fill, order, parent = spill_tree(
        problem.z, problem.indptr, problem.indices, problem.dirichlet, problem.sea_level
    )
    if not np.all(np.isfinite(fill)):
        raise ValueError("some vertices have no path to a Dirichlet vertex")
    surface = np.where(problem.dirichlet, problem.sea_level, fill)
    r = routing(surface, order, parent, problem.indptr, problem.indices, problem.w,
                problem.dirichlet)
    cell = np.where(problem.dirichlet, 0.0, np.nan_to_num(problem.A))
    labels, outlets = catchments(order, parent, problem.dirichlet, cell)
    return AccumulationState(
        surface=surface,
        fill=fill,
        basins=basin_labels(fill, problem.z, problem.indptr, problem.indices),
        routing=r,
        source=cell * rain_m_s,
        a=accumulate(r, cell * rain_m_s),
        area=accumulate(r, cell),
        catchments=labels,
        outlets=outlets,
    )


@dataclass(frozen=True)
class FrameComparison:
    """The sim against accumulation at one depth field (compare_frame).

    flow: (N,) throughflow (m^3/s). q: (nnz,) stepper.discharge.
    channel, lake: (N,) bool masks -- channel = active, outside closed basins, with
        drainage area >= the threshold; lake = in a closed basin (state.basins).
    catch_in, catch_out, catch_ocean: per-catchment rain in, net flux out and flux
        straight to the ocean (m^3/s): catchment_balance over every catchment
        (largest first).
    channel_within: fraction of channel vertices with |flow / a - 1| <= 0.1.
    """

    flow: np.ndarray
    q: np.ndarray
    channel: np.ndarray
    lake: np.ndarray
    catch_in: np.ndarray
    catch_out: np.ndarray
    catch_ocean: np.ndarray
    channel_within: float


def compare_frame(
    problem: Problem, config: HydroConfig, state: AccumulationState, h: np.ndarray,
    channel_area: float,
) -> FrameComparison:
    """Everything the comparison script and the viewer overlay show for depth h
    ((N,), m): one discharge evaluation, then masks and per-catchment sums.
    channel_area: drainage area (m^2) above which an open-slope vertex counts as
    channel."""
    q = discharge(problem, h, config)
    flow = _flow_from_q(problem, q)
    lake = state.basins >= 0
    channel = ~problem.dirichlet & ~lake & (state.area >= channel_area)
    catch_in, catch_out, catch_ocean = catchment_balance(
        problem, q, state.catchments, state.source, len(state.outlets)
    )
    within = (
        float(np.mean(np.abs(flow[channel] / state.a[channel] - 1.0) <= 0.1))
        if channel.any() else float("nan")
    )
    return FrameComparison(flow, q, channel, lake, catch_in, catch_out, catch_ocean, within)
