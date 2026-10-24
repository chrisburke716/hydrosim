import math
from dataclasses import dataclass

FLOOR_MODES = ("none", "hard", "ramp")


@dataclass(frozen=True)
class MeshConfig:
    """Tier A (mesh) parameters. Every field is part of the cache key in
    hydrosim.mesh.state.build_mesh — changing any value invalidates the cached mesh.

    mesh_seed: RNG seed for the Bridson sampling, independent of the terrain RNG.
    r: target point spacing (m), i.e. the Poisson-disk minimum distance.
    R: disc radius (m) of the full mesh domain.
    lloyd_max_iter: cap on Lloyd relaxation iterations, in case tol is never reached.
    lloyd_tol: Lloyd convergence threshold, as a fraction of r (mean vertex
        displacement below tol * r stops relaxation).
    """

    mesh_seed: int
    r: float
    R: float
    lloyd_max_iter: int = 200
    lloyd_tol: float = 0.01


@dataclass(frozen=True)
class TerrainConfig:
    """Tier B (terrain) parameters. Every field is part of the Tier B cache key in
    hydrosim.terrain.state.build_terrain, together with the inherited Tier A key.

    Fields are generator-agnostic Tier B parameters (docs/HYDROSIM_DECISIONS.md #6);
    generator-specific knobs (noise wavelength, octaves, ...) get added alongside
    when the generator that needs them lands (build step 8).

    generator: key into hydrosim.terrain.generators.GENERATORS.
    terrain_seed: RNG seed for the terrain stream, independent of mesh_seed.
        Deterministic generators (e.g. "cone") ignore it.
    relief: peak land height (m), reached at the domain centre by "cone".
    ring_depth: depth (m) of the ocean floor beyond envelope_outer; the ring bed sits
        at z = -ring_depth. Must be positive so the ring is wet (DECISIONS #4).
    envelope_inner, envelope_outer: radial fractions of R over which the island
        envelope tapers from land (1) to ocean floor (0). 0 < inner < outer <= 1.
    """

    generator: str = "cone"
    terrain_seed: int = 0
    relief: float = 1000.0
    ring_depth: float = 150.0
    envelope_inner: float = 0.6
    envelope_outer: float = 0.95

    def __post_init__(self) -> None:
        # Enforced here rather than left to the generator: a dry ring (ring_depth <= 0)
        # or an envelope extending past the ring (outer > 1) would build without error
        # but silently break Tier C's wet-ring / flat-collar assumptions.
        if self.ring_depth <= 0.0:
            raise ValueError(f"ring_depth must be > 0, got {self.ring_depth}")
        if not 0.0 < self.envelope_inner < self.envelope_outer <= 1.0:
            raise ValueError(
                "need 0 < envelope_inner < envelope_outer <= 1, got "
                f"{self.envelope_inner}, {self.envelope_outer}"
            )


@dataclass(frozen=True)
class PartitionConfig:
    """Tier C (partition) parameters. Every field is part of the Tier C key in
    hydrosim.hydro.partition.build_partition, together with the inherited Tier B key.

    sea_level: free-surface elevation (m) the ocean is pinned at. Vertices with
        z < sea_level that connect to the ring become Dirichlet (DECISIONS #4).
        Not validated here: the constraints that matter (ring wet, island non-empty)
        depend on the terrain, so build_partition checks them.
    """

    sea_level: float = 0.0


@dataclass(frozen=True)
class HydroConfig:
    """Tier D (solve) parameters for the diffusive-wave loop (DECISIONS #2/#3/#5).

    manning_n: Manning roughness n (s m^-1/3), uniform (DECISIONS #2).
    K_max: hard cap on the Manning edge conductance (m^2/s). Sets the diffusive dt
        over lakes (S -> 0) and the lake tilt ~ q L / K_max. Provisional; swept
        750 -> 50,000 (DECISIONS #9). Must be finite: uncapped K diverges as S -> 0.
    floor_mode: depth floor applied to the upwind depth before the Manning power
        (hydro.conductance.apply_floor): "none" (debug baseline), "hard" (K = 0
        until h_up > h_min; expected to show a "shell" artifact) or "ramp" (smooth
        taper h * smoothstep(h / h_min)).
    h_min: floor depth scale (m); unused when floor_mode = "none".
    rain_mm_hr: R0, the domain-mean rain rate (mm/hr; converted to m/s once, at the
        Rain boundary). Reference: ~1 moderate, ~10 heavy, ~50 extreme.
    cfl: safety factor c on both dt bounds, the explicit diffusive one
        dt <= c min_i A_i / sum_j w_ij K_ij and the advective one dt <= c min d / v
        (the latter a step-5 addition to DECISIONS #3; see stepper.advective_dt);
        0 < cfl <= 1 (above 1 forward Euler is unstable).
    rain_ramp_s: onset ramp t_ramp (s): rain rises linearly from 0 to R0 over
        [0, t_ramp], with dt <= t_ramp / 10 during the ramp (DECISIONS #3/#5).
        Avoids a dry start's first substep spanning a whole frame (nothing conducts,
        so the diffusive bound is infinite). 0 = sharp onset, no cap.
    """

    manning_n: float = 0.035
    K_max: float = 5000.0
    floor_mode: str = "ramp"
    h_min: float = 1e-3
    rain_mm_hr: float = 10.0
    cfl: float = 0.5
    rain_ramp_s: float = 600.0

    def __post_init__(self) -> None:
        if not (0.0 < self.manning_n < math.inf):
            raise ValueError(f"manning_n must be finite and > 0, got {self.manning_n}")
        if not (0.0 < self.K_max < math.inf):
            raise ValueError(f"K_max must be finite and > 0, got {self.K_max}")
        if self.floor_mode not in FLOOR_MODES:
            raise ValueError(f"floor_mode must be one of {FLOOR_MODES}, got {self.floor_mode!r}")
        if self.floor_mode != "none" and not (0.0 < self.h_min < math.inf):
            raise ValueError(
                f"h_min must be finite and > 0 for floor_mode {self.floor_mode!r}, got {self.h_min}"
            )
        if self.rain_mm_hr < 0.0:
            raise ValueError(f"rain_mm_hr must be >= 0, got {self.rain_mm_hr}")
        if not 0.0 < self.cfl <= 1.0:
            raise ValueError(f"need 0 < cfl <= 1, got {self.cfl}")
        if self.rain_ramp_s < 0.0:
            raise ValueError(f"rain_ramp_s must be >= 0, got {self.rain_ramp_s}")


@dataclass(frozen=True)
class RecordConfig:
    """Run recording (DECISIONS #7; hydrosim.record).

    enabled: always-on by default; False runs in memory only (the #7 disable flag).
    frame_interval_s: fixed simulated-time frame cadence (s), part of the run key;
        substeps land exactly on frame times, so it also caps dt (#3).
    root: directory holding one subdirectory per run key, CWD-relative like the
        tier caches.
    """

    enabled: bool = True
    frame_interval_s: float = 600.0
    root: str = "runs"

    def __post_init__(self) -> None:
        if not (0.0 < self.frame_interval_s < math.inf):
            raise ValueError(
                f"frame_interval_s must be finite and > 0, got {self.frame_interval_s}"
            )
