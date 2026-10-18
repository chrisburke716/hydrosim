import numpy as np


def _grid_index(point: np.ndarray, cell_size: float, origin: np.ndarray) -> tuple[int, int]:
    gi, gj = np.floor((point - origin) / cell_size).astype(int)
    return int(gi), int(gj)


def bridson_poisson_disk(
    R: float,
    r: float,
    k: int,
    rng: np.random.Generator,
    preplaced: np.ndarray,
) -> np.ndarray:
    """Hand-rolled Bridson Poisson-disk sampling over the disc of radius R, with
    minimum spacing r (docs/HYDROSIM_DECISIONS.md #1 — scipy's qmc.PoissonDisk can't
    take pre-placed points, hence hand-rolled).

    `preplaced` (the ring, see mesh.ring.ring_points) is seeded in as already-active
    samples so the fill proceeds inward from the boundary. Returns an array with
    `preplaced` as its first rows, in order, followed by the newly sampled interior
    points — callers rely on that ordering to treat the first len(preplaced) rows as
    the pinned ring.
    """
    # Cell size r/sqrt(2): the diagonal of a cell then equals r, so a cell can hold at
    # most one accepted sample — that's what makes the grid lookup below exhaustive.
    cell_size = r / np.sqrt(2)
    origin = np.array([-R, -R])

    grid: dict[tuple[int, int], int] = {}
    samples: list[np.ndarray] = []
    active: list[int] = []

    def add_point(p: np.ndarray) -> None:
        idx = len(samples)
        samples.append(p)
        grid[_grid_index(p, cell_size, origin)] = idx
        active.append(idx)

    def far_enough(p: np.ndarray) -> bool:
        gi, gj = _grid_index(p, cell_size, origin)
        # Any sample within distance r must live in a cell at most
        # ceil(r / cell_size) = ceil(sqrt(2)) = 2 cells away, hence the 5x5 block.
        for di in range(-2, 3):
            for dj in range(-2, 3):
                neighbor = grid.get((gi + di, gj + dj))
                if neighbor is not None:
                    dx, dy = samples[neighbor] - p
                    if np.hypot(dx, dy) < r:
                        return False
        return True

    for p in preplaced:
        add_point(p)

    while active:
        active_pos = rng.integers(len(active))
        parent = samples[active[active_pos]]
        found = False
        for _ in range(k):
            # Candidates in the annulus [r, 2r] around parent, per Bridson's algorithm.
            radius = rng.uniform(r, 2 * r)
            angle = rng.uniform(0, 2 * np.pi)
            candidate = parent + radius * np.array([np.cos(angle), np.sin(angle)])
            if np.hypot(*candidate) > R:
                continue
            if far_enough(candidate):
                add_point(candidate)
                found = True
                break
        if not found:
            # Swap-with-last then pop: O(1) instead of list.pop(active_pos)'s O(n)
            # shift. Active-list order doesn't affect sampling behavior, only which
            # point gets picked next, which is already randomized above.
            active[active_pos] = active[-1]
            active.pop()

    return np.array(samples)
