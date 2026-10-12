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
            active.pop(active_pos)

    return np.array(samples)
