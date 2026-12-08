"""Regenerate the new figures in docs/SIMULATION_SCHEME.md (docs/images/scheme-*.png).

    uv run python scripts/doc_figures.py

1. scheme-mesh-geometry.png: (a) a patch of a real Lloyd-relaxed mesh with its
   Delaunay triangulation and Voronoi dual; (b) the geometry of one edge's
   cotangent weight w_ij = L_ij / d_ij = (cot alpha + cot beta) / 2.
2. scheme-conductance.png: the Manning edge conductance K(h, S) at the default
   n and K_max, with the capped region and representative flow regimes marked.

Matplotlib only (no PyVista); builds a small mesh through the normal Tier A cache.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc
from scipy.spatial import Voronoi

from hydrosim.config import HydroConfig, MeshConfig
from hydrosim.mesh.state import build_mesh

OUT = Path("docs/images")


def _circumcenter(a, b, c):
    """Circumcentre of triangle abc (2D)."""
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    ux = (
        (a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])
    ) / d
    uy = (
        (a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])
    ) / d
    return np.array([ux, uy])


def _angle_deg(v):
    return np.degrees(np.arctan2(v[1], v[0]))


def mesh_geometry() -> None:
    mesh = build_mesh(MeshConfig(mesh_seed=0, r=300.0, R=3000.0))
    pts = mesh.points
    vor = Voronoi(pts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.2))

    # (a) patch of the real mesh
    half = 1100.0
    ax1.triplot(pts[:, 0], pts[:, 1], mesh.delaunay.simplices, color="0.55", lw=0.8)
    for ridge in vor.ridge_vertices:
        if -1 in ridge:
            continue
        seg = vor.vertices[ridge]
        ax1.plot(seg[:, 0], seg[:, 1], color="tab:blue", lw=1.1)
    ax1.plot(pts[:, 0], pts[:, 1], "k.", ms=5)
    # highlight one interior cell (closest vertex to the origin)
    i0 = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
    region = vor.regions[vor.point_region[i0]]
    poly = vor.vertices[region]
    ax1.fill(poly[:, 0], poly[:, 1], color="tab:blue", alpha=0.18)
    ax1.text(pts[i0][0] - 120, pts[i0][1] + 230, r"$V_i$, area $A_i$", fontsize=11,
             bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    ax1.set_xlim(-half, half)
    ax1.set_ylim(-half, half)
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title("(a) Delaunay triangles (grey) and Voronoi cells (blue)\n"
                  "Lloyd-relaxed mesh, spacing r = 300 m", fontsize=10)

    # (b) single-edge cotangent geometry
    pi_, pj = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    k1, k2 = np.array([0.32, 0.78]), np.array([0.62, -0.62])
    c1, c2 = _circumcenter(pi_, pj, k1), _circumcenter(pi_, pj, k2)
    for k in (k1, k2):
        ax2.plot([pi_[0], k[0], pj[0]], [pi_[1], k[1], pj[1]], color="0.55", lw=1.2)
    ax2.plot([pi_[0], pj[0]], [pi_[1], pj[1]], "k-", lw=2)
    ax2.plot([c1[0], c2[0]], [c1[1], c2[1]], color="tab:blue", lw=2.2)
    ax2.plot(*c1, "o", color="tab:blue")
    ax2.plot(*c2, "o", color="tab:blue")
    for p, lab, off in ((pi_, r"$x_i$", (-0.09, -0.02)), (pj, r"$x_j$", (0.03, -0.02)),
                        (k1, r"$x_k$", (-0.02, 0.04)), (k2, r"$x_l$", (0.0, -0.08))):
        ax2.plot(*p, "k.", ms=10)
        ax2.text(p[0] + off[0], p[1] + off[1], lab, fontsize=12)
    ax2.text(c1[0] + 0.03, c1[1] + 0.02, r"$c_1$", color="tab:blue", fontsize=11)
    ax2.text(c2[0] + 0.03, c2[1] - 0.05, r"$c_2$", color="tab:blue", fontsize=11)
    # angles opposite the edge
    for k, lab, r_arc in ((k1, r"$\alpha$", 0.13), (k2, r"$\beta$", 0.13)):
        a1, a2 = sorted([_angle_deg(pi_ - k), _angle_deg(pj - k)])
        if a2 - a1 > 180:
            a1, a2 = a2, a1 + 360
        ax2.add_patch(Arc(k, 2 * r_arc, 2 * r_arc, theta1=a1, theta2=a2, color="tab:red", lw=1.5))
        mid = np.radians(0.5 * (a1 + a2))
        ax2.text(k[0] + 1.7 * r_arc * np.cos(mid) - 0.02, k[1] + 1.7 * r_arc * np.sin(mid) - 0.02,
                 lab, color="tab:red", fontsize=13)
    m = 0.5 * (pi_ + pj)
    ax2.text(0.72, 0.03, r"$d_{ij}$", fontsize=12)
    ax2.text(c1[0] + 0.04, 0.5 * (c1[1] + c2[1]) - 0.15, r"$L_{ij}$", color="tab:blue", fontsize=12)
    ax2.annotate("", xy=(m[0] - 0.06, c1[1]), xytext=(m[0] - 0.06, 0),
                 arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.9))
    ax2.text(m[0] - 0.36, 0.5 * c1[1] - 0.02, r"$\frac{d_{ij}}{2}\cot\alpha$", fontsize=12, color="0.25")
    ax2.annotate("", xy=(m[0] - 0.06, c2[1]), xytext=(m[0] - 0.06, 0),
                 arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.9))
    ax2.text(m[0] - 0.36, 0.5 * c2[1] - 0.02, r"$\frac{d_{ij}}{2}\cot\beta$", fontsize=12, color="0.25")
    ax2.set_aspect("equal")
    ax2.set_xlim(-0.2, 1.2)
    ax2.set_ylim(-0.75, 0.9)
    ax2.axis("off")
    ax2.set_title("(b) Voronoi face $c_1c_2$ is the perpendicular bisector of edge $ij$:\n"
                  r"$w_{ij} = L_{ij}/d_{ij} = (\cot\alpha + \cot\beta)/2$", fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT / "scheme-mesh-geometry.png", dpi=110)
    plt.close(fig)


def conductance() -> None:
    cfg = HydroConfig()
    n, K_max = cfg.manning_n, cfg.K_max
    h = np.logspace(-4, 1.5, 400)       # m
    S = np.logspace(-9, 0, 400)         # dimensionless
    H, SS = np.meshgrid(h, S)
    K_m = H ** (5 / 3) / (n * np.sqrt(SS))
    K = np.minimum(K_m, K_max)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    levels = np.append(np.arange(-8, 3.01, 1.0), np.log10(K_max))
    cs = ax.contourf(H, SS, np.log10(K), levels=levels, cmap="viridis", )
    cb = fig.colorbar(cs, ax=ax)
    cb.set_label(r"$\log_{10} K$  (m$^2$/s)")
    # cap boundary: h^(5/3) / (n sqrt S) = K_max  ->  S = (h^(5/3) / (n K_max))^2
    ax.plot(h, (h ** (5 / 3) / (n * K_max)) ** 2, "w--", lw=1.8)
    ax.text(0.6, 3e-9, r"capped: $K = K_{\max}$", color="k", fontsize=11)
    # representative regimes (order of magnitude, from the step-5/8 QA runs)
    for hh, ss, lab, off in ((0.02, 0.03, "hillslope sheet flow", (8, 6)),
                             (1.0, 1e-3, "river channel", (8, 6)),
                             (5.0, 1e-6, "lake (capped)", (-95, 6))):
        kk = min(hh ** (5 / 3) / (n * np.sqrt(ss)), K_max)
        ax.plot(hh, ss, "o", mfc="w", mec="k", ms=7)
        ax.annotate(f"{lab}\nK ≈ {float(f"{kk:.2g}"):g} m²/s", (hh, ss), xytext=off, textcoords="offset points",
                    fontsize=9, bbox=dict(fc="w", ec="none", alpha=0.75, pad=1))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(h[0], h[-1])
    ax.set_ylim(S[0], S[-1])
    ax.set_xlabel(r"upwind depth $h_{up}$ (m)")
    ax.set_ylabel(r"free-surface slope $S = |\eta_i - \eta_j| / d_{ij}$")
    ax.set_title(r"Edge conductance $K = \min\!\left(h^{5/3}/(n\sqrt{S}),\ K_{\max}\right)$"
                 f"\n n = {n}, $K_{{\\max}}$ = {K_max:g} m²/s", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "scheme-conductance.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mesh_geometry()
    conductance()
    print(f"wrote {OUT}/scheme-mesh-geometry.png, {OUT}/scheme-conductance.png")
