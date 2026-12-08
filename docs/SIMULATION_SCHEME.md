# The hydrosim simulation scheme: physics, discretization and numerics

This document explains *what equations hydrosim solves and how*, at the level of an advanced
physics undergraduate: comfortable with vector calculus, PDEs and a little linear algebra, but
not assumed to know hydrology or numerical analysis. It is explanatory, not normative.
The authoritative record of each design choice is still `HYDROSIM_PLAN.md` and
`HYDROSIM_DECISIONS.md`, which this document cites as PLAN §n and DECISIONS §n. Where the
code is the clearest statement, it is cited by file.

Terrain generation and the mechanics of mesh generation are out of scope. To this document
they are inputs: a bed elevation $z$ at every mesh vertex, and the mesh itself.

---

## 0. Overview

Rain falls on a procedurally generated island. Water collects as thin sheets on hillslopes,
concentrates into channels, fills closed depressions to form lakes, and eventually drains to
the sea. The simulation's purpose is to **watch that transient**, so the design values
(PLAN §2) favour an honest, physically interpretable time evolution over speed: one global
explicit timestep, no local time stepping, and no large implicit steps.

**What is modelled:** gravity-driven surface flow resisted by bed friction; wet/dry fronts;
lakes that emerge where the free surface is flat; and the ocean as a fixed-level boundary.

**What is not modelled:**
- inertia: no momentum is carried, so there are no waves, hydraulic jumps or
  supercritical flow (§1.2);
- infiltration and evaporation, so closed basins can only fill;
- erosion: the bed $z$ is fixed;
- rain that varies in space (the interface supports it, but v1 implements uniform rain only).

### Notation

| symbol | meaning | units |
|---|---|---|
| $z(\mathbf x)$ | bed elevation | m |
| $h(\mathbf x, t)$ | water depth, $h \ge 0$ | m |
| $\eta = z + h$ | free-surface elevation | m |
| $\mathbf u$ | depth-averaged velocity | m/s |
| $\mathbf q = h\mathbf u$ | discharge per unit width (volume flux) | m²/s |
| $S = \lvert\nabla\eta\rvert$ | free-surface slope | – |
| $n$ | Manning roughness coefficient | s m$^{-1/3}$ |
| $K$ | conductance (an effective diffusivity) | m²/s |
| $R$ | rain rate | m/s (configured in mm/hr) |
| $A_i$ | area of Voronoi cell $i$ | m² |
| $d_{ij}$, $L_{ij}$ | Delaunay edge length; length of the Voronoi face that edge crosses | m |
| $w_{ij} = L_{ij}/d_{ij}$ | edge weight | – |
| $g$ | gravitational acceleration | m/s² |

Defaults referred to throughout are $n = 0.035$, $K_{\max} = 5000$ m²/s, `ramp` depth floor with
$h_{\min} = 1$ mm, safety factor $c = 0.5$, and rain of 10 mm/hr ($2.8\times10^{-6}$ m/s) with a
600 s onset ramp (`hydrosim/config.py:HydroConfig`). Mesh spacing is $r = 300$ m on a 25 km
radius disc, giving $N \approx 1.4\times10^4$ vertices.

---

## 1. Physics

### 1.1 Starting point: the shallow-water equations

When water is much shallower than the horizontal scales it varies over, the vertical
structure of the flow can be averaged out. Pressure is then hydrostatic, and conservation of
mass and of horizontal momentum, integrated over depth, give the **shallow-water (Saint-Venant)
equations**:

$$
\frac{\partial h}{\partial t} + \nabla\cdot(h\mathbf u) = R,
\qquad\qquad
\underbrace{\frac{\partial \mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u}_{\text{inertia}}
= \underbrace{-\,g\nabla\eta}_{\text{gravity / pressure}}
\;\underbrace{-\;\frac{g\,n^2\,\lvert\mathbf u\rvert\,\mathbf u}{h^{4/3}}}_{\text{bed friction}} .
$$

The first equation is exact bookkeeping: depth changes by the divergence of the flux, plus
rain. In the second, $-g\nabla\eta$ is the hydrostatic pressure gradient plus the bed-slope
gravity force, combined into a single gradient of the free surface. The friction term is the
**Manning** closure, an empirical law for turbulent flow over rough beds: shear stress is
quadratic in velocity, with a weak depth dependence through the hydraulic radius, which for a
wide shallow flow is $\approx h$.

### 1.2 Dropping inertia: the diffusive-wave approximation

Compare the inertial terms with the gravity term. With velocity scale $U$, horizontal length
scale $L$ and surface slope $S$, their ratio is

$$
\frac{U^2/L}{gS} \;=\; \underbrace{\frac{U^2}{gh}}_{\mathrm{Fr}^2}\;\cdot\;\frac{h}{SL},
$$

where $\mathrm{Fr}$ is the Froude number and $SL$ is the drop in the free surface over the
length $L$. Inertia is negligible when the flow is not strongly supercritical **and** the
water is shallow compared with the surface drop over the scale of interest. Two typical
hydrosim flows show what this means in practice. Both are estimated from the steady-state
Manning relation of §1.3, with $L = 300$ m (one cell):

| flow | $h$ | $S$ | $u$ | $\mathrm{Fr}^2$ | $h/(SL)$ | ratio |
|---|---|---|---|---|---|---|
| hillslope sheet, 5 km below a divide | 3 cm | 0.03 | 0.5 m/s | 0.8 | 0.003 | $\sim 3\times10^{-3}$ |
| river draining 50 km², one cell wide | 0.7 m | $10^{-3}$ | 0.7 m/s | 0.07 | 2 | $\sim 0.15$ |

Hillslope flow is overwhelmingly friction-dominated. Low-gradient rivers are marginal at the
scale of a single cell, but comfortably friction-dominated at kilometre scales ($h/(SL)$
falls as $1/L$), which are the scales at which their behaviour is actually resolved.
(Ponce, Li & Simons, 1978, give the classic, more careful form of this criterion, in terms of
the timescale of the forcing.)

Dropping the inertial terms leaves a **local force balance** between gravity and friction:

$$
g\nabla\eta = -\frac{g\,n^2\,\lvert\mathbf u\rvert\,\mathbf u}{h^{4/3}}
\quad\Longrightarrow\quad
\mathbf u = -\frac{h^{2/3}}{n}\,\frac{\nabla\eta}{\lvert\nabla\eta\rvert^{1/2}},
\qquad
\lvert\mathbf u\rvert = \frac{h^{2/3}\sqrt S}{n}.
$$

This is **Manning's law**. Velocity is set instantaneously by the local depth and surface
slope, with no memory. It leaves a hierarchy of models:

| model | momentum balance | can represent |
|---|---|---|
| full shallow water | everything | waves, jumps, supercritical flow, seiches |
| **diffusive wave** (hydrosim) | gravity on $\nabla\eta$ = friction | backwater, lakes, flow reversal, ponding |
| kinematic wave | gravity on $\nabla z$ = friction | steep runoff only; water can't pond or flow uphill |

The kinematic wave would drive flow by the *bed* slope $\nabla z$, so water could never
accumulate into a level lake and would pile up without bound in a pit. Because the diffusive
wave uses the *free-surface* slope, a lake fills until its surface is level and then spills.
That is the whole reason for choosing it.

### 1.3 The flow law as a nonlinear diffusion equation

Write the discharge as $\mathbf q = h\mathbf u$ and pull out the gradient:

$$
\mathbf q = -K\,\nabla\eta,
\qquad
\boxed{K = \frac{h^{5/3}}{n\,\sqrt{S}}}\quad\text{(m}^2\text{/s)},
$$

so that mass conservation becomes

$$
\boxed{\;\frac{\partial h}{\partial t} = \nabla\cdot\!\big(K(h,\lvert\nabla\eta\rvert)\,\nabla\eta\big) + R,
\qquad \eta = z + h.\;}
$$

This looks like a diffusion (heat) equation for $\eta$, with diffusivity $K$. Unlike the
heat equation, however, $K$ depends on the solution in two ways, and both matter for the
numerics:

- **$K$ absorbs one factor of slope.** Manning gives $\lvert\mathbf q\rvert \propto \sqrt S$,
  not $\propto S$. Writing it as $K S$ therefore puts $1/\sqrt S$ into $K$. (Earlier project
  notes wrote $K = h^{5/3}/n$, dropping this factor; DECISIONS §10.) In the language of PDEs
  this is a $p$-Laplacian with $p = 3/2$: flux $\propto \lvert\nabla\eta\rvert^{p-2}\nabla\eta$.
- **Degenerate as $h \to 0$.** $K \propto h^{5/3}$ vanishes on dry ground. As with the
  porous-medium equation, the consequence is that wet/dry fronts advance at **finite speed**,
  rather than water instantly appearing everywhere at an infinitesimal depth as it would
  under linear diffusion.
- **Singular as $S \to 0$.** $K \to \infty$ over a flat surface. Physically this says a lake
  levels itself extremely efficiently. Numerically it is the central difficulty (§2.6, §3.5).

Figure 2 maps $K$ over the $(h, S)$ plane. It spans about ten orders of magnitude between thin
hillslope films and lakes, so a single explicit timestep has to cope with all of them at once.

#### Linearised behaviour: a wave plus diffusion

Perturbing a uniform flow down a slope shows what the equation does to a disturbance. Take
1D, $S = -\partial_x\eta > 0$ and $q = h^{5/3}S^{1/2}/n$, and perturb $h \to h + \delta h$
(the bed is fixed, so $\delta\eta = \delta h$):

$$
\delta q = \underbrace{\frac{5}{3}\frac{q}{h}}_{c}\,\delta h \;-\; \underbrace{\frac{q}{2S}}_{D}\,\partial_x\delta h
\quad\Longrightarrow\quad
\partial_t\delta h + c\,\partial_x\delta h = D\,\partial_x^2\delta h .
$$

A disturbance therefore travels downstream at the **kinematic-wave celerity** $c = \tfrac53 u$
(faster than the water itself, because deeper water flows faster), and spreads with the
**hydraulic diffusivity** $D = q/(2S) = K/2$. This advection–diffusion character, hidden inside
a "diffusion" equation, explains why the time integrator needs an advective timestep bound
as well as a diffusive one (§3.3), and it sets the yardstick for numerical diffusion (§3.6).

### 1.4 Lakes are emergent

Wherever $\eta$ is constant, $\nabla\eta = 0$ and the flux vanishes, whatever $K$ is. A lake at
rest is therefore just a region of level free surface over an uneven bed. There is no lake
object, no lake detection and no special-case code: a depression fills from rain and
inflow until its surface reaches the lowest point on its rim, and then spills. A lake carrying
throughflow $q$ has a small surface slope $S = q/K$.

Closed basins whose bed lies below sea level but which are not connected to the ocean
(endorheic basins, such as the Dead Sea) are treated identically. Because there is no
evaporation or infiltration sink (DECISIONS §5), they fill until they spill.

### 1.5 Domain, boundary conditions, forcing, initial conditions

- **Domain:** a disc of radius $R$ (default 25 km), meshed in full. Terrain slopes below sea
  level towards the rim.
- **Ocean:** every point with $z <$ sea level that is connected to the rim is ocean, and its
  free surface is fixed: $\eta = \eta_{\text{sea}}$ (a Dirichlet condition). The coastline is
  therefore not a boundary that has to be meshed. It *emerges* as the contour
  $z = \eta_{\text{sea}}$, and changing the sea level or terrain moves it without remeshing
  (DECISIONS §4).
- **Rain:** $R(\mathbf x, t) = R_0\,p(\mathbf x)\,g(t)$. In v1, $p \equiv 1$, and $g(t)$ is a
  linear ramp from 0 to 1 over $t_{\text{ramp}} = 600$ s, then constant.
- **Initial condition:** a dry island ($h = 0$ on land), or optionally **prefilled**, with every
  closed depression full to its spill level (§3.8).

Integrating the PDE over the land region $\Omega$ gives the global budget that the discrete
scheme reproduces exactly (§2.7):

$$
\frac{d}{dt}\int_\Omega h\,dA \;=\; \underbrace{\int_\Omega R\,dA}_{Q_{\text{in}}} \;-\; \underbrace{\oint_{\partial\Omega} \mathbf q\cdot\hat{\mathbf n}\,dl}_{Q_{\text{out}}\ \text{(to the sea)}} .
$$

---

## 2. Spatial discretization

### 2.1 The mesh

The domain is covered by an irregular triangular mesh. A ring of points is pinned on the
rim, the interior is filled by Poisson-disk sampling (no two points closer than $r$) and then
Lloyd-relaxed, and the result is Delaunay-triangulated (DECISIONS §1). The motivation is
**isotropy**. The classic grid flow-routing schemes, such as "D8" (flow to the steepest of the
8 neighbours), only allow flow directions that are multiples of 45°, which imprints visible
grid artefacts on river networks. An irregular, nearly isotropic mesh has no preferred
direction.

![Mesh geometry](images/scheme-mesh-geometry.png)

*Figure 1. (a) A patch of a real mesh: Delaunay triangles (grey), with the Voronoi cells
(blue) that serve as control volumes. Lloyd relaxation makes the cells close to regular
hexagons. (b) The geometry behind one edge's weight (§2.3).*

### 2.2 Finite volumes on the Voronoi dual

Unknowns live on **vertices**. Each vertex $i$ owns its **Voronoi cell** $V_i$: the set of
points closer to $x_i$ than to any other vertex. The cell has area $A_i$, and $h_i$ is the
cell-average depth. Integrate the PDE over $V_i$ and apply the divergence theorem:

$$
A_i\frac{dh_i}{dt} = \oint_{\partial V_i} K\,\nabla\eta\cdot\hat{\mathbf n}\,dl + A_i R_i
= \sum_{j\sim i}\int_{\text{face}_{ij}} K\,\nabla\eta\cdot\hat{\mathbf n}\,dl + A_i R_i .
$$

Each cell boundary is made of straight faces, one per Delaunay neighbour $j$. The key
geometric fact is that **the Voronoi face between $i$ and $j$ lies on the perpendicular
bisector of the edge $x_ix_j$**. The face normal is therefore exactly the edge direction, and
the normal derivative across the face is approximated to second order at the face midpoint by
the two-point difference

$$
\nabla\eta\cdot\hat{\mathbf n}\big|_{\text{face}} \approx \frac{\eta_j - \eta_i}{d_{ij}} .
$$

This is the **two-point flux approximation (TPFA)**. On a general polygonal mesh the face
normal and the line joining the two cell centres are not parallel, and TPFA is then
inconsistent. The Delaunay/Voronoi pair is precisely the mesh for which it is consistent.
Multiplying by the face length $L_{ij}$ and a single conductance $K_{ij}$ per edge gives the
semi-discrete scheme

$$
\boxed{\;\frac{dh_i}{dt} = \frac{1}{A_i}\sum_{j\sim i} w_{ij}\,K_{ij}\,(\eta_j - \eta_i) \;+\; R_i,
\qquad w_{ij} = \frac{L_{ij}}{d_{ij}} .\;}
$$

The term $F_{ij} = w_{ij}K_{ij}(\eta_j - \eta_i)$, in m³/s, is the volume flux from cell $j$
into cell $i$. The weights $w_{ij}$ and areas $A_i$ depend only on geometry, so they are
computed once and cached with the mesh (Tier A). Only $K_{ij}$ changes from step to step.

### 2.3 The cotangent weight

$w_{ij}$ has a neat closed form. Let the two triangles sharing edge $ij$ have angles $\alpha$
and $\beta$ at their vertices opposite the edge (Figure 1b). The Voronoi vertices at the two
ends of the face are the **circumcentres** $c_1, c_2$ of those triangles, and both lie on the
perpendicular bisector of $x_ix_j$.

By the inscribed-angle theorem, the chord $x_ix_j$ subtends a central angle $2\alpha$ at
$c_1$. If $\rho$ is the circumradius, the half-chord is $d_{ij}/2 = \rho\sin\alpha$, and the
distance from $c_1$ to the chord is $\rho\cos\alpha = \tfrac{d_{ij}}{2}\cot\alpha$. The same
holds on the other side with $\beta$. The face length is the sum of the two:

$$
L_{ij} = \frac{d_{ij}}{2}(\cot\alpha + \cot\beta)
\quad\Longrightarrow\quad
\boxed{w_{ij} = \frac{\cot\alpha + \cot\beta}{2}} .
$$

The distances are signed. If $\alpha > 90°$, then $c_1$ falls on the far side of the edge and
contributes negatively. The weights are computed by exactly this formula in
`hydrosim/mesh/geometry.py:edge_weights`. Their properties:

- **Symmetric:** $w_{ij} = w_{ji}$.
- **Non-negative on a Delaunay mesh.** Writing
  $\cot\alpha + \cot\beta = \sin(\alpha+\beta)/(\sin\alpha\,\sin\beta)$, this is $\ge 0$
  exactly when $\alpha + \beta \le \pi$. That is the Delaunay empty-circumcircle condition.
  Non-negative weights are what make the discrete operator satisfy a maximum principle (§3.2).
  Here Lloyd relaxation makes the triangles nearly equilateral, so $w \approx 1/\sqrt3$.
- **Annihilates constants:** $\sum_j w_{ij}(\eta_j - \eta_i) = 0$ when $\eta$ is uniform,
  trivially by construction. (This is checked, but because it holds whatever the weights are,
  the formula itself has a separate closed-form test.)
- **The same as linear finite elements.** For piecewise-linear (P1) basis functions $\phi_i$,
  $\int\nabla\phi_i\cdot\nabla\phi_j\,dA = -\tfrac12(\cot\alpha+\cot\beta)$. The finite-volume
  operator here is therefore exactly the P1 finite-element stiffness matrix. The two methods
  differ only in using the Voronoi area $A_i$ as a lumped mass. This "cotangent Laplacian" is
  the standard discrete Laplacian of computer graphics and discrete differential geometry.

### 2.4 Writing fluxes in $\eta$: well-balancedness

Note that the fluxes use differences of $\eta$, not of $h$. A common alternative splits the
pressure and bed terms, writing a flux in $\nabla h$ plus a separate bed-slope source in
$\nabla z$. In that formulation, the two discrete pieces cancel exactly for a lake at rest
only if they are discretized in carefully matched ways. Get it wrong and a perfectly still
lake over a bumpy bed generates spurious currents.

With fluxes in $\eta$ the property is automatic: if $\eta_i = \eta_j$ then $F_{ij} = 0$ exactly,
for any $K$ and any bed. Schemes with this property are called **well-balanced**, and it is one
of the acceptance tests for the solver (`tests/test_stepper.py::test_well_balanced_lake_at_rest`).

**A floating-point subtlety: we store $h$, not $\eta$.** In exact arithmetic it makes no
difference which of $h$ and $\eta = z + h$ is the state variable. In floating point it does:

- **Storing $\eta$** loses information. With $\eta \sim 10^3$ m, one unit in the last place
  is $\sim 10^{-13}$ m, and every update rounds to that grid. Over many steps this rounding
  becomes a **mass** error that grows steadily: $6\times10^{-12}$ relative per simulated hour
  was measured.
- **Storing $h$** keeps mass exact to roundoff, about $10^{-14}$ per thousand steps. The price
  is that $\eta = z + h$ is recomputed each step and rounds to within ~1 ulp of a level
  surface. A lake at rest therefore carries a spurious flux of order $wK\,\cdot$ulp($\eta$),
  which is bounded and does not accumulate.

The project chose $h$: mass is the quantity whose error grows over time (`hydrosim/hydro/stepper.py`
module docstring).

### 2.5 The edge conductance $K_{ij}$

Each edge gets **one** conductance, evaluated from the two endpoint states
(`hydrosim/hydro/conductance.py`):

$$
K_{ij} = \min\!\left(\frac{f\!\left(h_{\text{up}}\right)^{5/3}}{n\sqrt{\max(S_{ij},\varepsilon)}},\;K_{\max}\right),
\qquad S_{ij} = \frac{\lvert\eta_i - \eta_j\rvert}{d_{ij}},
\qquad h_{\text{up}} = \begin{cases} h_i & \eta_i > \eta_j\\ h_j & \eta_j > \eta_i\end{cases}
$$

The pieces:

- **Upwind depth.** Water flows from high $\eta$ to low $\eta$, and the depth that conducts is
  the *donor's* depth. This is the same idea as upwinding in advection schemes, and it has a
  direct physical meaning: **a dry cell can receive water but never donate it**, since
  $h_{\text{up}} = 0 \Rightarrow K = 0$. A centred average $\tfrac12(h_i + h_j)$ would let a dry
  cell on a hillside "leak" water it doesn't have. On an exact tie, $h_{\text{up}} = \max(h_i, h_j)$.
  That rule is symmetric in $i, j$, so it doesn't matter which way round the edge is visited.
- **One $K$ per edge, symmetric bit for bit.** $K_{ij} = K_{ji}$ exactly, so
  $F_{ij} = -F_{ji}$ exactly: whatever leaves cell $j$ arrives in cell $i$. This
  **antisymmetry is what makes the scheme conservative** (§2.7).
- **Depth floor $f$** (DECISIONS §2). This is a numerical safeguard against films a fraction of
  a millimetre thick, not physics. The modes are `none`, `hard` ($f = 0$ below $h_{\min}$),
  and the default `ramp`, $f(h) = h\cdot\mathrm{smoothstep}(h/h_{\min})$, which equals $h$
  above $h_{\min} = 1$ mm and tapers smoothly to zero below it.
- **Slope floor $\varepsilon = 10^{-12}$** only prevents division by zero on an exact tie. There
  $\eta_i = \eta_j$, so the flux is zero whatever $K$ is.

### 2.6 The $K_{\max}$ cap: a deliberate modelling choice

Without a cap, the conductance over a lake carrying throughflow is enormous. Solve $S = q/K$
together with Manning's $K$ for a 10 m deep lake carrying $q = 0.5$ m²/s:

$$
S = \left(\frac{qn}{h^{5/3}}\right)^2 \approx 1.4\times10^{-7},
\qquad K = q/S \approx 3.5\times10^{6}\ \text{m}^2/\text{s}.
$$

The explicit timestep needed for that (§3.2) is of order **milliseconds**, against seconds
elsewhere. One lake would make the whole simulation roughly a thousand times slower.

The cap replaces this with $K \le K_{\max} = 5000$ m²/s. That is acceptable because **the
diffusive wave is not a valid description of a lake anyway**. Real lakes level themselves by
gravity waves travelling at $\sqrt{gh}$, an inertial process the model has dropped. The cap
substitutes one non-physical leveling rate (infinitely fast) for another (finite), and its
cost can be stated and measured:

- **Lake tilt.** A lake carrying throughflow $q$ needs slope $S = q/K_{\max}$, so a lake of
  length $L$ tilts by $\Delta\eta \approx qL/K_{\max}$. At the defaults that is ~0.1 m across a
  2.5 km lake on analytic terrain, and 0.3–1.3 m on the real terrain's largest lakes,
  against ~1 km of relief.
- **Leveling time** is $\sim L^2/K_{\max}$, about 20 min for $L = 2.5$ km. (A real gravity wave
  would take $L/\sqrt{gh} \approx 4$ min at 10 m depth.)
- **Convergence.** Sweeping $K_{\max}$ from 750 to 50,000 (Figure 4) shows lake levels converging
  roughly as $1/K_{\max}$, with the hydrographs identical until the lake spills. Details are in
  §3.6.

A cap that acted through a slope floor alone ($\sqrt{\max(S,S_0)}$) was rejected. It makes the
effective maximum grow as $h^{5/3}$, so deep lakes would get stiffer the deeper they are
(DECISIONS §2). The dashed line in Figure 2 marks where the cap takes over:
$S = \big(h^{5/3}/(nK_{\max})\big)^2$.

![Conductance regimes](images/scheme-conductance.png)

*Figure 2. Edge conductance $K$ against upwind depth and surface slope, at the default $n$
and $K_{\max}$. Thin hillslope films conduct at $K \lesssim 1$ m²/s, river channels at
$\sim10^3$, and anything deep and nearly flat is capped. The ten-decade spread is what a
single explicit timestep has to accommodate.*

### 2.7 The ocean partition and the discrete budget

Before a run, a flood fill from the rim marks every vertex with $z < \eta_{\text{sea}}$ that is
connected to the rim as **Dirichlet** (ocean) (`hydrosim/hydro/partition.py`). Ocean vertices
hold $\eta = \eta_{\text{sea}}$ exactly and are never updated. Edges with both ends in the ocean
are masked out, and everything else is **active**. This is not just bookkeeping: removing the
deep, flat ocean from the solve is essential, because it would otherwise be the stiffest region
in the domain (§3.5).

Now sum $A_i\,dh_i/dt$ over active cells. Every edge between two active cells contributes
$F_{ij} + F_{ji} = 0$, so only the edges that cross into the ocean survive:

$$
\frac{d}{dt}\sum_{i\,\text{active}} A_i h_i = \underbrace{\sum_{i\,\text{active}} A_i R_i}_{Q_{\text{in}}}
\;-\; \underbrace{\sum_{k\,\text{ocean}}\ \sum_{j\sim k} F_{kj}}_{Q_{\text{out}}} .
$$

This is the exact discrete analogue of the continuous budget in §1.5. It survives the time
discretization unchanged (§3.4), which is why mass closes to roundoff. The solver computes
$Q_{\text{out}}$ from the edge fluxes themselves rather than inferring it from the change in
storage, so the mass check is an independent test, not a tautology.

### 2.8 The semi-discrete system

Collecting everything, the active depths obey a nonlinear system of ODEs:

$$
\frac{d\mathbf h}{dt} = \mathsf A^{-1}\,\mathsf L\big[K(\mathbf h)\big]\,\boldsymbol\eta + \mathbf R,
\qquad
\mathsf L_{ij} = w_{ij}K_{ij}\ (j\ne i),\quad \mathsf L_{ii} = -\textstyle\sum_j w_{ij}K_{ij},
$$

Here $\mathsf A = \mathrm{diag}(A_i)$, and $\mathsf L$ is a **weighted graph Laplacian** on the
mesh's edge graph: symmetric, with non-negative off-diagonals, and negative semidefinite. The
sparsity pattern of $\mathsf L$ is fixed for the life of the mesh, and only its values
$w_{ij}K_{ij}$ are refreshed each step (PLAN §4's separation of assembly from coefficient
evaluation).

---

## 3. Time integration and numerics

### 3.1 Forward Euler with a global adaptive step

The ODE system is advanced with **explicit forward Euler**. Each substep proceeds as follows
(`hydrosim/hydro/stepper.py`):

```
η   = z + h                            (ocean pinned to sea level)
K,v = edge_conductance(η, h)           (§2.5; v = Manning speed per edge)
dt  = min( c · min_i A_i / Σ_j w_ij K_ij        diffusive bound      §3.2
           c · min_edges d_ij / v_ij             advective bound      §3.3
           t_ramp / 10   (only during the rain onset ramp)
           time remaining to the next frame )
F_ij = w_ij K_ij (η_j − η_i) · α_donor          positivity limiter    §3.4
h_i += dt · ( Σ_j F_ij / A_i + R_i )
```

$dt$ is recomputed at **every** substep, because the stiffest cell moves as water redistributes.
Substeps are shortened as needed to land exactly on the recording frame times (every
10 simulated minutes by default). That means the result is recorded at clean times, and any
frame is a valid restart point.

Why forward Euler, and not something "better"? PLAN §2 puts an honest transient first.
Implicit and semi-implicit schemes allow much larger steps, but they do so by damping exactly
the fast dynamics this project wants to watch, such as wet/dry fronts. They would also need
their own front-speed cap to keep fronts honest, so they gain little here (DECISIONS §3).
Forward Euler is first-order accurate, but as §3.5 shows, the steps that stability forces
are already far smaller than any timescale of interest.

### 3.2 Diffusive stability: the maximum principle

Freeze $K$ over one step and write the update for one cell, separating the $h$ and $z$ parts of $\eta$:

$$
h_i^{n+1} = \Big(1 - \tfrac{\Delta t}{A_i}\textstyle\sum_j w_{ij}K_{ij}\Big)\,h_i^n
\;+\; \tfrac{\Delta t}{A_i}\textstyle\sum_j w_{ij}K_{ij}\,h_j^n
\;+\;(\text{bed and rain terms, independent of } h).
$$

The new value is a weighted combination of the old values in the cell and its neighbours. The
neighbour weights are non-negative because $w_{ij} \ge 0$ (Delaunay, §2.3). If the
self-weight is non-negative as well, that is if

$$
\Delta t \;\le\; \frac{A_i}{\sum_j w_{ij}K_{ij}} \quad\text{for every active } i,
$$

then the update is a **convex combination**. It cannot create new extrema, so oscillations
cannot grow (a **discrete maximum principle**). Equivalently, the iteration matrix is an
M-matrix. The same bound can be reached from the eigenvalues. $\mathsf A^{-1}\mathsf L$ is
similar to the symmetric matrix $\mathsf A^{-1/2}\mathsf L\mathsf A^{-1/2}$, so its eigenvalues
are real, and Gershgorin's theorem confines them to $[-2D_{\max}, 0]$ with
$D_i = \sum_j w_{ij}K_{ij}/A_i$. Forward Euler is stable for $\Delta t \le 2/\lvert\lambda\rvert_{\max}$,
which is guaranteed by $\Delta t \le 1/D_{\max}$. The maximum-principle bound is the stricter of
the two, and it is the one used, with a safety factor $c = 0.5$:

$$
\Delta t_{\text{diff}} = c\,\min_i \frac{A_i}{\sum_j w_{ij}K_{ij}} .
$$

**Connection to the textbook rule.** On a square grid of spacing $\Delta x$, $A = \Delta x^2$ and
there are 4 neighbours with $w = 1$, so the bound is $\Delta x^2/(4K)$. On the hexagonal lattice
that Lloyd relaxation tends towards, $A = \tfrac{\sqrt3}{2}\Delta x^2$ and there are 6 neighbours
with $w = 1/\sqrt3$. The bound is again exactly $\Delta x^2/(4K)$ (DECISIONS §3 and §10).

**Why freezing $K$ is reasonable.** The linearisation of §1.3 shows that perturbations actually
diffuse with $D = K/2$, not $K$, so a bound computed from $K$ has an extra factor of 2 in hand
against the true nonlinear behaviour. Recomputing $K$ every step keeps the frozen-coefficient
picture accurate step by step.

### 3.3 The advective bound

The linearisation also showed that the equation carries kinematic waves at $c = \tfrac53 u$, which
the diffusive bound knows nothing about. On a steep hillslope $K$ is small, about 0.1 m²/s, so
$\Delta t_{\text{diff}}$ can be hours, while water is moving at ~0.5 m/s across 300 m cells. A
second bound enforces a Courant condition per edge:

$$
\Delta t_{\text{adv}} = c\,\min_{\text{edges}} \frac{d_{ij}}{v_{ij}},
\qquad v_{ij} = \frac{f(h_{\text{up}})^{2/3}\sqrt{S_{ij}}}{n}\ \ (\text{uncapped Manning speed}).
$$

At $c = 0.5$ this gives a kinematic Courant number of at most $\tfrac53\cdot0.5 \approx 0.83 < 1$.
It also serves **positivity**. A cell typically drains through several downhill edges at once,
and at $c = 1$ a single step could try to export up to ~1.15× the water the cell holds. At
$c = 0.5$ the worst case is ~0.6× (`stepper.advective_dt` docstring). The two bounds are applied
separately rather than as one combined advection–diffusion criterion. That is a heuristic, but
at any instant one bound is normally slack, and no instability or limiter activity has been
observed at the defaults.

Figure 3 shows the bounds handing over during a run:
- Early on, films are so thin that both bounds exceed a frame, and $dt$ is the frame length.
- The advective bound (~115 s) then takes over as sheet flow develops.
- Once a lake forms ($S\to0$, $K\to K_{\max}$), the diffusive bound drops to ~12 s and binds
  for the rest of the run.

![dt regimes](images/step-5-timeseries-default.png)

*Figure 3. Twelve hours from a dry start on the analytic `cone_pit` terrain at the defaults.
Panels from top: rain in against outflow; storage; relative mass error (≤ 10⁻¹⁵); and the two
dt bounds against the step actually taken. The diffusive bound collapses at ~4.3 h, when the
pit lake forms.*

### 3.4 The positivity limiter

As a backstop, each cell's total outflow in a step is capped at what it holds. If
$O_i = \sum_j w_{ij}K_{ij}\max(\eta_i-\eta_j, 0)$ is cell $i$'s outflow rate, define

$$
\alpha_i = \min\!\left(1,\ \frac{h_iA_i}{\Delta t\,O_i}\right),
$$

and scale **every** flux by the $\alpha$ of its *donor* cell. Both directions of an edge use the
same factor, so $F_{ij} = -F_{ji}$ still holds exactly: the limiter costs no conservation. Rain
is non-negative and inflows are non-negative, so $h^{n+1} \ge 0$ to within roundoff. Depths are
never clamped, since clamping would break exact conservation. With the advective bound at
$c = 0.5$ the limiter essentially never engages (zero limited cells in every QA run at the
defaults). The tier-1 mass test runs at $c = 1$ specifically so that it does.

### 3.5 Stiffness and cost

The step is **global**: the single stiffest cell sets $dt$ for all $N$ cells. With the cap in place,
the stiffest cells are lake cells at $K = K_{\max}$, so

$$
\Delta t \approx c\,\frac{\Delta x^2}{4K_{\max}} \sim \text{a few seconds}
\qquad (\text{measured: } 3.8\ \text{s at } N = 1.4\times10^4),
$$

independent of what the rest of the island is doing. Two consequences follow:

- **Cost $\propto K_{\max}$.** At $N = 1.4\times10^4$, the substeps per simulated day are 3.2k,
  21k and 207k for $K_{\max}$ = 750, 5,000 and 50,000 (Figure 4).
- **Cost $\propto N^2$** at fixed simulated time. Substeps scale as $1/\Delta x^2 \propto N$, and
  each substep costs $O(N)$ (about 30 ns per edge in the numba kernel). At the defaults one
  simulated day costs ~17 s of wall time at $N = 1.4\times10^4$ and ~5 min at $5.5\times10^4$.

This is the quantitative reason for both partitioning out the ocean and capping $K$.
Local time stepping (small steps only in lakes) would remove most of the cost, but it was
ruled out by the design values (PLAN §2).

### 3.6 Accuracy

**In time.** Forward Euler is first-order, so the global error is $O(\Delta t)$. In practice the
stability bounds make $\Delta t$ far smaller than any physical timescale: seconds, against
minutes to hours for runoff, filling and spilling. The one place where $\Delta t$ is set by
something other than stability is the very start of a dry run, when the frame interval binds.
There the result depends slightly on the recording cadence. Changing frames from 2 to 60 min
changes cumulative outflow at 3 h by 0.5%, and the default 10 min is within 0.25% of 2 min
(DECISIONS §3; step-5 QA).

**In space.** The honest summary is "first order, with known biases". In more detail:

- TPFA on a Delaunay–Voronoi mesh has a first-order local truncation error on irregular cells.
  For smooth solutions it is nonetheless known to converge at second order (supraconvergence).
  The solutions here are not smooth, though: they have wet/dry fronts, slope-dependent $K$,
  and the cap.
- **Upwinding $h$ adds numerical diffusion.** In the kinematic regime the upwinded flux is a
  first-order upwind scheme, which smears disturbances with a numerical diffusivity of roughly
  $c\Delta x/2$. Comparing with the physical hydraulic diffusivity $D = q/(2S)$ from §1.3:
  $$\frac{D_{\text{num}}}{D_{\text{phys}}} \approx \frac{5}{3}\,\frac{\Delta x\,S}{h}.$$
  For the river example in §1.2 the ratio is ~0.75, so numerical and physical diffusion are
  comparable. For steep hillslope sheets it is in the hundreds, so the *shape* of the runoff
  response there (how a pulse attenuates) is set by the mesh, not by physics. Wave *speed* and
  all steady-state discharges are unaffected, because those are fixed by conservation and the
  Manning relation.
- **Channels are at least one cell wide.** A river narrower than $\Delta x$ is represented as a
  ~300 m wide sheet. Discharge in m³/s is right, but depth and velocity are underestimated. Lake
  levels also depend on how the spill sill is resolved: the same `cone_lake` lake sits 0.36 m
  higher at $N = 5.5\times10^4$ than at $1.4\times10^4$.
- **Orientation bias** is small. The mesh has no preferred direction, though it carries Lloyd's
  local hexagonal order with grain boundaries.

**The cap, as a modelling error.** The $K_{\max}$ sweeps (DECISIONS §2, step-7 and step-8 QA)
measure what the cap costs:

| terrain | $K_{\max}$ | lake level vs. highest cap | lake tilt | substeps/day |
|---|---|---|---|---|
| `cone_lake` (analytic, 2.5 km lake) | 750 | +0.56 m | 0.66 m | 3.2k |
| | **5,000** | +0.06 m | 0.11 m | 21k |
| | 50,000 | (reference) | 0.02 m | 207k |
| `ridged` (real terrain, largest lakes) | **5,000** | within 0.3–0.4 m of 15,000 | 0.26–1.3 m | 29k |

The tilt is mesh-independent and scales as $qL/K_{\max}$, as §2.6 predicts.

![K_max sweep](images/step-7-kmax-sweep-14k.png)

*Figure 4. The $K_{\max}$ sweep on `cone_lake`, which spills at ~17 h. Panels from top: outflow,
lake level, lake tilt, and the diffusive dt bound. The curves coincide until the spill.
Afterwards a lower cap needs more head to pass the same throughflow, so the lake stands higher
and tilts more, and the dt bound scales as $1/K_{\max}$.*

### 3.7 Conservation in floating point

Because fluxes are antisymmetric and the limiter preserves antisymmetry, the update conserves
mass up to floating-point roundoff, with no leakage from the scheme itself. Measured relative
mass errors are $\lesssim10^{-14}$ over a few thousand substeps, growing slowly to ~$10^{-12}$ after
$2\times10^5$ substeps (§2.4 explains the growth).

Two implementation details protect this property:

- Each cell's net inflow is **summed from the per-edge fluxes**, not computed as the matrix
  product $\mathsf L\boldsymbol\eta$. Written as $\sum_j c_{ij}\eta_j - (\sum_j c_{ij})\eta_i$,
  the matrix form rounds the two sums differently, so it is not exactly zero on a flat surface,
  which would cost well-balancedness.
- The fast numba kernel (`hydrosim/hydro/kernel.py`) reproduces the numpy reference
  **bit for bit**. It sums in the same order and avoids `fastmath`, so every conservation and
  well-balancedness property verified on the reference carries over exactly.

### 3.8 Timescales and steady state

Several very different timescales are in play at once:

| process | timescale | typical value |
|---|---|---|
| explicit step (lake-limited) | $c\,\Delta x^2/(4K_{\max})$ | seconds |
| runoff reaching the coast | hillslope length / $u$ | hours |
| lake leveling under the cap | $L^2/K_{\max}$ | minutes–hours |
| a lake rising to the head its throughflow needs | storage / outflow sensitivity | ~20 h on large lakes |
| closed basins filling from rain alone | basin volume / inflow | **weeks** on `ridged` terrain |

The last row is why **prefill** exists (DECISIONS §8). A priority flood inward from the ocean
computes each depression's spill level, and lakes start full to it. Rivers still spin up from
dry. From a prefilled start, real terrain reaches steady state in 83–120 simulated hours. A
dry start had not done so after 240 h.

**Steady state** is declared by the global mass balance $\lvert\Delta I - \Delta O\rvert/\Delta I < 10^{-3}$,
with $\Delta I$ and $\Delta O$ the rain input and ocean outflow accumulated over a ~1 h window. Across
the open-basin test runs this never fired before the depth field had actually settled. A closed
basin that is still filling correctly never satisfies it.

![Steady state on real terrain](images/step-8-ridged-prefill-steady.png)

*Figure 5. Real (`ridged`) terrain at steady state, 120.5 h after a prefilled start: lakes
linked to the coast by channels. Inset: rain in and outflow converge, and the mass error is
$3\times10^{-13}$.*

---

## 4. Verification

The properties claimed above are each pinned by a test or a QA experiment. Tier-1 tests are a
build step's acceptance criteria and tier-2 tests check formulas in closed form (CLAUDE.md,
"Testing philosophy").

| property | where it is checked |
|---|---|
| operator annihilates constants; Voronoi areas sum to the domain | `tests/test_mesh.py` |
| cotangent weight and cell area formulas, on hand-computable triangles | `tests/test_geometry.py` |
| Manning $K$ closed form; upwind donor depth; cap; symmetric tie rule; floor applied before the $5/3$ power | `tests/test_conductance.py` |
| mass conservation to roundoff (with the limiter engaged) | `test_stepper.py::test_mass_conservation` |
| well-balanced: lake at rest, and a flat fully wet surface, give zero flux | `test_stepper.py::test_well_balanced_*` |
| both dt bounds, the limiter, and flux direction, in closed form | `test_stepper.py::test_*_closed_form` |
| positivity; determinism; bit-identical resume from a checkpoint | `test_stepper.py` |
| numba kernel ≡ numpy reference, bit for bit | `tests/test_kernel.py` |
| $K_{\max}$ convergence; mesh resolution; steady-state criteria | QA write-ups in `.claude/notes/step-{5,7,8}-qa.md` |

---

## Appendix A: parameters and defaults

| parameter | default | role | where |
|---|---|---|---|
| `manning_n` | 0.035 s m$^{-1/3}$ | bed roughness | §1.2, §2.5 |
| `K_max` | 5,000 m²/s | conductance cap | §2.6, §3.5 |
| `floor_mode`, `h_min` | `ramp`, 1 mm | depth floor on $h_{\text{up}}$ | §2.5 |
| `cfl` ($c$) | 0.5 | safety factor on both dt bounds | §3.2, §3.3 |
| `rain_mm_hr` ($R_0$) | 10 mm/hr | domain-mean rain | §1.5 |
| `rain_ramp_s` | 600 s | rain onset ramp; dt ≤ ramp/10 during it | §3.1 |
| `prefill` | off | start with depressions full | §3.8 |
| mesh spacing $r$, radius $R$ | 300 m, 25 km | resolution, domain | §2.1 |
| $\varepsilon$ (slope floor) | $10^{-12}$ | avoids 0/0 on exact ties | §2.5 |

## References

- V. M. Ponce, R.-M. Li, D. B. Simons (1978), "Applicability of kinematic and diffusion
  models", *J. Hydraulics Division ASCE* 104(3), 353–360. The validity criteria behind §1.2.
- M. Meyer, M. Desbrun, P. Schröder, A. H. Barr (2003), "Discrete differential-geometry
  operators for triangulated 2-manifolds". The cotangent Laplacian and Voronoi areas of §2.3.
- R. Eymard, T. Gallouët, R. Herbin (2000), "Finite volume methods", *Handbook of Numerical
  Analysis* VII. TPFA on admissible (Voronoi) meshes and its convergence, §2.2 and §3.6.

Figures 1 and 2 are regenerated by `uv run python scripts/doc_figures.py`. Figures 3–5 are copied
from the build-step QA records in `.claude/notes/images/`.
