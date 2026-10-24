"""Scrub viewer over a recorded run, optionally following a live simulation
(docs/HYDROSIM_DECISIONS.md #7). One of the two places PyVista may be imported
(HYDROSIM_PLAN.md #4).

Two surfaces on the one Delaunay triangulation: static terrain (z, coloured by
elevation) and the permanent full-domain water mesh. Per frame only the water's
point heights (eta + offset) and per-point RGBA change -- no retriangulation, the
shoreline advances by the depth -> opacity ramp. Single-threaded: each timer tick
advances the simulation one frame, appends it to the recording and (when following)
draws it. Thread only if the loop visibly stutters (#7). Without a live simulation
(replay) the tick just re-reads the recording every few seconds, so another process
writing the run can be watched.

Keys: Left/Right step one frame (Shift: 10), Home/End (fn+Left/Right on a Mac
keyboard) jump to the first/last frame, End re-following the live head. Up/Down stay pyvista's zoom.
"""
from collections.abc import Callable

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from matplotlib.colors import ListedColormap

from hydrosim.mesh.state import MeshState
from hydrosim.mesh.triangulate import to_pyvista
from hydrosim.record import Recorder, Recording
from hydrosim.hydro.stepper import Simulation

# Depth -> opacity ramp end points (m): fully transparent at or below H_LO, opaque
# from H_HI. H_LO = 3 cm (build step 8) hides the mm-scale rain sheet on hillslopes,
# which at 1 mm tinted the whole island and hid the channels.
H_LO, H_HI = 0.03, 1.0
# Opacity of the shallowest drawn water (h just above H_LO), rising to 1 at H_HI.
# Opacity is per vertex and interpolated across triangles, so a channel one vertex
# wide fades out over its neighbours' triangles; a floor keeps it readable.
ALPHA_MIN = 0.5
_WATER_CMAP = colormaps["Blues"]
# Land colours over [sea_level, max z]: the green -> brown -> white part of
# matplotlib's "terrain" (its blue/cyan low end read as water near the coast).
# Sub-sea beds take _SEABED_COLOR: the opaque ocean hides their tops, but the
# domain's rim wall shows from the side.
_SEABED_COLOR = "#2b3a4a"
TERRAIN_CMAP = ListedColormap(colormaps["terrain"](np.linspace(0.25, 1.0, 256)))


def water_arrays(
    z: np.ndarray,
    h_active: np.ndarray,
    active_idx: np.ndarray,
    dirichlet: np.ndarray,
    sea_level: float,
    h_lo: float = H_LO,
    h_hi: float = H_HI,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-mesh (eta, alpha, log10 h) for one recorded frame.

    h on Dirichlet vertices is sea_level - z (they're never recorded) and eta there
    is exactly sea_level. alpha = clip((log10 h - log10 h_lo) / (log10 h_hi -
    log10 h_lo), 0, 1): 0 when dry, 1 on the ocean (forced, whatever its depth).
    log10 h is -inf where h = 0.
    """
    h = np.where(dirichlet, sea_level - z, 0.0)
    # Clamp: the limiter guarantees h >= 0 only to roundoff, and log10 of a -1e-19
    # would turn alpha into NaN.
    h[active_idx] = np.maximum(h_active, 0.0)
    eta = np.where(dirichlet, sea_level, z + h)
    with np.errstate(divide="ignore"):
        log_h = np.log10(h)
    lo, hi = np.log10(h_lo), np.log10(h_hi)
    alpha = np.clip((log_h - lo) / (hi - lo), 0.0, 1.0)
    alpha[dirichlet] = 1.0
    return eta, alpha, log_h


def _water_rgba(alpha: np.ndarray, alpha_min: float = ALPHA_MIN) -> np.ndarray:
    """uint8 RGBA from the depth ramp alpha: colour darkens with it, opacity is 0
    where dry (alpha = 0) and alpha_min + (1 - alpha_min) * alpha elsewhere."""
    rgba = _WATER_CMAP(0.35 + 0.65 * alpha)
    rgba[:, 3] = np.where(alpha > 0.0, alpha_min + (1.0 - alpha_min) * alpha, 0.0)
    return (rgba * 255).astype(np.uint8)


class Viewer:
    """PyVista window: frame slider, live-run controls, hydrograph, frame readout.

    recording: the run to display (refreshed as frames are appended).
    sim, recorder: optional live run; given both, a timer advances sim one frame per
        tick (while "run" is on, until t_end) and appends to recorder. Either way
        "follow live" pins the view to the newest frame; scrubbing off it unpins.
    exag: vertical exaggeration applied to z and eta for display.
    stop: optional live-run stop rule, recording -> first stopping frame or None
        (e.g. steady.first_steady). Checked after every new frame until it first
        fires; then the run pauses and the frame is reported. Re-ticking "run"
        continues past it.
    """

    def __init__(
        self,
        mesh: MeshState,
        recording: Recording,
        sim: Simulation | None = None,
        recorder: Recorder | None = None,
        t_end: float | None = None,
        exag: float = 10.0,
        off_screen: bool = False,
        stop: Callable[[Recording], int | None] | None = None,
    ) -> None:
        if (sim is None) != (recorder is None):
            raise ValueError("pass both sim and recorder for a live run, or neither")
        self.rec, self.sim, self.recorder = recording, sim, recorder
        self.t_end, self.exag = t_end, exag
        self.stop, self.stop_frame = stop, None
        self.running = sim is not None
        self.follow = True
        self.k = recording.n_frames - 1
        # Lift water above the bed so wet films don't z-fight the terrain; ~1% of the
        # mesh spacing, small next to any relief worth seeing.
        self.offset = 0.01 * mesh.config.r

        self.plotter = pv.Plotter(off_screen=off_screen, window_size=(1400, 900))
        terrain = to_pyvista(mesh.points, mesh.delaunay)
        terrain.points[:, 2] = recording.z * exag
        terrain["z (m)"] = recording.z
        self.plotter.add_mesh(
            terrain, scalars="z (m)", cmap=TERRAIN_CMAP, below_color=_SEABED_COLOR,
            show_scalar_bar=False,
            clim=[recording.sea_level, max(float(recording.z.max()), recording.sea_level + 1.0)],
        )
        self.water = to_pyvista(mesh.points, mesh.delaunay)
        self.water["rgba"] = np.zeros((len(mesh.points), 4), dtype=np.uint8)
        self.plotter.add_mesh(self.water, scalars="rgba", rgba=True, lighting=True)
        self.plotter.enable_depth_peeling()

        self._build_chart()
        self.slider = self.plotter.add_slider_widget(
            self._on_slider, rng=[0, max(self.k, 1)], value=self.k, title="frame",
            fmt="%.0f", interaction_event="always", pointa=(0.1, 0.1), pointb=(0.55, 0.1),
        )
        if sim is not None:
            self.run_button = self.plotter.add_checkbox_button_widget(
                self._on_run, value=True, position=(10, 260), size=30
            )
            self.plotter.add_text("run", position=(48, 264), font_size=10, name="run_label")
        self.follow_button = self.plotter.add_checkbox_button_widget(
            self._on_follow, value=True, position=(10, 220), size=30
        )
        self.plotter.add_text("follow live", position=(48, 224), font_size=10, name="follow_label")
        self.plotter.add_key_event("Left", lambda: self._on_arrow(-1))
        self.plotter.add_key_event("Right", lambda: self._on_arrow(+1))
        self.plotter.add_key_event("Home", lambda: self._goto(0))
        self.plotter.add_key_event("End", self._follow_head)
        self.show_frame(self.k)
        self._check_stop()

    # --- drawing ---------------------------------------------------------------

    def _q_series(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t in h, Q_in, Q_out) frame-averaged from the cumulative integrals."""
        s = self.rec.scalars
        dt = np.diff(s["t"])
        return s["t"][1:] / 3600.0, np.diff(s["cum_in"]) / dt, np.diff(s["cum_out"]) / dt

    def _build_chart(self) -> None:
        self.chart = pv.Chart2D(size=(0.36, 0.3), loc=(0.62, 0.02), x_label="t (h)", y_label="m³/s")
        t, q_in, q_out = self._q_series()
        t, q_in, q_out = (np.append(a, a[-1] if len(a) else 0.0) for a in (t, q_in, q_out))
        self.q_in_line = self.chart.line(t, q_in, color="tab:blue", label="Q_in")
        self.q_out_line = self.chart.line(t, q_out, color="tab:orange", label="Q_out")
        self.marker = self.chart.line([0.0, 0.0], [0.0, 1.0], color="black", style="--")
        self.chart.background_color = (1.0, 1.0, 1.0, 0.7)
        self.plotter.add_chart(self.chart)

    def _update_chart(self) -> None:
        t, q_in, q_out = self._q_series()
        if len(t) == 0:
            return
        self.q_in_line.update(t, q_in)
        self.q_out_line.update(t, q_out)
        top = float(np.nanmax(np.concatenate([q_in, q_out]))) or 1.0
        x = self.rec.scalars["t"][self.k] / 3600.0
        self.marker.update([x, x], [0.0, top])
        self.chart.x_range = [0.0, max(float(t[-1]), 1e-6)]
        self.chart.y_range = [0.0, 1.05 * top]

    def show_frame(self, k: int) -> None:
        """Draw recorded frame k (clamped to the recorded range)."""
        self.k = int(np.clip(k, 0, self.rec.n_frames - 1))
        eta, alpha, _ = water_arrays(
            self.rec.z, self.rec.h[self.k], self.rec.active_idx,
            self.rec.dirichlet, self.rec.sea_level,
        )
        self.water.points[:, 2] = (eta + self.offset) * self.exag
        self.water["rgba"] = _water_rgba(alpha, ALPHA_MIN)
        self.water.Modified()

        s = {name: col[self.k] for name, col in self.rec.scalars.items()}
        s0 = self.rec.scalars["storage"][0]
        scale = max(s["cum_in"], s0)
        err = abs(s["storage"] - s0 - (s["cum_in"] - s["cum_out"])) / scale if scale > 0 else 0.0
        head = self.rec.n_frames - 1
        self.plotter.add_text(
            f"frame {self.k}/{head}   t = {s['t'] / 3600:.2f} h\n"
            f"storage {s['storage']:.4g} m³   mass err {err:.1e}\n"
            f"max dh/dt {s['max_dhdt']:.2e} m/s   dq_rel {s['dq_rel']:.2e} / frame, "
            f"{s['dq_rel_window']:.2e} / ~1 h",
            position="upper_left", font_size=10, name="info",
        )
        self._update_chart()

    # --- callbacks -------------------------------------------------------------

    def _on_slider(self, value: float) -> None:
        self._goto(round(value), from_slider=True)

    def _goto(self, k: int, from_slider: bool = False) -> None:
        """Show frame k (clamped: with one frame the slider range is padded to
        [0, 1]); leaving the head unpins "follow live"."""
        k = int(np.clip(k, 0, self.rec.n_frames - 1))
        if k == self.k:
            return
        if k != self.rec.n_frames - 1:
            self.follow = False
            self.follow_button.GetRepresentation().SetState(0)  # keep the box in sync
        if not from_slider:
            self._set_slider(k)
        self.show_frame(k)
        self.plotter.render()

    def _on_arrow(self, direction: int) -> None:
        step = 10 if self.plotter.iren.interactor.GetShiftKey() else 1
        self._goto(self.k + direction * step)

    def _check_stop(self) -> None:
        """Pause the live run the first time the stop rule fires."""
        if self.stop is None or self.stop_frame is not None:
            return
        k = self.stop(self.rec)
        if k is None:
            return
        self.stop_frame = k
        if self.sim is not None:
            self.running = False
            self.run_button.GetRepresentation().SetState(0)
        t = self.rec.scalars["t"][k] / 3600.0
        self.plotter.add_text(
            f"steady at frame {k}, t = {t:.2f} h" + (" (run paused)" if self.sim else ""),
            position="upper_right",
            font_size=10, name="stop",
        )

    def _on_run(self, state: bool) -> None:
        self.running = state

    def _on_follow(self, state: bool) -> None:
        self.follow = state
        if state:
            self.plotter.remove_actor("head")
            self._set_slider(self.rec.n_frames - 1)
            self.show_frame(self.rec.n_frames - 1)

    def _follow_head(self) -> None:
        self.follow_button.GetRepresentation().SetState(1)
        self._on_follow(True)
        self.plotter.render()

    def _set_slider(self, k: int) -> None:
        rep = self.slider.GetRepresentation()
        rep.SetMaximumValue(max(self.rec.n_frames - 1, 1))
        rep.SetValue(k)

    def tick(self, _step: int = 0) -> None:
        """Live: advance the run one frame (if running and before t_end). Then, live
        or replay, pick up any new frames on disk and, when following, draw the head."""
        if self.sim is not None:
            if not self.running:
                return
            if self.t_end is not None and self.sim.t >= self.t_end - 1e-9:
                return
            self.recorder.append(self.sim.advance(), self.sim.checkpoint())
        old = self.rec.n_frames
        n = self.rec.refresh()
        if n == old:
            return
        self._check_stop()
        self._set_slider(n - 1 if self.follow else self.k)
        if self.follow:
            self.show_frame(n - 1)
        else:
            t_head = self.rec.scalars["t"][-1]
            self.plotter.add_text(
                f"head: frame {n - 1}  t = {t_head / 3600:.2f} h", position="lower_right",
                font_size=9, name="head",
            )
        self.plotter.render()

    # --- entry points ----------------------------------------------------------

    def _camera(self) -> None:
        self.plotter.view_isometric()
        self.plotter.camera.elevation = -10
        self.plotter.reset_camera()
        self.plotter.camera.zoom(1.5)

    def show(self) -> None:
        """Open the interactive window (blocks until closed)."""
        self._camera()
        # Live: a short tick, since the frame's own substeps dominate (>= ~15 ms) and an
        # idle (paused) tick is a no-op; replay: poll the files every 2 s.
        tick_ms = 20 if self.sim is not None else 2000
        self.plotter.add_timer_event(max_steps=10**9, duration=tick_ms, callback=self.tick)
        self.plotter.show()

    def screenshot(self, path: str, k: int | None = None) -> None:
        """Render frame k (default the head) off-screen to a PNG."""
        k = self.rec.n_frames - 1 if k is None else k
        self._set_slider(k)
        self.show_frame(k)
        self._camera()
        self.plotter.screenshot(path)
