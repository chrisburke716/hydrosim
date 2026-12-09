#!/usr/bin/env python3
"""Interactive scrub viewer for a recorded run (build step 6, DECISIONS #7).

Builds mesh -> terrain -> partition from the same flags as hydro_run.py, opens or
resumes the recorded run for that parameter set (runs/<run_key>/), and shows it:
the slider scrubs recorded frames; "run" advances the simulation one frame per render
tick (appending to the recording); "follow live" pins the view to the newest frame.
Dragging the slider off the head unpins it. --replay shows the recording without
simulating (it must already exist); --screenshot renders one frame off-screen.
--until-steady pauses the live run at the first steady frame (steady.first_steady,
as hydro_run.py --until-steady); --t-end-hr stays a cap. Keys: see viz/viewer.py.
The "accumulation" and "catchments" checkboxes (build step 9) compare the frame with
the accumulation diagnostic (hydrosim.diagnostics.accumulation); --overlay and
--catchments start with them on (e.g. for --screenshot).
"""
import argparse
import dataclasses

import numpy as np

from hydrosim.config import (
    HydroConfig,
    MeshConfig,
    PartitionConfig,
    RecordConfig,
    TerrainConfig,
)
from hydrosim.diagnostics import accumulation as acc
from hydrosim.hydro import steady
from hydrosim.hydro.partition import build_partition
from hydrosim.hydro.rain import UniformRain, mm_per_hr_to_m_per_s
from hydrosim.mesh.state import build_mesh
from hydrosim.record import Recording, open_run, run_key
from hydrosim.terrain.state import build_terrain
from hydrosim.hydro.stepper import Problem
from hydrosim.viz.viewer import Analysis, Viewer

CONFIG_CLASSES = (TerrainConfig, PartitionConfig, HydroConfig)


def build_analysis(problem: Problem, hydro: HydroConfig, recording: Recording,
                   channel_area: float) -> Analysis:
    """The viewer's step-9 data: accumulation built once, and a per-frame callable
    comparing recorded frame k against it."""
    state = acc.build_accumulation(problem, mm_per_hr_to_m_per_s(hydro.rain_mm_hr))

    def frame(k: int):
        h = np.where(problem.dirichlet, problem.sea_level - problem.z, 0.0)
        h[problem.active_idx] = recording.h[k]
        cmp = acc.compare_frame(problem, hydro, state, h, channel_area)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = cmp.catch_out / cmp.catch_in
        return cmp.flow, ratio, cmp.channel_within

    return Analysis(
        a=state.a, area=state.area, channel_area=channel_area, lake=state.basins >= 0,
        catchments=state.catchments, outlets=state.outlets, frame=frame,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrub/live viewer for a recorded run")
    parser.add_argument("--seed", type=int, default=0, help="mesh seed")
    parser.add_argument("--r", type=float, default=300.0)
    parser.add_argument("--R", type=float, default=25_000.0)
    # One flag per config field, as in hydro_run.py, so both scripts key the same run.
    for cls in CONFIG_CLASSES:
        for field in dataclasses.fields(cls):
            flag = "--" + field.name.replace("_", "-")
            if isinstance(field.default, bool):  # type=bool would parse "False" as True
                parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
            else:
                parser.add_argument(flag, type=type(field.default), default=field.default)
    parser.add_argument("--frame-min", type=float, default=10.0)
    parser.add_argument("--runs-root", type=str, default=RecordConfig.root)
    parser.add_argument("--t-end-hr", type=float, default=None, help="stop advancing here")
    parser.add_argument("--exag", type=float, default=10.0, help="vertical exaggeration")
    parser.add_argument("--replay", action="store_true", help="view only, don't simulate")
    parser.add_argument("--until-steady", action="store_true",
                        help="pause the live run at the first steady frame")
    parser.add_argument("--steady-criterion", choices=steady.CRITERIA, default=steady.DEFAULT_CRITERION)
    parser.add_argument("--steady-tol", type=float, default=steady.DEFAULT_TOL)
    parser.add_argument("--screenshot", type=str, default=None, help="PNG path (off-screen)")
    parser.add_argument("--frame", type=int, default=None, help="frame for --screenshot")
    parser.add_argument("--overlay", action="store_true", help="start with the accumulation overlay on")
    parser.add_argument("--catchments", action="store_true", help="start with catchment colours on")
    parser.add_argument("--channel-km2", type=float, default=1.0,
                        help="drainage area where the accumulation overlay starts to show")
    args = parser.parse_args()

    def config_of(cls):
        return cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(cls)})

    mesh = build_mesh(MeshConfig(mesh_seed=args.seed, r=args.r, R=args.R))
    terrain = build_terrain(mesh, config_of(TerrainConfig))
    partition = build_partition(mesh, terrain, config_of(PartitionConfig))
    hydro = config_of(HydroConfig)
    rain = UniformRain(hydro.rain_mm_hr, hydro.rain_ramp_s)
    record = RecordConfig(frame_interval_s=args.frame_min * 60.0, root=args.runs_root)

    sim = recorder = None
    if args.replay or args.screenshot:
        run_dir = f"{record.root}/{run_key(partition, hydro, rain, record.frame_interval_s)}"
    else:
        sim, recorder = open_run(mesh, terrain, partition, hydro, rain, record)
        run_dir = recorder.run_dir
    recording = Recording(run_dir)
    print(f"{run_dir}: {recording.n_frames} frames, t = 0 .. "
          f"{(recording.n_frames - 1) * recording.frame_interval / 3600:.2f} h")

    t_end = None if args.t_end_hr is None else args.t_end_hr * 3600.0
    stop = None
    if args.until_steady:
        rain_m_s = mm_per_hr_to_m_per_s(hydro.rain_mm_hr)

        def stop(rec: Recording) -> int | None:
            return steady.first_steady(
                rec.scalars, rec.frame_interval, rain_m_s, args.steady_criterion, args.steady_tol
            )

    # The step-9 analysis is optional: if it can't be built (e.g. a vertex with no
    # path to the ocean), still show the run, just without its two checkboxes.
    try:
        analysis = build_analysis(
            Problem.from_tiers(mesh, terrain, partition), hydro, recording, args.channel_km2 * 1e6
        )
    except ValueError as err:
        print(f"accumulation analysis unavailable: {err}")
        analysis = None
    viewer = Viewer(
        mesh, recording, sim, recorder, t_end=t_end, exag=args.exag,
        off_screen=args.screenshot is not None, stop=stop,
        analysis=analysis,
        overlay=args.overlay, catchments=args.catchments,
    )
    if args.screenshot:
        viewer.screenshot(args.screenshot, args.frame)
        print(f"Saved {args.screenshot}")
        return
    try:
        viewer.show()
    finally:
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
