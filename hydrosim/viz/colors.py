"""Colours shared by the viewer and the QA scripts, so a catchment is the same colour
in the viewer as in scripts/accumulation_compare.py's map. No PyVista import here:
scripts can use these without pulling in the renderer.
"""
from matplotlib import colormaps
from matplotlib.colors import to_hex

# The largest catchments, in descending-area order (accumulation.catchments labels
# 0..9): matplotlib's tab10, the standard 10-way qualitative palette.
CATCHMENT_COLORS = tuple(to_hex(c) for c in colormaps["tab10"].colors)
# Every smaller catchment (mostly the coastal strips one ocean vertex wide).
REMAINDER_COLOR = "#d9d9d9"
# Sub-sea beds: the viewer's terrain below sea level, and the Dirichlet ocean in
# catchment maps (every active vertex, endorheic floors included, keeps its
# catchment colour -- it belongs to one).
SEABED_COLOR = "#2b3a4a"
N_TOP_CATCHMENTS = len(CATCHMENT_COLORS)
