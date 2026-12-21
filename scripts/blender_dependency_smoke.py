"""Fail an image build if Blender cannot load the compiled terrain stack."""

from __future__ import annotations

import pandas
from landlab import RasterModelGrid
from landlab.components import FlowDirectorSteepest, TransportLengthHillslopeDiffuser

assert tuple(int(part) for part in pandas.__version__.split(".")[:2]) < (3, 0)
grid = RasterModelGrid((4, 4))
grid.add_field("topographic__elevation", [0.0] * 16, at="node")
FlowDirectorSteepest(grid)
TransportLengthHillslopeDiffuser(grid, erodibility=0.001, slope_crit=0.6)
