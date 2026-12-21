"""Fail an image build unless Blender can import the installed runtime."""

from __future__ import annotations

import os

import bpy
import warp
from infinigen.OcMesher.ocmesher import __version__ as ocmesher_version
from infinigen.terrain import marching_cubes

import perpetua

assert perpetua.__package__ == "perpetua"
assert warp.__version__ == os.environ["PERPETUA_EXPECTED_WARP_VERSION"]
required_addons = {
    "bl_ext.blender_org.antlandscape",
    "bl_ext.blender_org.extra_mesh_objects",
    "bl_ext.blender_org.real_snow",
}
for addon in sorted(required_addons):
    assert bpy.ops.preferences.addon_enable(module=addon) == {"FINISHED"}
enabled_addons = set(bpy.context.preferences.addons.keys())
assert required_addons <= enabled_addons, (required_addons, enabled_addons)
assert ocmesher_version == "2.0"
assert hasattr(marching_cubes, "LutProvider")
