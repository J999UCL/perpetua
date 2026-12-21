from types import SimpleNamespace

import numpy as np
from shapely.geometry import box

from perpetua.pipelines.indoor.camera.config import SingleRoomSDFAdamConfig
from perpetua.pipelines.indoor.camera.sdf import build_single_room_sdf


class _MeshClearance:
    def signed_clearance(self, points: np.ndarray) -> np.ndarray:
        clearance = np.full(len(points), 0.4, dtype=np.float32)
        centre = np.all(np.isclose(points, (1.0, 1.0, 1.0)), axis=1)
        clearance[centre] = -0.1
        return clearance


def test_single_room_sdf_includes_exact_mesh_clearance() -> None:
    room = SimpleNamespace(
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(2.0, 2.0, 2.0),
    )
    layout = SimpleNamespace(
        furnished_room_ids=("room",),
        room_by_id=lambda room_id: room,
        free_region=lambda room_id: box(0.0, 0.0, 2.0, 2.0),
    )
    extracted = SimpleNamespace(
        layout=layout,
        actor_room_ids=("room",),
        actor_navigation_rooms=(("room",),),
    )

    sdf = build_single_room_sdf(
        extracted,
        SingleRoomSDFAdamConfig(voxel_size_metres=0.5),
        geometry=_MeshClearance(),
    )

    assert sdf.values.shape == (5, 5, 5)
    assert sdf.values[2, 2, 2] == np.float32(-0.1)
    assert sdf.values[2, 2, 1] == np.float32(0.4)
