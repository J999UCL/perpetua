import numpy as np
import pytest

from perpetua.pipelines.shared.tracking.glass import WarpGlassOcclusion
from perpetua.pipelines.shared.tracking.prepare_glass import is_glass_material


@pytest.mark.parametrize("name", ["shader_window_glass", "shader_window_glass.001", "shader_window_glass.1234"])
def test_known_pane_materials(name):
    assert is_glass_material(name)


@pytest.mark.parametrize("name", ["WindowFactory", "shader_frame_material", "shader_window_glass_blue", "shader_window_glass.abc", "glass"])
def test_other_materials_are_not_panes(name):
    assert not is_glass_material(name)


def test_empty_glass_needs_no_cuda_and_broadcasts_camera_origins(tmp_path):
    path = tmp_path / "glass.npz"
    np.savez(path, vertices=np.empty((0, 3), np.float32), triangles=np.empty((0, 3), np.int32))
    occlusion = WarpGlassOcclusion(path)
    result = occlusion.blocked(np.zeros((2, 4, 3)), np.zeros((2, 1, 3)))
    assert result.shape == (2, 4)
    assert result.dtype == bool
    assert not result.any()
