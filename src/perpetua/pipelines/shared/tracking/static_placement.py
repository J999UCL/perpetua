"""Place sampled camera pixels on their supporting static mesh triangles."""

from __future__ import annotations

import json

import numpy as np

from .geometry import c2w_to_w2c
from .types import DescriptorKind, DescriptorTable, PointCategory

_KERNELS = {}


def _kernel(wp):
    if wp in _KERNELS:
        return _KERNELS[wp]

    @wp.kernel
    def intersect(
        mesh_ids: wp.array(dtype=wp.uint64),
        directions: wp.array(dtype=wp.vec3),
        origin: wp.vec3,
        faces: wp.array(dtype=wp.int32),
        weights: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        faces[i] = -1
        if mesh_ids[i] == wp.uint64(0):
            return
        hit = wp.mesh_query_ray(mesh_ids[i], origin, directions[i], 1.0e10)
        if hit.result:
            faces[i] = hit.face
            weights[i] = wp.vec3(hit.u, hit.v, 1.0 - hit.u - hit.v)

    _KERNELS[wp] = intersect
    return intersect


class WarpStaticPlacement:
    """Reuse visibility's object BVHs; no depth-derived positions or new BVHs."""

    @classmethod
    def from_paths(cls, paths, config, windows=None, *, surface_sequence=None):
        from .ray_scene import RayScene
        from .ray_visibility import WarpRayVisibility
        from .windows import WarpWindowOcclusion

        if windows is None and paths.scene_layout_path is not None:
            windows = WarpWindowOcclusion(paths.scene_layout_path, device=config.device)
        preprocess = json.loads((paths.render_root / "render_preprocess.json").read_text())
        # Candidate targets are not known yet. Build once for all render-visible
        # static meshes, then reuse those BVHs throughout frame evaluation.
        scene = RayScene(
            paths.scene_path, preprocess, config.start_frame,
            np.full(3, -np.inf), np.full(3, np.inf), surface_sequence=surface_sequence,
        )
        visibility = WarpRayVisibility(
            scene.static_meshes, scene.dynamic_vertices, scene.dynamic_triangles,
            device=config.device, windows=windows,
        )
        return cls(visibility, scene)

    def __init__(self, ray_visibility, ray_scene):
        self.ray_visibility = ray_visibility
        self.ray_scene = ray_scene
        self.wp = ray_visibility.wp
        self.device = ray_visibility.device
        self.kernel = _kernel(self.wp)
        self.meshes = {
            name: (mesh.id, vertices, triangles)
            for name, mesh, (vertices, triangles) in zip(
                ray_scene.static_mesh_names, ray_visibility.static_meshes,
                ray_scene.static_meshes, strict=True
            )
        }

    def sample(self, pixels_xy, names, camera_to_world, intrinsics, source_view, source_frame, image_hw):
        wp = self.wp
        count = len(pixels_xy)
        homogeneous = np.column_stack((pixels_xy, np.ones(count)))
        directions = homogeneous @ np.linalg.inv(intrinsics).T @ camera_to_world[:3, :3].T
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        mesh_ids = np.asarray(
            [self.meshes[name][0] if name in self.meshes else 0 for name in names], np.uint64
        )
        faces_device = wp.empty(count, dtype=wp.int32, device=self.device)
        weights_device = wp.empty(count, dtype=wp.vec3, device=self.device)
        wp.launch(
            self.kernel, dim=count,
            inputs=[wp.array(mesh_ids, dtype=wp.uint64, device=self.device),
                    wp.array(directions.astype(np.float32), dtype=wp.vec3, device=self.device),
                    wp.vec3(*camera_to_world[:3, 3])],
            outputs=[faces_device, weights_device], device=self.device,
        )
        faces = faces_device.numpy()
        keep = faces >= 0
        faces = faces[keep].astype(np.int64)
        names = np.asarray(names, dtype=np.str_)[keep]
        weights = weights_device.numpy()[keep].astype(np.float64)
        weights /= weights.sum(axis=1, keepdims=True)
        count = len(faces)
        triangles = np.empty((count, 3), dtype=np.int64)
        points = np.empty((count, 3), dtype=np.float64)
        for name in np.unique(names):
            selected = names == name
            _, vertices, mesh_triangles = self.meshes[str(name)]
            triangles[selected] = mesh_triangles[faces[selected]]
            points[selected] = np.einsum(
                "nij,ni->nj", vertices[triangles[selected]].astype(np.float64), weights[selected]
            )
        table = DescriptorTable(
            kinds=np.full(count, DescriptorKind.WORLD, dtype=np.uint8),
            categories=np.full(count, PointCategory.SCENE, dtype=np.uint8),
            object_names=names, positions=points, face_indices=faces,
            triangle_vertices=triangles, barycentric=weights,
            source_views=np.full(count, source_view, dtype=np.int32),
            source_frames=np.full(count, source_frame, dtype=np.int32),
            source_pixels_xy=np.asarray(pixels_xy, dtype=np.float64)[keep],
        )
        if not count:
            return table
        # A matching source object ID is only a sampling hint. Other objects
        # (including actors) still have to leave this precise ray unobstructed.
        visible = self.ray_visibility.evaluate(
            points, c2w_to_w2c(camera_to_world)[None],
            np.asarray([[intrinsics[0, 0], intrinsics[1, 1],
                         intrinsics[0, 2], intrinsics[1, 2]]]),
            image_hw, self.ray_scene.update(source_frame),
            dynamic_triangles=self.ray_scene.dynamic_triangles,
        )[0]
        return table.take(visible)
