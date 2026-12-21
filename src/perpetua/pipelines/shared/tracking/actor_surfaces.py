"""Barycentric tracking over render-time actor surfaces."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .candidates import sample_triangle_surface
from .scalp_sampling import actor_sampling_faces
from .types import DescriptorKind, DescriptorTable, PointCategory

__all__ = ["ActorSurfaceSequence"]


class ActorSurfaceSequence:
    """Memory-mapped actor geometry with reusable descriptor attachments."""

    def __init__(self, package) -> None:
        if package is None:
            raise ValueError("render package does not contain actor surfaces")
        self.manifest_path = Path(package.manifest_path).resolve()
        self.actor_names = tuple(actor.object_name for actor in package.actors)
        self.static_mesh_names = frozenset(package.static_mesh_names)
        self.start_frame = min(
            (chunk.start_frame for actor in package.actors for chunk in actor.chunks), default=0,
        )
        self.end_frame = max(
            (chunk.end_frame for actor in package.actors for chunk in actor.chunks), default=-1,
        )
        self.frame_count = self.end_frame - self.start_frame + 1
        self._actors = package.by_object_name
        self._vertices: dict[Path, np.ndarray] = {}
        self._triangles: dict[Path, np.ndarray] = {}
        self._table: DescriptorTable | None = None
        self._groups = {}
        self._attachments = {}

    def _chunk(self, object_name: str, frame: int):
        try:
            actor = self._actors[object_name]
        except KeyError as exc:
            raise ValueError(f"unknown actor surface object {object_name!r}") from exc
        for chunk in actor.chunks:
            if chunk.start_frame <= frame <= chunk.end_frame:
                return chunk
        raise IndexError(f"frame {frame} is outside actor surface timeline")

    def mesh(self, object_name: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Share the same frame geometry with ray occlusion."""
        return self._mesh(object_name, frame)

    def _mesh(self, object_name: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
        chunk = self._chunk(object_name, frame)
        vertices_path = chunk.vertices_world.path
        triangles_path = chunk.triangles.path
        vertices = self._vertices.get(vertices_path)
        if vertices is None:
            vertices = np.load(vertices_path, mmap_mode="r", allow_pickle=False)
            self._vertices[vertices_path] = vertices
        triangles = self._triangles.get(triangles_path)
        if triangles is None:
            triangles = np.load(triangles_path, mmap_mode="r", allow_pickle=False)
            self._triangles[triangles_path] = triangles
        return vertices[frame - chunk.start_frame], triangles

    def sample(self, frame: int, count: int, seed: int) -> DescriptorTable:
        available = []
        source_faces, source_triangles = [], []
        for name in self.actor_names:
            mesh = self._available_mesh(name, frame)
            if mesh is None:
                continue
            vertices, triangles = mesh
            faces = np.flatnonzero(np.all((triangles >= 0) & (triangles < len(vertices)), axis=1))
            corners = np.asarray(vertices[triangles[faces]], dtype=np.float64)
            with np.errstate(invalid="ignore", over="ignore"):
                areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
            faces = faces[np.isfinite(areas) & (areas > 0)]
            if len(faces) != len(triangles):
                print(f"tracking: dropping {len(triangles) - len(faces)} unusable faces from {name!r} at frame {frame}", flush=True)
            eligible = actor_sampling_faces(len(vertices), triangles[faces])
            excluded = len(faces) - len(eligible)
            if excluded:
                print(f"tracking: excluded {excluded} scalp faces from {name!r} sampling", flush=True)
            faces = faces[eligible]
            if not len(faces):
                continue
            triangles = triangles[faces]
            source_faces.append(faces)
            source_triangles.append(triangles)
            finite_vertices = np.isfinite(vertices).all(axis=1)
            if not finite_vertices.all():
                # The sampler requires finite vertices, including unused ones.
                triangles = (np.cumsum(finite_vertices) - 1)[triangles]
                vertices = vertices[finite_vertices]
            available.append((name, (vertices, triangles)))
        if not available or count == 0:
            return DescriptorTable(
                kinds=np.empty(0, np.uint8), categories=np.empty(0, np.uint8),
                object_names=np.empty(0, dtype=str), positions=np.empty((0, 3)),
                face_indices=np.empty(0, np.int64), triangle_vertices=np.empty((0, 3), np.int64),
                barycentric=np.empty((0, 3)), source_views=np.empty(0, np.int32),
                source_frames=np.empty(0, np.int32), source_pixels_xy=np.empty((0, 2)),
            )
        actor_names, parts = zip(*available)
        vertices = []
        triangles = []
        vertex_offset = 0
        face_ends = []
        face_total = 0
        for part_vertices, part_triangles in parts:
            vertices.append(part_vertices)
            triangles.append(part_triangles + vertex_offset)
            vertex_offset += len(part_vertices)
            face_total += len(part_triangles)
            face_ends.append(face_total)
        sampled_faces, barycentric = sample_triangle_surface(
            np.concatenate(vertices), np.concatenate(triangles), count, seed=seed
        )
        object_indices = np.searchsorted(face_ends, sampled_faces, side="right")
        local_faces = np.concatenate(source_faces)[sampled_faces]
        names = np.asarray(actor_names, dtype=np.str_)[object_indices]
        triangle_vertices = np.concatenate(source_triangles)[sampled_faces]
        return DescriptorTable(
            kinds=np.full(count, DescriptorKind.BARYCENTRIC, dtype=np.uint8),
            categories=np.full(count, PointCategory.ACTOR, dtype=np.uint8),
            object_names=names,
            positions=np.zeros((count, 3), dtype=np.float64),
            face_indices=np.asarray(local_faces, dtype=np.int64),
            triangle_vertices=np.asarray(triangle_vertices, dtype=np.int64),
            barycentric=barycentric,
            source_views=np.full(count, -1, dtype=np.int32),
            source_frames=np.full(count, frame, dtype=np.int32),
            source_pixels_xy=np.full((count, 2), -1.0, dtype=np.float64),
        )

    def _available_mesh(self, name: str, frame: int):
        try:
            vertices, triangles = self.mesh(name, frame)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
                raise ValueError("invalid surface array shape")
            if vertices.dtype.kind not in "fiu" or triangles.dtype.kind not in "iu":
                raise ValueError("invalid surface array dtype")
            return vertices, triangles
        except (OSError, ValueError, IndexError) as error:
            print(f"tracking: dropping unavailable surface {name!r} at frame {frame}: {error}", flush=True)
            return None

    def prepare(self, table: DescriptorTable) -> None:
        """Group descriptors once; topology usability is cached per mesh chunk."""
        if table is self._table:
            return
        self._table = table
        self._base_world = np.full((len(table), 3), np.nan, dtype=np.float64)
        fixed = (table.kinds == DescriptorKind.WORLD) & np.isin(
            table.object_names, list(self.static_mesh_names)
        )
        self._base_world[fixed] = table.positions[fixed]
        actor_mask = (table.kinds == DescriptorKind.BARYCENTRIC) & np.isin(
            table.object_names, self.actor_names
        )
        self._groups = {}
        for name in np.unique(table.object_names[actor_mask]):
            indices = np.flatnonzero(actor_mask & (table.object_names == name))
            self._groups[str(name)] = (
                indices, table.face_indices[indices],
                table.triangle_vertices[indices], table.barycentric[indices],
            )
        self._attachments = {}

    def load_frame(self, table: DescriptorTable, frame: int) -> list:
        """Materialize the required vertex corners before timing interpolation."""
        self.prepare(table)
        loaded = []
        for name, (indices, faces, expected, barycentric) in self._groups.items():
            mesh = self._available_mesh(name, frame)
            if mesh is None:
                continue
            vertices, triangles = mesh
            key = (name, id(triangles), len(vertices))
            attachment = self._attachments.get(key)
            if attachment is None:
                usable_faces = (faces >= 0) & (faces < len(triangles))
                selected = np.flatnonzero(usable_faces)
                current = triangles[faces[selected]]
                usable = np.all(current == expected[selected], axis=1)
                usable &= np.all((current >= 0) & (current < len(vertices)), axis=1)
                selected, current = selected[usable], current[usable]
                attachment = (indices[selected], current, barycentric[selected])
                self._attachments[key] = attachment
            selected_indices, current, weights = attachment
            # Advanced indexing reads the mmap pages here, not during einsum.
            loaded.append((selected_indices, weights, vertices[current]))
        return loaded

    def evaluate(
        self, table: DescriptorTable, frame: int, *, loaded: list | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return NaN positions for unusable attachments; merge drops their tracks."""
        if loaded is None:
            loaded = self.load_frame(table, frame)
        world = self._base_world.copy()
        for indices, weights, corners in loaded:
            world[indices] = np.einsum("ni,nij->nj", weights, corners)
        return world, table.object_names
