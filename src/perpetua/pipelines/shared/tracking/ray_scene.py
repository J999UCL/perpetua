"""Render-visible Blender mesh geometry for framewise ray occlusion."""
from __future__ import annotations

import numpy as np


class RayScene:
    """Extract static objects once and update animated meshes from their source geometry."""

    def __init__(self, scene_path, preprocess, frame, lower, upper, *, scene_already_open=False, surface_sequence=None):
        import bpy

        from ..render.animation import animation_reason
        from ..render.geometry_settings import use_render_geometry

        self.surface_sequence = surface_sequence
        if not scene_already_open:
            bpy.ops.wm.open_mainfile(filepath=str(scene_path), load_ui=False)
        self.scene = scene = bpy.context.scene
        excluded = set(preprocess['culled_globally'])
        static_names = {record['name'] for record in preprocess['static_meshes']}
        actor_names = set(surface_sequence.actor_names) if surface_sequence is not None else set()
        protected_names = frozenset(preprocess['actor_names'])
        self.reclassified_static_objects = {}
        hidden_collections = set()

        def visit(collection, hidden=False):
            hidden = hidden or collection.hide_render
            collection.hide_viewport = False
            if hidden:
                hidden_collections.add(collection.name)
            for child in collection.children:
                visit(child, hidden)

        visit(scene.collection)
        objects, self.omitted_hair_objects = [], []
        for obj in scene.objects:
            hidden = obj.hide_render or obj.name in excluded or not obj.visible_camera
            hidden |= bool(obj.users_collection) and all(
                collection.name in hidden_collections for collection in obj.users_collection
            )
            if obj.type in {'CURVE', 'CURVES'} and not hidden:
                self.omitted_hair_objects.append(obj.name)
            obj.hide_viewport = hidden or obj.type != 'MESH'
            if obj.type == 'ARMATURE':
                obj.hide_viewport = False
            if obj.type != 'MESH' or hidden:
                continue
            obj.hide_set(False)
            use_render_geometry([obj])
            if obj.name in static_names:
                reason = animation_reason(obj, protected_names)
                if reason is not None:
                    static_names.remove(obj.name)
                    self.reclassified_static_objects[obj.name] = reason
                    print(f'ray scene: updating formerly static {obj.name!r}: {reason}', flush=True)
            objects.append(obj)
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        self.static_meshes = []
        self.static_mesh_names = []
        self.culled_static_objects = 0
        for obj in objects:
            if obj.name not in static_names:
                continue
            evaluated = obj.evaluated_get(graph)
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float32)
            corners = np.asarray(evaluated.bound_box) @ matrix[:3, :3].T + matrix[:3, 3]
            # Every finite camera-to-target segment lies within these bounds.
            if np.any(corners.max(axis=0) < lower) or np.any(corners.min(axis=0) > upper):
                self.culled_static_objects += 1
                continue
            vertices, triangles, _ = self._geometry([obj], graph)
            if len(triangles):
                self.static_meshes.append((vertices, triangles))
                self.static_mesh_names.append(obj.name)
        self.actor_names = [obj.name for obj in objects if obj.name in actor_names]
        self.live_objects = [obj for obj in objects
                             if obj.name not in static_names and obj.name not in actor_names]
        self._actor_topology = None
        self.dynamic_triangles = None
        self._update_dynamic(frame, graph)
        self.frame = frame
        print(f'ray scene: {len(self.static_meshes)} static meshes, '
              f'{self.culled_static_objects} outside ray bounds, {len(self.actor_names)} cached actors, {len(self.live_objects)} live animated meshes; '
              f'{len(self.omitted_hair_objects)} hair curves omitted', flush=True)

    @staticmethod
    def _geometry(objects, graph):
        vertices, triangles, records = [], [], []
        offset = 0
        for obj in objects:
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.data
            mesh.calc_loop_triangles()
            if not len(mesh.loop_triangles):
                continue
            local = np.empty((len(mesh.vertices), 3), np.float32)
            faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.vertices.foreach_get('co', local.ravel())
            mesh.loop_triangles.foreach_get('vertices', faces.ravel())
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float32)
            vertices.append(local @ matrix[:3, :3].T + matrix[:3, 3])
            triangles.append(faces + offset)
            records.append((obj, local, slice(offset, offset + len(local))))
            offset += len(local)
        return (np.concatenate(vertices) if vertices else np.empty((0, 3), np.float32),
                np.concatenate(triangles) if triangles else np.empty((0, 3), np.int32), records)

    def _update_dynamic(self, frame, graph=None):
        parts = [self.surface_sequence.mesh(name, frame) for name in self.actor_names]
        topology = tuple((id(triangles), len(vertices)) for vertices, triangles in parts)
        rebuild = topology != self._actor_topology or bool(self.live_objects)
        if self.live_objects:
            vertices, triangles, _ = self._geometry(self.live_objects, graph)
            parts.append((vertices, triangles))
        vertex_count = sum(len(vertices) for vertices, _ in parts)
        if not hasattr(self, "dynamic_vertices") or len(self.dynamic_vertices) != vertex_count:
            self.dynamic_vertices = np.empty((vertex_count, 3), np.float32)
        faces, offset = [], 0
        for vertices, triangles in parts:
            self.dynamic_vertices[offset:offset + len(vertices)] = vertices
            if rebuild:
                faces.append(triangles + offset)
            offset += len(vertices)
        if rebuild:
            triangles = np.concatenate(faces) if faces else np.empty((0, 3), np.int32)
            if self.dynamic_triangles is None or not np.array_equal(triangles, self.dynamic_triangles):
                self.dynamic_triangles = triangles
        self._actor_topology = topology

    def update(self, frame):
        if frame != self.frame:
            graph = None
            if self.live_objects:
                import bpy

                self.scene.frame_set(frame)
                graph = bpy.context.evaluated_depsgraph_get()
            self._update_dynamic(frame, graph)
            self.frame = frame
        return self.dynamic_vertices
