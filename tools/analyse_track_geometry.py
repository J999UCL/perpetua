#!/usr/bin/env python3
"""Local Blender ray diagnostics for selected corrected tracks; never edits labels."""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def mesh_arrays(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vertices = np.empty((len(mesh.vertices), 3), dtype=np.float64)
        triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.vertices.foreach_get('co', vertices.ravel())
        mesh.loop_triangles.foreach_get('vertices', triangles.ravel())
        matrix = np.asarray(evaluated.matrix_world)
        return vertices @ matrix[:3, :3].T + matrix[:3, 3], triangles
    finally:
        evaluated.to_mesh_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', help='Comma-separated zero-based frames; default is all frames')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    items = [i for i in json.loads(args.selection.read_text())['items'] if i['scene'] == args.scene]
    source = Path(items[0]['source_root'])
    tracking = Path(items[0]['tracking_root'])
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def log(event, **fields):
        record = {'event': event, 'scene': args.scene, 'seconds': round(time.monotonic()-started, 3), **fields}
        print(json.dumps(record), flush=True)
        with (args.output/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(record)+'\n')

    package = json.loads((source/'scene/scene_package.json').read_text())
    log('opening_scene')
    bpy.ops.wm.open_mainfile(filepath=str(source/'scene'/package['scene']['path']), load_ui=False)
    scene = bpy.context.scene
    preprocess = json.loads((source/'render/render_preprocess.json').read_text())
    excluded = set(preprocess['culled_globally'])
    # Viewport evaluation must include the same objects/modifiers as rendering.
    def collections(collection, hidden=False):
        hidden = hidden or collection.hide_render
        collection.hide_viewport = False
        for obj in collection.objects:
            if hidden:
                excluded.add(obj.name)
        for child in collection.children:
            collections(child, hidden)
    collections(scene.collection)
    modifier_changes = []
    for obj in scene.objects:
        obj.hide_viewport = False
        obj.hide_set(False)
        for modifier in obj.modifiers:
            if modifier.show_viewport != modifier.show_render:
                modifier_changes.append([obj.name, modifier.name])
                modifier.show_viewport = modifier.show_render
            if modifier.type == 'SUBSURF':
                modifier.levels = modifier.render_levels
    active_caches = {m.cache_file for obj in scene.objects for m in obj.modifiers
                     if m.show_render and getattr(m, 'cache_file', None) is not None}
    missing = [bpy.path.abspath(c.filepath) for c in active_caches if not Path(bpy.path.abspath(c.filepath)).exists()]
    dependencies = {'cache_files': [bpy.path.abspath(c.filepath) for c in bpy.data.cache_files],
                    'libraries': [bpy.path.abspath(l.filepath) for l in bpy.data.libraries],
                    'missing_caches': missing, 'modifier_changes': modifier_changes}
    (args.output/'dependencies.json').write_text(json.dumps(dependencies, indent=2))
    if missing:
        raise RuntimeError('Scene needs external animation caches: '+str(missing))
    objects = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render
               and o.name not in excluded and o.visible_camera]
    dependencies['omitted_nonmesh_geometry'] = [{'name': o.name, 'type': o.type}
        for o in scene.objects if o.type in {'CURVES', 'CURVE', 'SURFACE', 'META', 'FONT', 'VOLUME'}
        and not o.hide_render and o.name not in excluded]
    (args.output/'dependencies.json').write_text(json.dumps(dependencies, indent=2))
    desc = dict(np.load(tracking/'descriptors.npz', allow_pickle=False))
    xyz = np.load(tracking/'annotations/tracks_xyz.npy', mmap_mode='r')
    manifest = json.loads((tracking/'tracking_manifest.json').read_text())
    camera = {v: np.load(tracking/f'annotations/{v}/extrinsics_w2c.npy') for v in {i['view'] for i in items}}
    visible = {v: np.load(tracking/f'annotations/{v}/visibility.npy', mmap_mode='r') for v in camera}
    tracks = sorted({i['track'] for i in items})
    anatomy = {}
    anatomy_tracks = sorted(set(tracks) | set(np.flatnonzero(desc['categories'] == 0).tolist()))
    for track in anatomy_tracks:
        obj = bpy.data.objects[str(desc['object_names'][track])]
        groups = Counter()
        if desc['kinds'][track] == 2:
            for vertex, weight in zip(desc['triangle_vertices'][track], desc['barycentric'][track]):
                for group in obj.data.vertices[int(vertex)].groups:
                    groups[obj.vertex_groups[group.group].name] += float(weight * group.weight)
        anatomy[str(track)] = {'object': obj.name, 'kind': int(desc['kinds'][track]), 'top_vertex_groups': groups.most_common(5)}
    (args.output/'all-actor-anatomy.json').write_text(json.dumps(anatomy, indent=2))
    (args.output/'track-anatomy.json').write_text(json.dumps({str(t):anatomy[str(t)] for t in tracks}, indent=2))
    log('scene_ready', mesh_objects=len(objects), tracks=len(tracks), observations=len(items)*len(xyz))
    summaries = {f"{i['view']}:{i['track']}": {'item': i, 'max_position_error_m': 0, 'counts': Counter(), 'ray_states': [], 'saved_states': []} for i in items}
    nearest_static = {}
    frames = list(range(len(xyz))) if args.frames is None else [int(f) for f in args.frames.split(',')]
    with (args.output/'geometry-frames.jsonl').open('w') as stream:
        for frame_number, frame in enumerate(frames):
            scene.frame_set(manifest['timeline']['start_frame'] + frame)
            graph = bpy.context.evaluated_depsgraph_get()
            if frame_number == 0:
                dependencies['geometry_instances'] = [i.object.name for i in graph.object_instances if i.is_instance]
                (args.output/'dependencies.json').write_text(json.dumps(dependencies, indent=2))
            evaluated = []
            for obj in objects:
                eo = obj.evaluated_get(graph)
                if not len(eo.data.polygons):
                    continue
                matrix = eo.matrix_world.copy()
                evaluated.append((eo, matrix, matrix.inverted()))
            points = {}
            for track in tracks:
                obj = bpy.data.objects[str(desc['object_names'][track])]
                kind = int(desc['kinds'][track])
                closest = None
                topology = True
                if kind == 2:
                    vertices, triangles = mesh_arrays(obj, graph)
                    face = int(desc['face_indices'][track])
                    topology = face < len(triangles) and np.array_equal(triangles[face], desc['triangle_vertices'][track])
                    point = np.sum(vertices[desc['triangle_vertices'][track]] * desc['barycentric'][track][:,None],axis=0) if topology else None
                elif kind == 1:
                    point = np.asarray(obj.evaluated_get(graph).matrix_world @ Vector(desc['positions'][track]))
                else:
                    point = desc['positions'][track]
                    if track not in nearest_static:
                        vertices, triangles = mesh_arrays(obj, graph)
                        tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
                        hit = tree.find_nearest(Vector(point))
                        nearest_static[track] = float(hit[3]) if hit[0] is not None else None
                    closest = nearest_static[track]
                error = float(np.linalg.norm(point-xyz[frame,track])) if point is not None else None
                points[track] = (error, topology, closest)

            def ray(origin, destination):
                best_distance, best = np.inf, None
                direction = Vector(destination-origin).normalized()
                origin_vector = Vector(origin)
                for obj, matrix, inverse in evaluated:
                    local_origin = inverse @ origin_vector
                    local_direction = (inverse.to_3x3() @ direction).normalized()
                    hit, location, normal, face = obj.ray_cast(local_origin, local_direction)
                    if hit:
                        world_location = matrix @ location
                        distance = float((world_location-origin_vector).length)
                        if distance < best_distance:
                            best_distance = distance
                            best = {'object': obj.name, 'face': int(face), 'distance_m': distance,
                                    'xyz': list(world_location),
                                    'normal': list((inverse.to_3x3().transposed() @ normal).normalized())}
                            original = obj.original
                            if obj.name.startswith('SMPLX-mesh') and len(original.data.polygons) == len(obj.data.polygons):
                                weights = Counter()
                                for vertex in original.data.polygons[face].vertices:
                                    for group in original.data.vertices[vertex].groups:
                                        weights[original.vertex_groups[group.group].name] += group.weight / len(original.data.polygons[face].vertices)
                                best['hit_face_vertex_groups'] = weights.most_common(3)
                return best

            for item in items:
                view, track = item['view'], item['track']
                matrix = camera[view][frame].astype(np.float64)
                origin = np.linalg.inv(matrix)[:3,3]
                target = xyz[frame,track].astype(np.float64)
                distance = float(np.linalg.norm(target-origin))
                hit = ray(origin, target)
                gap = distance-hit['distance_m'] if hit else None
                # Numeric gaps retained; three endpoint tolerances expose sensitivity.
                states = {str(e): ('miss' if hit is None else 'blocked' if gap > e else 'surface' if abs(gap) <= e else 'behind_target') for e in (0.0001,0.0005,0.001)}
                error, topology, closest = points[track]
                record = {'frame': frame, 'render_frame': manifest['timeline']['start_frame']+frame,
                          'view': view, 'track': track, 'role': item['role'], 'saved_visible': bool(visible[view][frame,track]),
                          'object': str(desc['object_names'][track]), 'target_distance_m': distance,
                          'first_hit': hit, 'gap_m': gap, 'ray_states': states,
                          'position_error_m': error, 'triangle_matches': bool(topology), 'closest_surface_m': closest}
                stream.write(json.dumps(record)+'\n')
                summary = summaries[f'{view}:{track}']
                summary['max_position_error_m'] = max(summary['max_position_error_m'], error or 0)
                summary['counts'][states['0.0005']] += 1
                summary['ray_states'].append(states['0.0005'])
                summary['saved_states'].append(record['saved_visible'])
            if frame_number % 10 == 0 or frame_number == len(frames)-1:
                stream.flush()
                log('frames_complete', completed=frame_number+1, total=len(frames), frame=frame)
    for summary in summaries.values():
        summary['ray_transitions'] = sum(a!=b for a,b in zip(summary['ray_states'], summary['ray_states'][1:]))
    (args.output/'summary.json').write_text(json.dumps({'scene':args.scene,'tracks':list(summaries.values()),'seconds':time.monotonic()-started},indent=2))
    log('complete')


if __name__ == '__main__':
    main()
