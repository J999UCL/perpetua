"""Experimental mesh-ray visibility for an existing tracking revision."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--tracking-root', type=Path, required=True)
    parser.add_argument('--preprocess', type=Path, required=True)
    parser.add_argument('--layout', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    timings = Counter()

    def event(phase, **fields):
        line = json.dumps({'phase': phase, 'elapsed_seconds':round(time.perf_counter()-started,3), **fields})
        print(line,flush=True)
        with (args.output/'events.jsonl').open('a') as stream:
            stream.write(line+'\n')

    import bpy

    from .ray_scene import RayScene
    from .ray_visibility import WarpRayVisibility
    from .windows import WarpWindowOcclusion

    event('loading scene')
    phase = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=str(args.scene), load_ui=False)
    timings['scene_load'] = time.perf_counter()-phase
    preprocess = json.loads(args.preprocess.read_text())
    tracking = args.tracking_root
    manifest = json.loads((tracking/'tracking_manifest.json').read_text())
    annotations = tracking/'annotations'
    xyz = np.load(annotations/'tracks_xyz.npy',mmap_mode='r')
    frames, points = xyz.shape[:2]
    view_count = len(manifest['camera_names'])
    intrinsics = np.stack([np.load(annotations/f'{v}/intrinsics.npy') for v in range(view_count)])
    matrices = np.stack([np.load(annotations/f'{v}/extrinsics_w2c.npy') for v in range(view_count)],axis=1)
    previous = np.stack([np.load(annotations/f'{v}/visibility.npy') for v in range(view_count)])
    descriptors = dict(np.load(tracking/'descriptors.npz',allow_pickle=False))
    # Dominant head/neck influence is an exclusion from trial success metrics,
    # not a scalp segmentation or a change to sampling/visibility labels.
    head = np.zeros(points,dtype=bool)
    for name in np.unique(descriptors['object_names'][descriptors['categories']==0]):
        obj = bpy.data.objects[str(name)]
        head_groups = {g.index for g in obj.vertex_groups if g.name in {'head','neck'}}
        vertex_weight = np.asarray([sum(g.weight for g in vertex.groups if g.group in head_groups) for vertex in obj.data.vertices])
        ids = np.flatnonzero((descriptors['object_names']==name)&(descriptors['kinds']==2))
        weight = (vertex_weight[descriptors['triangle_vertices'][ids]]*descriptors['barycentric'][ids]).sum(axis=1)
        head[ids] = weight >= .5
    np.save(args.output/'head_track_mask.npy',head)
    phase = time.perf_counter()
    origins = -np.einsum('fvji,fvj->fvi',matrices[:,:,:3,:3],matrices[:,:,:3,3])
    lower = np.minimum(xyz.min(axis=(0,1)),origins.min(axis=(0,1))) - .0001
    upper = np.maximum(xyz.max(axis=(0,1)),origins.max(axis=(0,1))) + .0001
    geometry = RayScene(args.scene, preprocess, manifest['timeline']['start_frame'], lower, upper,
                        scene_already_open=True)
    static_meshes = geometry.static_meshes
    dynamic_vertices = geometry.dynamic_vertices
    dynamic_triangles = geometry.dynamic_triangles
    dynamic_object_count = len(geometry.live_objects) + len(geometry.actor_names)
    curves = geometry.omitted_hair_objects
    culled_objects = geometry.culled_static_objects
    static_triangle_count = sum(len(triangles) for _, triangles in static_meshes)
    timings['geometry_extract'] = time.perf_counter()-phase
    windows = WarpWindowOcclusion(args.layout,device=args.device) if args.layout else None
    event('building ray acceleration',static_triangles=static_triangle_count,static_objects=len(static_meshes),
          culled_static_objects=culled_objects,dynamic_triangles=len(dynamic_triangles))
    backend = WarpRayVisibility(static_meshes,dynamic_vertices,dynamic_triangles,
                                device=args.device,endpoint_margin_m=.0001,windows=windows)
    timings['acceleration_setup'] = backend.setup_seconds
    timings['static_acceleration_build'] = backend.static_bvh_build_seconds
    timings['dynamic_acceleration_build'] = backend.dynamic_bvh_build_seconds
    event('geometry ready',static_triangles=static_triangle_count,dynamic_triangles=len(dynamic_triangles),
          dynamic_objects=dynamic_object_count,head_tracks=int(head.sum()),omitted_hair_objects=len(curves))
    visibility = np.lib.format.open_memmap(args.output/'ray_visibility.npy',mode='w+',dtype=bool,
                                           shape=(view_count,frames,points))
    frame_timings = []
    for frame in range(frames):
        phase = time.perf_counter()
        dynamic_vertices = geometry.update(manifest['timeline']['start_frame'] + frame)
        evaluation_seconds = time.perf_counter()-phase
        timings['animated_geometry'] += evaluation_seconds
        visibility[:,frame] = backend.evaluate(xyz[frame],matrices[frame],intrinsics,
                                              tuple(manifest['image_hw']),dynamic_vertices,geometry.dynamic_triangles)
        frame_record = {'frame':frame,'animated_geometry':evaluation_seconds,**backend.last_timings}
        frame_timings.append(frame_record)
        with (args.output/'frame-timings.jsonl').open('a') as timing_stream:
            timing_stream.write(json.dumps(frame_record)+'\n')
        timings.update(backend.last_timings)
        if frame < 5 or frame % 20 == 0 or frame==frames-1:
            event('ray frames complete',completed=frame+1,total=frames, timings=frame_record)
    visibility.flush()
    phase = time.perf_counter()
    categories = descriptors['categories']
    groups = {'static_scene':categories==1,'actor_nonhead':(categories==0)&~head,
              'head_neck_excluded_from_success_metrics':head,'all':np.ones(points,dtype=bool)}
    comparisons = {}
    old_changes = np.count_nonzero(previous[:,1:]!=previous[:,:-1],axis=1)
    new_changes = np.count_nonzero(visibility[:,1:]!=visibility[:,:-1],axis=1)
    for name,mask in groups.items():
        old,new = previous[:,:,mask],visibility[:,:,mask]
        comparisons[name] = {'tracks':int(mask.sum()),'old_visible':int(old.sum()),'ray_visible':int(new.sum()),
            'visible_to_hidden':int(np.count_nonzero(old&~new)),'hidden_to_visible':int(np.count_nonzero(~old&new)),
            'old_transitions':int(old_changes[:,mask].sum()),'ray_transitions':int(new_changes[:,mask].sum()),
            'old_tracks_50plus_transitions':int(np.count_nonzero(old_changes[:,mask].max(axis=0)>=50)) if mask.any() else 0,
            'ray_tracks_50plus_transitions':int(np.count_nonzero(new_changes[:,mask].max(axis=0)>=50)) if mask.any() else 0}
    np.savez(args.output/'transitions.npz',old=old_changes,ray=new_changes)
    np.save(args.output/'never_mesh_visible_track_ids.npy',np.flatnonzero(~visibility.any(axis=(0,1))))
    np.save(args.output/'track_categories.npy',categories)
    selected = []
    for track,view in [(16882,1),(15789,2),(15403,2),(19352,0),(18433,2),(16100,2)]:
        selected.append({'track':track,'view':view,'head_neck':bool(head[track]),
                         'old_transitions':int(old_changes[view,track]),'ray_transitions':int(new_changes[view,track]),
                         'old_visible':int(previous[view,:,track].sum()),'ray_visible':int(visibility[view,:,track].sum())})
    timings['comparison_and_save'] = time.perf_counter()-phase
    report = {'status':'complete','scope':'Experimental mesh-only ray visibility; hair CURVES omitted. Head/neck track results are not a hair visibility fix. No source tracks or queries modified.',
        'visibility_axes':['view','frame','original_track_id'],'scene':str(args.scene),'frames':frames,'views':view_count,
        'tracks':points,'endpoint_margin_m':.0001,'device':args.device,
        'window_rejections':backend.window_rejections,
        'static_triangles':static_triangle_count,'static_objects':len(static_meshes),
        'culled_static_objects':culled_objects,'dynamic_triangles':len(dynamic_triangles),
        'omitted_hair_objects':curves,'comparisons':comparisons,'selected_tracks':selected,
        'timings':dict(timings),'frame_timings':frame_timings,'elapsed_seconds':time.perf_counter()-started}
    (args.output/'ray_report.json').write_text(json.dumps(report,indent=2)+'\n')
    event('trial complete',report=str(args.output/'ray_report.json'),timings=dict(timings))


if __name__=='__main__': main()
