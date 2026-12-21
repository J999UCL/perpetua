#!/usr/bin/env python3
"""Inspect a complete retracked scene without changing any source arrays.

Glass rays are audited explicitly on the CPU using the existing Warp kernel.
This checks the exported geometry policy, not Blender/RGB ground truth. RGB
may come from another native-resolution copy only when its cameras match.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from perpetua.pipelines.shared.tracking.geometry import integer_center_in_bounds
from perpetua.pipelines.shared.tracking.types import (
    DescriptorKind,
    DescriptorTable,
    PointCategory,
)


class GlassAudit:
    def __init__(self, path):
        import warp as wp

        from perpetua.pipelines.shared.tracking.glass import _kernel, _load_geometry

        vertices, triangles = _load_geometry(path)
        self.wp = wp
        self.mesh = None
        self.vertices, self.triangles = vertices, triangles
        if len(triangles):
            wp.init()
            self.mesh = wp.Mesh(
                points=wp.array(vertices, dtype=wp.vec3, device='cpu'),
                indices=wp.array(triangles.reshape(-1), dtype=wp.int32, device='cpu'),
            )
            self.kernel = _kernel(wp)

    def blocked(self, points, origin):
        if self.mesh is None or not len(points):
            return np.zeros(len(points), dtype=bool)
        from perpetua.pipelines.shared.tracking.glass import RAY_ENDPOINT_MARGIN_M

        wp = self.wp
        origins = np.broadcast_to(origin, points.shape).copy()
        result = wp.empty(len(points), dtype=wp.bool, device='cpu')
        wp.launch(self.kernel, len(points), inputs=[
            self.mesh.id, wp.array(points, dtype=wp.vec3, device='cpu'),
            wp.array(origins, dtype=wp.vec3, device='cpu'), RAY_ENDPOINT_MARGIN_M,
        ], outputs=[result], device='cpu')
        return result.numpy()

    def nearby(self, points, path):
        with np.load(path, allow_pickle=False) as archive:
            records = json.loads(str(archive['metadata_json'].item()))
        distances = np.full(len(points), np.inf)
        offset = 0
        for record in records:
            count = record['triangles']
            corners = self.vertices[self.triangles[offset:offset + count]].reshape(-1, 3)
            offset += count
            lower, upper = corners.min(axis=0), corners.max(axis=0)
            delta = np.maximum(np.maximum(lower - points, points - upper), 0)
            distances = np.minimum(distances, np.linalg.norm(delta, axis=1))
        return distances


def project(points, k, w2c):
    camera = np.asarray(points, dtype=np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    with np.errstate(invalid='ignore', divide='ignore'):
        xy = camera[:, :2] / camera[:, 2:] * k[:2] + k[2:]
    return xy, camera[:, 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--descriptors', type=Path, required=True)
    parser.add_argument('--glass', type=Path, required=True)
    parser.add_argument('--rgb-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20260929)
    parser.add_argument('--font', default='/System/Library/Fonts/Supplemental/Arial.ttf')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    def log(phase, **fields):
        record = {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'phase': phase, **fields}
        print(json.dumps(record), flush=True)
        with (args.output / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')

    log('loading exported arrays')
    tracks = np.load(args.sequence / 'tracks_xyz.npy', mmap_mode='r', allow_pickle=False)
    queries = np.load(args.sequence / 'queries_xytv.npy', allow_pickle=False)
    descriptors, descriptor_metadata = DescriptorTable.load(args.descriptors)
    frames, points, coordinates = tracks.shape
    assert coordinates == 3 and tracks.dtype == np.float32
    assert queries.shape == (points, 4) and np.isfinite(queries).all()
    assert len(descriptors) == points
    assert np.isfinite(tracks).all()
    world = descriptors.kinds == DescriptorKind.WORLD
    assert np.array_equal(descriptors.positions[world].astype(np.float32), tracks[0, world])
    directories = sorted((p for p in args.sequence.iterdir() if p.is_dir() and p.name.isdigit()),
                         key=lambda p: int(p.name))
    assert [p.name for p in directories] == [str(v) for v in range(len(directories))]
    visibility = np.stack([np.load(p / 'visibility.npy', allow_pickle=False) for p in directories])
    assert visibility.shape == (len(directories), frames, points) and visibility.dtype == bool
    intrinsics = np.stack([np.load(p / 'intrinsics.npy', allow_pickle=False) for p in directories])
    extrinsics = np.stack([np.load(p / 'extrinsics_w2c.npy', allow_pickle=False) for p in directories])
    assert intrinsics.shape == (len(directories), 4) and np.isfinite(intrinsics).all()
    assert extrinsics.shape == (len(directories), frames, 4, 4) and np.isfinite(extrinsics).all()
    assert (intrinsics[:, :2] > 0).all()
    assert np.allclose(extrinsics[..., 3, :], [0, 0, 0, 1])
    rotations = extrinsics[..., :3, :3]
    assert np.allclose(rotations @ rotations.swapaxes(-1, -2), np.eye(3), atol=2e-3)
    assert np.allclose(np.linalg.det(rotations), 1, atol=2e-3)
    qtv = queries[:, 2:]
    assert np.array_equal(qtv, np.rint(qtv))
    assert ((qtv[:, 0] >= 0) & (qtv[:, 0] < frames)).all()
    assert ((qtv[:, 1] >= 0) & (qtv[:, 1] < len(directories))).all()
    query_visible = visibility[qtv[:, 1].astype(int), qtv[:, 0].astype(int), np.arange(points)]
    ever_visible = visibility.any(axis=(0, 1))
    images, image_wh = [], []
    for v in range(len(directories)):
        reference = args.rgb_reference / str(v)
        assert np.array_equal(intrinsics[v], np.load(reference / 'intrinsics.npy'))
        assert np.array_equal(extrinsics[v], np.load(reference / 'extrinsics_w2c.npy'))
        images.append(np.load(reference / 'images_jpeg_bytes.npy', allow_pickle=True))
        assert len(images[-1]) == frames
        with Image.open(io.BytesIO(bytes(images[-1][0]))) as image:
            image_wh.append(image.size)
    log('cameras and RGB reference match', tracks=points, frames=frames, views=len(directories))

    glass = GlassAudit(args.glass)
    rng = np.random.default_rng(args.seed)
    transitions = np.count_nonzero(np.diff(visibility, axis=1), axis=(0, 1))
    samples = []
    used = set()

    def choose(pool, label, random=True):
        available = np.asarray([int(p) for p in pool if int(p) not in used], dtype=int)
        chosen = rng.choice(available, min(8, len(available)), replace=False) if random else available[:8]
        for point in chosen:
            used.add(int(point))
            samples.append({'track': int(point), 'stratum': label})

    choose(np.flatnonzero(descriptors.categories == PointCategory.ACTOR), 'actor')
    choose(np.flatnonzero(descriptors.categories == PointCategory.SCENE), 'static')
    choose(np.argsort(-transitions, kind='stable'), 'frequent_visibility_transitions', random=False)
    nearby = glass.nearby(tracks[0], args.glass)
    near_ids = np.flatnonzero(world & np.isfinite(nearby))
    choose(near_ids[np.argsort(nearby[near_ids], kind='stable')], 'near_window_geometry', random=False)
    sample_ids = np.asarray([r['track'] for r in samples])
    sample_xy = np.empty((len(directories), frames, len(samples), 2))
    sample_z = np.empty((len(directories), frames, len(samples)))
    sample_blocked = np.zeros((len(directories), frames, len(samples)), bool)
    sample_inside = np.zeros_like(sample_blocked)
    query_errors = np.zeros(points)
    blocked_visible = 0
    invalid_visible = 0
    total_visible_checked = 0
    for v, (k, matrices, wh) in enumerate(zip(intrinsics, extrinsics, image_wh)):
        for t in range(frames):
            xy, z = project(tracks[t], k, matrices[t])
            inside = integer_center_in_bounds(xy, *wh) & (z > 0) & np.isfinite(z)
            sample_xy[v, t], sample_z[v, t] = xy[sample_ids], z[sample_ids]
            sample_inside[v, t] = inside[sample_ids]
            invalid_visible += int(np.count_nonzero(visibility[v, t] & ~inside))
            required = visibility[v, t].copy()
            required[sample_ids] |= inside[sample_ids]
            ids = np.flatnonzero(required)
            origin = -matrices[t, :3, :3].T @ matrices[t, :3, 3]
            blocked = np.zeros(points, bool)
            blocked[ids] = glass.blocked(np.asarray(tracks[t, ids]), origin)
            sample_blocked[v, t] = blocked[sample_ids]
            blocked_visible += int(np.count_nonzero(blocked & visibility[v, t]))
            total_visible_checked += int(visibility[v, t].sum())
            query_ids = np.flatnonzero((qtv[:, 0] == t) & (qtv[:, 1] == v))
            query_errors[query_ids] = np.linalg.norm(xy[query_ids] - queries[query_ids, :2], axis=1)
            if t % 30 == 0:
                log('checking exported visibility and glass', view=v, frame=t,
                    checked_visible=total_visible_checked, blocked_visible=blocked_visible)

    font = ImageFont.truetype(args.font, 14)
    for i, sample in enumerate(samples):
        track = sample['track']
        t, v = map(int, queries[track, 2:])
        if sample['stratum'] == 'frequent_visibility_transitions':
            changes = np.argwhere(visibility[:, 1:, track] != visibility[:, :-1, track])
            if len(changes):
                v, t = map(int, changes[rng.integers(len(changes))]); t += 1
        if sample['stratum'] == 'near_window_geometry':
            crossings = np.argwhere(sample_blocked[:, :, i] & sample_inside[:, :, i])
            if len(crossings):
                v, t = map(int, crossings[len(crossings) // 2])
        sample.update(view=v, frame=t, category=int(descriptors.categories[track]),
                      object_name=str(descriptors.object_names[track]),
                      new_visible=bool(visibility[v, t, track]),
                      glass_crossing=bool(sample_blocked[v, t, i]),
                      transitions=int(transitions[track]),
                      review_decision=None, review_reason=None)
    for start in range(0, len(samples), 6):
        page = samples[start:start + 6]
        canvas = Image.new('RGB', (800, 236 * len(page)), 'white')
        draw = ImageDraw.Draw(canvas)
        for row, sample in enumerate(page):
            index = start + row
            track, v, t = sample['track'], sample['view'], sample['frame']
            y = row * 236
            draw.text((4, y+2), f"{sample['stratum']} / new track {track} / C{v} F{t} / glass={sample['glass_crossing']}", font=font, fill='black')
            with Image.open(io.BytesIO(bytes(images[v][t]))) as image:
                original = image.convert('RGB')
            canvas.paste(original.resize((192, 192)), (0, y+23))
            point = sample_xy[v, t, index]
            if sample_inside[v, t, index]:
                px, py = (point + .5) * 192 / np.asarray(original.size)
                draw.ellipse((px-4, y+23+py-4, px+4, y+23+py+4), outline='cyan', width=2)
            for column, tt in enumerate((max(0, t-1), t, min(frames-1, t+1))):
                x = 200 + 200 * column
                draw.text((x, y+215), f'F{tt} visible={bool(visibility[v,tt,track])}', font=font, fill='black')
                if not sample_inside[v, tt, index]:
                    draw.text((x+8, y+75), 'outside view', font=font, fill='black')
                    continue
                point = sample_xy[v, tt, index]
                left, top = np.rint(point).astype(int) - 32
                with Image.open(io.BytesIO(bytes(images[v][tt]))) as image:
                    crop = image.convert('RGB').crop((left, top, left+64, top+64))
                canvas.paste(crop.resize((192, 192), Image.Resampling.NEAREST), (x, y+23))
                px, py = (point + .5 - [left, top]) * 3
                color = (0, 220, 80) if visibility[v, tt, track] else (255, 50, 50)
                draw.ellipse((x+px-5, y+23+py-5, x+px+5, y+23+py+5), outline=color, width=2)
        path = args.output / f'evidence_page{start // 6}.png'
        canvas.save(path)
        log('saved contact sheet', path=str(path))
    checks = {'all_queries_visible': bool(query_visible.all()),
              'all_tracks_ever_visible': bool(ever_visible.all()),
              'all_visible_projections_valid': invalid_visible == 0,
              'no_visible_glass_crossings': blocked_visible == 0,
              'query_reprojection_within_0_001px': bool((query_errors <= .001).all())}
    report = {'sequence': str(args.sequence.resolve()), 'frames': frames, 'points': points,
              'views': len(directories), 'checks': checks,
              'status': 'passed' if all(checks.values()) else 'failed',
              'actor_tracks': int((descriptors.categories == PointCategory.ACTOR).sum()),
              'visible_observations_checked': total_visible_checked,
              'visible_glass_crossings': blocked_visible,
              'max_query_reprojection_error_px': float(query_errors.max()),
              'glass_triangles': len(glass.triangles), 'sampling_seed': args.seed,
              'samples': samples, 'descriptor_metadata': descriptor_metadata,
              'limitations': ['Geometry-policy validation is not independent RGB ground truth.',
                  'The near-window stratum selects nearby geometry; glass crossings are reported separately.',
                  'Track IDs refer only to this new output; no old-index comparison was performed.',
                  'Raw render object IDs were not supplied, so no old-algorithm change classification was performed.']}
    (args.output / 'assessment.json').write_text(json.dumps(report, indent=2) + '\n')
    log('assessment complete', status=report['status'], samples=len(samples), **checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
