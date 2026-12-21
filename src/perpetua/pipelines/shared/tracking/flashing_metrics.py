"""Before/after internal flashes, gaps, complete rapid cycles, and local bursts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .geometry import integer_center_in_bounds
from .visibility import project_visibility_points


def _measure(visible, invalid_prefix, window_valid):
    frames, points = visible.shape
    changes = visible[1:] != visible[:-1]
    rising = ~visible[:-1] & visible[1:]
    falling = visible[:-1] & ~visible[1:]
    flashes = np.zeros((3, points), np.int32)
    gaps = np.zeros_like(flashes)
    cycles = np.zeros_like(flashes)
    window_count = len(window_valid)
    window_cycles = np.zeros((3, window_count, points), np.int32)
    for length in (1, 2, 3):
        count = frames - length - 1
        if count <= 0:
            continue
        runs = changes[:count] & changes[length:length + count]
        for offset in range(1, length):
            runs &= ~changes[offset:offset + count]
        runs &= invalid_prefix[length + 2:] == invalid_prefix[:-length - 2]
        state = visible[1:1 + count]
        flashes[length - 1] = np.count_nonzero(runs & state, axis=0)
        gaps[length - 1] = np.count_nonzero(runs & ~state, axis=0)
    for on in (1, 2, 3):
        for off in (1, 2, 3):
            duration = on + off
            count = frames - duration - 1
            if count <= 0:
                continue
            events = rising[:count] & falling[on:on + count] & rising[duration:duration + count]
            for offset in range(1, duration):
                if offset != on:
                    events &= ~changes[offset:offset + count]
            events &= invalid_prefix[duration + 2:] == invalid_prefix[:-duration - 2]
            bucket = max(on, off) - 1
            cycles[bucket] += np.count_nonzero(events, axis=0)
            if window_count:
                starts = np.zeros((frames, points), np.int32)
                starts[1:1 + count] = events
                prefix = np.zeros((frames + 1, points), np.int32)
                np.cumsum(starts, axis=0, out=prefix[1:])
                window_cycles[bucket] += (
                    prefix[30 - duration:30 - duration + window_count] - prefix[:window_count]
                )
    cycles = np.cumsum(cycles, axis=0, dtype=np.int32)
    peak = np.full((3, points), -1, np.int32)
    if window_count:
        np.cumsum(window_cycles, axis=0, out=window_cycles)
        window_cycles[:, ~window_valid] = -1
        peak = window_cycles.max(axis=1)
    return {
        'flashes_exact': flashes, 'gaps_exact': gaps,
        'flashes': np.cumsum(flashes, axis=0, dtype=np.int32),
        'gaps': np.cumsum(gaps, axis=0, dtype=np.int32),
        'cycles': cycles, 'peakcycles': peak,
    }


def _summary(arrays, seconds, mask):
    exposure = seconds[:, mask]
    total_seconds = float(exposure.sum())
    result = {}
    for index, threshold in enumerate((1, 2, 3)):
        row = {}
        for name in ('flashes', 'gaps', 'cycles'):
            values = arrays[name][index][:, mask]
            row[name] = {
                'count': int(values.sum()),
                'affected_tracks': int(np.count_nonzero(values.any(axis=0))),
                'affected_track_views': int(np.count_nonzero(values)),
            }
        cycle_counts = arrays['cycles'][index][:, mask]
        rates = np.divide(cycle_counts, exposure, out=np.zeros_like(exposure), where=exposure > 0)
        peaks = arrays['peakcycles'][index][:, mask]
        row.update(
            exposure_weighted_cycles_per_second=float(cycle_counts.sum() / total_seconds) if total_seconds else None,
            maximum_cycles_per_inframe_second=float(rates[exposure > 0].max()) if np.any(exposure > 0) else None,
            peak_cycles_in_30_frames=int(peaks.max()) if np.any(peaks >= 0) else None,
            tracks_with_at_least_3_cycles_in_30_frames=int(np.count_nonzero((peaks >= 3).any(axis=0))),
            track_views_with_at_least_3_cycles_in_30_frames=int(np.count_nonzero(peaks >= 3)),
            exact_visible_flashes=int(arrays['flashes_exact'][index][:, mask].sum()),
            exact_hidden_gaps=int(arrays['gaps_exact'][index][:, mask].sum()),
        )
        result[str(threshold)] = row
    return result


def analyse(tracking_root: Path, ray_root: Path | None, output: Path) -> dict:
    tracking_root, output = map(Path, (tracking_root, output))
    ray_root = Path(ray_root) if ray_root is not None else None
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    def event(phase, **fields):
        line = json.dumps({'phase': phase, 'elapsed_seconds': round(perf_counter() - started, 3), **fields})
        print(line, flush=True)
        with (output / 'events.jsonl').open('a') as stream:
            stream.write(line + '\n')

    manifest = json.loads((tracking_root / 'tracking_manifest.json').read_text())
    annotations = tracking_root / manifest['annotations']
    xyz = np.load(annotations / 'tracks_xyz.npy', mmap_mode='r')
    ray = np.load(ray_root / 'ray_visibility.npy', mmap_mode='r') if ray_root is not None else None
    head = np.load(ray_root / 'head_track_mask.npy') if ray_root is not None else None
    with np.load(tracking_root / 'descriptors.npz', allow_pickle=False) as descriptors:
        categories = descriptors['categories']
    frames, points = xyz.shape[:2]
    views = len(manifest['camera_names'])
    versions = ('old', 'new') if ray is not None else ('current',)
    fps = float(manifest['timeline']['fps'])
    height, width = manifest['image_hw']
    seconds = np.zeros((views, points), np.float64)
    eligible = np.zeros((views, points), bool)
    names = ('flashes_exact', 'gaps_exact', 'flashes', 'gaps', 'cycles', 'peakcycles')
    results = {version: {name: np.zeros((3, views, points), np.int32) for name in names}
               for version in versions}
    event('starting', frames=frames, tracks=points, views=views)
    for view in range(views):
        event('projecting view', view=view)
        fx, fy, cx, cy = np.load(annotations / str(view) / 'intrinsics.npy')
        intrinsics = np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
        matrices = np.load(annotations / str(view) / 'extrinsics_w2c.npy', mmap_mode='r')
        inside = np.empty((frames, points), bool)
        for frame in range(frames):
            xy, z = project_visibility_points(xyz[frame], intrinsics, matrices[frame])
            inside[frame] = np.isfinite(z) & (z > 0) & integer_center_in_bounds(xy, width, height)
        seconds[view] = inside.sum(axis=0) / fps
        invalid_prefix = np.zeros((frames + 1, points), np.int32)
        np.cumsum(~inside, axis=0, out=invalid_prefix[1:])
        window_valid = (invalid_prefix[30:] == invalid_prefix[:-30]) if frames >= 30 else np.empty((0, points), bool)
        eligible[view] = window_valid.any(axis=0)
        old = np.load(annotations / str(view) / 'visibility.npy', mmap_mode='r')
        observations = (('old', old), ('new', ray[view])) if ray is not None else (('current', old),)
        for version, visible in observations:
            measured = _measure(visible, invalid_prefix, window_valid)
            for name, values in measured.items():
                results[version][name][:, view] = values
            event('view measured', view=view, version=version,
                  cycles_le3=int(measured['cycles'][2].sum()),
                  tracks_with_3_cycle_burst=int(np.count_nonzero(measured['peakcycles'][2] >= 3)))
    masks = {'static': categories == 1, 'actor': categories == 0, 'all': np.ones(points, bool)}
    if head is not None:
        masks = {'static': categories == 1, 'actor_nonhead': (categories == 0) & ~head,
                 'head_neck': head, 'nonhead_combined': ((categories == 0) | (categories == 1)) & ~head}
    groups = {}
    for name, mask in masks.items():
        groups[name] = {
            'tracks': int(mask.sum()), 'track_views': int(views * mask.sum()),
            'inframe_track_view_seconds': float(seconds[:, mask].sum()),
            'exposed_track_views': int(np.count_nonzero(seconds[:, mask] > 0)),
            'peak_eligible_tracks': int(np.count_nonzero(eligible[:, mask].any(axis=0))),
            'peak_eligible_track_views': int(np.count_nonzero(eligible[:, mask])),
            **{version: _summary(arrays, seconds, mask) for version, arrays in results.items()},
        }
    report = {
        'fps': fps, 'frames': frames, 'views': views, 'tracks': points,
        'thresholds_frames': [1, 2, 3], 'peak_window_frames': 30, 'peak_window_seconds': 30 / fps,
        'definitions': {
            'flashes_gaps': 'Internal constant-state runs; exact lengths 1/2/3 and cumulative <= thresholds. Before/after frames and entire run must be in-frame and in front of camera.',
            'cycles': 'Visible run <= threshold followed by hidden run <= threshold, closed at next visible onset. Both rising edges observed; all context from preceding hidden frame through closing onset must be in-frame.',
            'peakcycles': 'Maximum complete cycles with both visible onsets inside a fully in-frame 30-frame window. Preceding hidden context may precede the window. -1 means no eligible window.',
            'rate': 'Cycles divided by in-frame frame count / fps. Exposure-weighted rate pools events over summed track-view seconds.',
            'tracks': 'Unique track IDs within this tracking revision; affected and burst counts union camera views. IDs are not comparable between independently sampled revisions.',
            'head_neck': 'Dominant head/neck mask used only for before/after ray trials; current-only actor metrics include every sampled actor track.',
        },
        'groups': groups,
    }
    event('saving arrays')
    np.savez_compressed(output / 'per_track.npz',
                        **{f'{version}_{name}': values for version, arrays in results.items() for name, values in arrays.items()},
                        **{f'{version}_cycle_rates': np.divide(
                            arrays['cycles'], seconds[None],
                            out=np.zeros(arrays['cycles'].shape, np.float32), where=seconds[None] > 0,
                        ) for version, arrays in results.items()},
                        inframe_seconds=seconds, peak_eligible=eligible, source_track_ids=np.arange(points, dtype=np.int32),
                        categories=categories, thresholds_frames=np.array([1, 2, 3], np.int8),
                        **({'head_neck_mask': head} if head is not None else {}))
    report['elapsed_seconds'] = perf_counter() - started
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    event('complete', seconds=report['elapsed_seconds'])
    return report


def aggregate_scenes(reports):
    """Pool counts/exposure across disjoint scenes; preserve maximum burst rates."""
    groups = {}
    for name in ('static', 'actor', 'all'):
        rows = [report['groups'][name] for report in reports]
        totals = {key: sum(row[key] for row in rows) for key in (
            'tracks', 'track_views', 'inframe_track_view_seconds', 'exposed_track_views',
            'peak_eligible_tracks', 'peak_eligible_track_views',
        )}
        thresholds = {}
        for threshold in ('1', '2', '3'):
            values = [row['current'][threshold] for row in rows]
            result = {
                metric: {key: sum(row[metric][key] for row in values)
                         for key in ('count', 'affected_tracks', 'affected_track_views')}
                for metric in ('flashes', 'gaps', 'cycles')
            }
            for key in ('tracks_with_at_least_3_cycles_in_30_frames',
                        'track_views_with_at_least_3_cycles_in_30_frames',
                        'exact_visible_flashes', 'exact_hidden_gaps'):
                result[key] = sum(row[key] for row in values)
            for key in ('maximum_cycles_per_inframe_second', 'peak_cycles_in_30_frames'):
                present = [row[key] for row in values if row[key] is not None]
                result[key] = max(present) if present else None
            exposure = totals['inframe_track_view_seconds']
            result['exposure_weighted_cycles_per_second'] = result['cycles']['count'] / exposure if exposure else None
            thresholds[threshold] = result
        groups[name] = {**totals, 'current': thresholds}
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tracking-root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--ray-root', type=Path)
    args = parser.parse_args()
    analyse(args.tracking_root, args.ray_root, args.output)


if __name__ == '__main__':
    main()
