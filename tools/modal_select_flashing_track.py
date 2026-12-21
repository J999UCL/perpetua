#!/usr/bin/env python3
"""Select a remaining ray-visibility flash example beside its Modal archives."""
import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trial-report', 'metrics-report', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    trial = json.loads(args.trial_report.read_text())
    metrics = json.loads(args.metrics_report.read_text())
    spec = {'scene': trial['scene'], 'ray_archive': trial['archive'], 'metrics_archive': metrics['archive'],
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'output_prefix': 'audits/flashing-selection-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}
    volume = modal.Volume.from_name('perpetua-tracking-reruns')
    app = modal.App('perpetua-select-flashing-track', tags={'owner': 'perpetua', 'project': 'perpetua', 'purpose': 'evaluation'})
    image = modal.Image.from_name(trial['image']).entrypoint([])

    @app.function(image=image, cpu=2, memory=8192, timeout=300, serialized=True, include_source=False,
                  volumes={'/mnt/results': volume}, region='us-east', max_containers=1)
    def select(document):
        import importlib.util
        import json
        import shutil
        import sys
        import tarfile
        import tempfile
        import time
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        sys.path.insert(0, '/opt/perpetua/lib/python3.11/site-packages')
        import numpy as np
        started = time.monotonic()
        root = Path(tempfile.mkdtemp(prefix='flashing-select-', dir='/tmp'))
        output = root / 'result'
        output.mkdir()

        def event(phase, **fields):
            line = json.dumps({'phase': phase, 'seconds': round(time.monotonic() - started, 3), **fields})
            print(line, flush=True)
            with (output / 'events.jsonl').open('a') as stream:
                stream.write(line + '\n')

        def fetch(path, label, member):
            event('loading', input=label)
            archive = root / (label + '.tar')
            with archive.open('wb') as stream:
                for chunk in volume.read_file(path):
                    stream.write(chunk)
            with tarfile.open(archive) as bundle:
                bundle.extract(bundle.getmember(member), root / label, filter='data')
            event('loaded', input=label, bytes=archive.stat().st_size)
            return root / label / member

        with ThreadPoolExecutor(max_workers=2) as pool:
            metric_job = pool.submit(fetch, document['metrics_archive'], 'metrics', 'metrics/per_track.npz')
            ray_job = pool.submit(fetch, document['ray_archive'], 'rays', 'ray/ray_visibility.npy')
            metric_path, ray_path = metric_job.result(), ray_job.result()
        event('ranking')
        with np.load(metric_path, allow_pickle=False) as data:
            threshold = int(np.flatnonzero(data['thresholds_frames'] == 3)[0])
            peaks, cycles = data['new_peakcycles'][threshold], data['new_cycles'][threshold]
            flashes, gaps = data['new_flashes'][threshold], data['new_gaps'][threshold]
            seconds, head = data['inframe_seconds'], data['head_neck_mask']
            views, tracks = np.nonzero(np.broadcast_to(~head, peaks.shape))
            order = np.lexsort((views, tracks, -(flashes + gaps)[views, tracks],
                                -cycles[views, tracks], -peaks[views, tracks]))[:10]
            ranked = [{'track': int(tracks[i]), 'view': int(views[i]),
                       'peak_cycles_30_frames': int(peaks[views[i], tracks[i]]),
                       'cycles': int(cycles[views[i], tracks[i]]), 'flashes': int(flashes[views[i], tracks[i]]),
                       'gaps': int(gaps[views[i], tracks[i]]), 'inframe_seconds': float(seconds[views[i], tracks[i]])}
                      for i in order]
        selected = ranked[0]
        labels = np.load(ray_path, mmap_mode='r')[:, :, selected['track']]
        result = {'scene': document['scene'], **selected, 'threshold_frames': 3, 'head_neck': False,
                  'visibility_axes': ['view', 'frame'], 'visibility': labels.tolist(), 'top10': ranked,
                  'ranking': 'New peak cycles descending, new cycles descending, new flashes+gaps descending; track then view ascending. Head/neck excluded.',
                  'source': document, 'archive': document['output_prefix'] + '/selection.tar'}
        event('selected', **selected)
        if importlib.util.find_spec('wandb'):
            import wandb
            run = wandb.init(project='perpetua-retracking', mode='offline', dir=str(output),
                             job_type='select-flashing-track', config=document)
            run.summary.update(selected)
            run.finish()
        result['elapsed_seconds'] = time.monotonic() - started
        (output / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
        archive = root / 'selection.tar'
        with tarfile.open(archive, 'w') as bundle:
            bundle.add(output, arcname='selection')
        destination = Path('/mnt/results') / document['output_prefix']
        destination.mkdir(parents=True)
        shutil.copyfile(archive, destination / 'selection.tar')
        volume.commit()
        return result

    with modal.enable_output(), app.run(detach=True):
        call = select.spawn(spec)
        print(json.dumps({'event': 'submitted', 'call': call.object_id, 'dashboard': call.get_dashboard_url()}), flush=True)
        result = call.get()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'event': 'saved', 'track': result['track'], 'view': result['view'], 'output': str(args.output)}), flush=True)


if __name__ == '__main__':
    main()
