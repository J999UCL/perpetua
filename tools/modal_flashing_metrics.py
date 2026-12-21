#!/usr/bin/env python3
"""Measure flashing in stored tracking revisions or a before/after ray trial."""
import argparse
import json
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--trial-report', type=Path)
    inputs.add_argument('--index', type=Path)
    parser.add_argument('--image', help='Existing named Modal image for an index audit')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    trial = json.loads(args.trial_report.read_text()) if args.trial_report else None
    if args.index and not args.image:
        parser.error('--index requires --image')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    prefix = 'audits/perpetua-flashing-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    volume = modal.Volume.from_name('perpetua-tracking-reruns')
    app = modal.App('perpetua-flashing-metrics',tags={'owner': 'perpetua','project': 'perpetua','purpose':'evaluation'})
    spec = {'source_commit':revision, 'output_prefix':prefix}
    if trial is not None:
        spec.update(old_archive=trial['annotation_archive'], ray_archive=trial['archive'])
    else:
        index = json.loads(args.index.read_text())
        spec['scenes'] = index['scenes']
        spec['index'] = str(args.index)
    with tempfile.TemporaryDirectory(prefix='flashing-source-') as directory:
        source = Path(directory)/'source.tar'
        subprocess.run(['git','archive','--format=tar',f'--output={source}',revision],cwd=ROOT,check=True)
        image = modal.Image.from_name(args.image or trial['image']).entrypoint([]).add_local_file(source,'/tmp/flashing-source.tar')

        @app.function(image=image,cpu=2,memory=8192,timeout=3600,serialized=True,include_source=False,
                      volumes={'/mnt/results':volume},region='us-east',max_containers=1)
        def calculate(document):
            import json
            import os
            import shutil
            import sys
            import tarfile
            import tempfile
            import time
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from pathlib import Path

            started=time.monotonic()
            root=Path(tempfile.mkdtemp(prefix='flashing-',dir='/tmp'))
            source=root/'source'
            source.mkdir()
            with tarfile.open('/tmp/flashing-source.tar') as bundle:
                bundle.extractall(source,filter='data')
            sys.path[:0]=[str(source/'src'),'/opt/perpetua/lib/python3.11/site-packages']
            os.environ.update({k:'1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']})
            output=root/'metrics'
            output.mkdir()
            phases={}

            def event(kind, **fields):
                line = json.dumps({'event':kind, 'elapsed_seconds':time.monotonic()-started, **fields})
                print(line, flush=True)
                with (output/'batch-events.jsonl').open('a') as stream:
                    stream.write(line+'\n')

            def fetch(path,label,member_prefix):
                begin=time.monotonic()
                event('loading', input=label)
                destination=root/label
                destination.mkdir()
                archive=root/(label+'.tar')
                with archive.open('wb') as stream:
                    heartbeat = time.monotonic()
                    for chunk in volume.read_file(path):
                        stream.write(chunk)
                        if time.monotonic()-heartbeat >= 15:
                            event('loading_progress', input=label, bytes=stream.tell())
                            heartbeat = time.monotonic()
                with tarfile.open(archive) as bundle:
                    bundle.extractall(destination,members=[m for m in bundle if m.name.startswith(member_prefix)],filter='data')
                elapsed=time.monotonic()-begin
                event('loaded', input=label, seconds=elapsed, bytes=archive.stat().st_size)
                return destination/member_prefix.rstrip('/'),elapsed

            import wandb
            run=wandb.init(project='perpetua-retracking',mode='offline',dir=str(output),job_type='flashing-metrics',config=document)
            from perpetua.pipelines.shared.tracking.flashing_metrics import analyse
            if 'scenes' in document:
                def measure_scene(item):
                    scene = item['scene']
                    scene_started = time.monotonic()
                    tracking, load_seconds = fetch(item['archive'], scene, 'tracking/')
                    scene_output = output / scene
                    report = analyse(tracking, None, scene_output)
                    report.update(scene=scene, input_archive=item['archive'], load_seconds=load_seconds,
                                  total_seconds=time.monotonic()-scene_started)
                    (scene_output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
                    shutil.rmtree(root/scene)
                    (root/(scene+'.tar')).unlink()
                    event('scene_complete', scene=scene, seconds=report['total_seconds'])
                    return report

                reports = []
                # Two complete lanes bound memory and overlap the next load with analysis.
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = {pool.submit(measure_scene, item): item['scene'] for item in document['scenes']}
                    for future in as_completed(futures):
                        try:
                            report = future.result()
                        except Exception as error:
                            event('scene_failed', scene=futures[future], error=str(error))
                            raise
                        reports.append(report)
                        run.log({'scenes_complete':len(reports), 'scene_seconds':report['total_seconds']})
                from perpetua.pipelines.shared.tracking.flashing_metrics import (
                    aggregate_scenes,
                )
                summary = {'groups':aggregate_scenes(reports),
                           'scenes':sorted(reports,key=lambda row:row['scene']),
                           'scene_count':len(reports),
                           'scope':'Temporal flashing only. Independently sampled revisions are not paired by track ID.'}
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    old=pool.submit(fetch,document['old_archive'],'old','tracking/')
                    new=pool.submit(fetch,document['ray_archive'],'new','ray/')
                    old_root,phases['old_input']=old.result()
                    ray_root,phases['ray_input']=new.result()
                phases['input_wall']=time.monotonic()-started
                begin=time.monotonic()
                summary=analyse(old_root,ray_root,output)
                phases['analysis']=time.monotonic()-begin
            phases['total_before_publish']=time.monotonic()-started
            run.summary.update(phases)
            run.finish()
            summary.update(source=document,timings=phases)
            (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            event('publishing')
            archive=root/'flashing.tar'
            with tarfile.open(archive,'w') as bundle:bundle.add(output,arcname='metrics')
            destination=Path('/mnt/results')/document['output_prefix']
            destination.mkdir(parents=True)
            shutil.copyfile(archive,destination/'flashing.tar')
            volume.commit()
            summary['total_seconds']=time.monotonic()-started
            summary['archive']=document['output_prefix']+'/flashing.tar'
            event('complete', seconds=summary['total_seconds'], archive=summary['archive'])
            return summary

        with modal.enable_output(),app.run(detach=True):
            call=calculate.spawn(spec)
            print(json.dumps({'event':'submitted','call':call.object_id,'dashboard':call.get_dashboard_url()}),flush=True)
            summary=call.get()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'event':'saved','summary':str(args.output),'seconds':summary['total_seconds']}),flush=True)


if __name__=='__main__':main()
