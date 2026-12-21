import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

from perpetua.deployment.modal import runtime
from perpetua.deployment.modal.resources import stage_resource


def test_raycast_parser_and_fixed_resources():
    source = Path(__file__).resolve().parents[4] / 'tools/modal_pipeline.py'
    spec = importlib.util.spec_from_file_location('modal_pipeline_raycast_test', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arguments = module._parser().parse_args([
        'track-raycast', '--image', 'perpetua-indoor:test', '--index', 'results.json', '--scene', 'bathroom01', '--name', 'trial',
    ])
    assert arguments.scene == 'bathroom01'
    options = stage_resource('tracking_raycast').function_options()
    assert options['gpu'] == 'T4'
    assert options['cpu'] == 4
    assert options['memory'] == 16384


def test_raycast_downloads_only_geometry_metadata_and_annotations(monkeypatch, tmp_path):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w') as bundle:
        content = b'{}'
        member = tarfile.TarInfo('tracking/tracking_manifest.json')
        member.size = len(content)
        bundle.addfile(member, io.BytesIO(content))
    source = 'runs/indoor/Dataset3'
    files = {
        f'{source}/scene/scene_package.json': json.dumps({
            'scene': {'path': 'scene.blend'},
            'environment': {'artifacts': {'layout': {'path': 'scene_layout.json'}}},
        }).encode(),
        f'{source}/render/render_preprocess.json': b'{"static_meshes": []}',
        f'{source}/scene/scene.blend': b'BLENDER',
        f'{source}/scene/scene_layout.json': b'{"rooms": [], "portals": []}',
        'corrected/bathroom01/tracking.tar': archive.getvalue(),
    }
    reads = []

    def reader(path):
        reads.append(path)
        yield files[path]

    wandb_run = SimpleNamespace(summary={}, finish=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=lambda **kwargs: wandb_run))
    from perpetua.pipelines import batch_telemetry
    monkeypatch.setattr(batch_telemetry, 'monitor_resources', lambda root, stop: stop.wait())

    def worker(command, checkout, log):
        assert command[2] == 'perpetua.pipelines.shared.tracking.ray_trial'
        tracking = Path(command[command.index('--tracking-root') + 1])
        assert (tracking / 'tracking_manifest.json').exists()
        output = Path(command[command.index('--output') + 1])
        output.mkdir()
        (output / 'ray_report.json').write_text('{"status": "complete"}')
        (output / 'ray_visibility.npy').write_bytes(b'visibility')
        (output / 'head_track_mask.npy').write_bytes(b'head mask')

    monkeypatch.setattr(runtime, 'execute_tracking_command', worker)
    commits = []
    report = runtime.run_tracking_raycast(
        {'name': 'trial', 'scene': 'bathroom01', 'scene_run': 'Dataset3',
         'annotation_archive': 'corrected/bathroom01/tracking.tar',
         'archive': 'raycast/trial/ray-trial.tar'},
        tmp_path, tmp_path / 'output', read_file=reader, read_archive=reader,
        commit=lambda: commits.append(True), destination_root=tmp_path / 'published',
    )
    assert report['status'] == 'complete'
    assert set(reads) == set(files)
    assert commits == [True]
    published = [path for path in (tmp_path / 'published').rglob('*') if path.is_file()]
    assert published == [tmp_path / 'published/raycast/trial/ray-trial.tar']
    assert set(report['timings']) == {
        'download_inputs', 'extract_annotations', 'raycast_worker',
        'archive_output', 'upload_output', 'commit_output',
    }
    with tarfile.open(published[0]) as bundle:
        assert 'ray/ray_visibility.npy' in bundle.getnames()
        assert not any(name.startswith('ray-inputs/') for name in bundle.getnames())
