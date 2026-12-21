# Google Cloud Batch deployment

`tools/gcp_pipeline.py` builds a VM image with the runtime, models and your
assets baked in, then runs pipeline manifests on it as Batch jobs. These
commands create billable resources.

## Before you start

- Install and sign in to the `gcloud` CLI.
- Record a published runtime image in `runtime/deployment-lock.toml`. See
  [installation.md](installation.md).
- Set `sources.pipeline` in the same file if you are using your own fork. The
  builder clones that URL, so your commit must be pushed there.
- Prepare a local assets directory as described in [assets.md](assets.md).
- Create `.env` in the repository root with mode `0600`:

```dotenv
GITHUB_TOKEN=...   # can read the runtime image on ghcr.io
HF_TOKEN=...
```

## Build the VM image

```bash
python3 tools/gcp_pipeline.py build-image \
  --project your-gcp-project \
  --assets-dir /path/to/assets
```

The VM image contains your SMPL-X and BEDLAM files. Keep it private, because
their licences do not allow redistribution.

## Submit a run

```bash
python3 tools/gcp_pipeline.py run \
  configs/runs/indoor/single-room-pointtracking-4actors-240.toml \
  --project your-gcp-project \
  --bucket gs://your-perpetua-runs \
  --name livingroom01
```

Add `--dry-run` to see the job without submitting it.
