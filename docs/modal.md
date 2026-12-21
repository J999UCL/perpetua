# Modal indoor deployment

Modal runs the existing indoor controller with one immutable, source-pinned
runtime image. The submitted high-level run manifest chooses each stage's
runtime resource. The current point-tracking manifest uses T4s for route and
camera, A10s for actor and the combined Cycles render/tracking stage, and CPU
workers for environment and package. These commands create billable resources.

## Create the resources

Create these in your own Modal workspace. The secret values are your registry
login and your Hugging Face token.

```bash
modal volume create --version=2 perpetua-data-v2
modal volume create --version=2 perpetua-runs-v2
modal secret create perpetua-registry REGISTRY_USERNAME=... REGISTRY_PASSWORD=...
modal secret create perpetua-assets HF_TOKEN=...
```

Upload the files described in [assets.md](assets.md):

```bash
modal volume put perpetua-data-v2 /path/to/assets /assets
```

Assets, models and single runs are stored on `perpetua-data-v2`. Batch outputs
go to `perpetua-runs-v2`. Every successful stage commits the Volume before the
next container starts.

## Build and deploy

First record a published runtime image in `runtime/deployment-lock.toml`, as
described in [installation.md](installation.md). The worktree must be clean and
its branch pushed to the `sources.pipeline` URL in that file. The commands use
that exact commit and the Infinigen commit recorded by the submodule.

```bash
uv run --extra modal python tools/modal_pipeline.py setup
uv run --extra modal python tools/modal_pipeline.py build-image
uv run --extra modal python tools/modal_pipeline.py deploy
```

`build-image` imports the exact image digest from `runtime/deployment-lock.toml`,
adds a clean checkout at the resolved commits, and publishes a named Modal
image. It prints the image name, which the tracking commands below need.
`deploy` creates a scale-to-zero App and does not invoke a pipeline.

Check your uploaded assets and download the model weights:

```bash
uv run --extra modal python tools/modal_pipeline.py setup-assets
```

## Submit and operate runs

```bash
cp configs/runs/indoor/single-room-pointtracking-4actors-240.example.toml \
  configs/runs/indoor/single-room-pointtracking-4actors-240.toml

uv run --extra modal python tools/modal_pipeline.py submit \
  configs/runs/indoor/single-room-pointtracking-4actors-240.toml

uv run --extra modal python tools/modal_pipeline.py status <run-id>
uv run --extra modal python tools/modal_pipeline.py resume <run-id>
uv run --extra modal python tools/modal_pipeline.py fetch <run-id> <destination>
uv run --extra modal python tools/modal_pipeline.py cancel <run-id>
uv run --extra modal python tools/modal_pipeline.py clean <run-id> --yes
```

Submission resolves `pipeline.seed = "random"` once and records the concrete
seed in `modal-run.json`. The high-level TOML is an ignored local runtime input:
submission embeds its exact text and SHA-256 digest in the durable run
specification. It may therefore change frame counts, render settings, room
settings, and `[modal.resources]` without rebuilding the source-pinned image.
Its referenced low-level stage configs remain part of that image. Resume uses
the stored TOML and accepts only the same config, source commits, image, and
checkpoint hashes. There are no automatic retries or GPU fallbacks. Completed
run data remains on the Volume until it is fetched or explicitly cleaned.

## Batches

Batches use a separate app and two more secrets. W&B logging is configured
through the second one.

```bash
modal secret create perpetua-huggingface HF_TOKEN=...
modal secret create perpetua-wandb WANDB_API_KEY=...

uv run --extra modal python tools/modal_pipeline.py batch-deploy
uv run --extra modal python tools/modal_pipeline.py batch-setup-assets
uv run --extra modal python tools/modal_pipeline.py batch-submit --count 24 --parallel 5
```

## Tracking-only reruns from local commits

These operations upload the chosen local Git commit without requiring a push.
Uncommitted changes are not included. The existing runtime image is reused.

Prepare an existing scene once on a CPU worker (4 CPU, 16 GiB):

```bash
.venv/bin/python tools/modal_pipeline.py track-prepare \
  --name bathroom03 --scene-run SOURCE_RUN \
  --image IMAGE_NAME \
  --source-commit HEAD --detach
```

The tool prints a reusable `inputs/<name>/<timestamp>/tracking-inputs.tar` path
on `perpetua-tracking-reruns`. Eight I/O workers copy required legacy inputs onto
local scratch; the tar is built locally and published as one file.

Run tracking on A10 / 4 CPU / 16 GiB:

```bash
.venv/bin/python tools/modal_pipeline.py track \
  --name bathroom03 --inputs-archive inputs/bathroom03/TIMESTAMP/tracking-inputs.tar \
  --seed SEED --image IMAGE_NAME --source-commit HEAD --detach
```

The worker copies and extracts the input archive locally, then all frame reads,
GPU work and intermediate writes stay under `/tmp`. It publishes one small
annotation archive at `<name>/<timestamp>/tracking.tar`; RGB/depth/masks are
not recopied. The sibling `report.json` includes input staging, tracking, archive
and upload times. W&B records and progress remain available with the run.

Fresh render/track workers also work on local scratch. They publish
`tracking-inputs.tar` plus `dataset.tar` (or annotations only when RGB was not
requested), with small artifact-reference metadata. Batch publication likewise
uses archives instead of copying per-frame trees to the Volume.

Targeted CUDA tests remain a separate `track-check` command. Production
tracking never invokes pytest. Failed runs preserve work for explicit recovery;
no automatic retries or input-format fallback occur.

### Interleaved tracking of existing scenes

Use one A10 / 4 CPU / 16 GiB worker to copy the next scene's inputs directly
from the source Volume while the current scene tracks on local scratch:

```bash
.venv/bin/python tools/modal_pipeline.py track-batch \
  --index index.json \
  --exclude bathroom03 --name tracking-batch \
  --image IMAGE_NAME \
  --capture-actor-surfaces-for bathroom01 livingroom04 livingroom05 \
  --copy-workers 128 \
  --source-commit HEAD --detach
```

The index supplies scene names, original source runs and seeds. One scene is
prefetched through Modal's file API, one tracking subprocess runs, and one
background publisher archives/uploads finished annotations. Input archives are
not created. Source data is mounted read-only; local inputs are removed after
tracking and local results after their upload is committed.
Workers are pinned to `us-east`. The batch command above uses 128 concurrent API
reads to avoid the high CPU cost of concurrent cold reads through the Volume mount.

Legacy scenes without saved actor surfaces are selected explicitly with
`--capture-actor-surfaces-for`. Their preparation copies the saved `.blend` to
scratch and evaluates animated actor meshes using the existing surface evaluator;
it does not render images. Failed actor evaluations remove affected tracks.
`--copy-workers` controls the bounded number of concurrent API reads (default 128).

Outputs use a fresh `perpetua-tracking-reruns/batches/<name>-<timestamp>/` directory,
with `<scene>/tracking.tar`, per-scene reports, and a final `report.json` and
`batch.tar` containing batch logs, resource telemetry and the offline W&B run.
The report lists each scene's outcome, phase intervals, input wait and publication
wait times. Overlapping durations must not be summed as total batch time.
Scene failures are reported while subsequent scenes continue. Use `--scenes`
with specific names to rerun selected scenes into another fresh batch directory.

### CPU flicker checks

Audit the completed annotation revisions on one worker with 2 CPU cores and
8 GiB RAM, using two check processes and two loaders with 128 shared API reads:

```bash
.venv/bin/python tools/modal_pipeline.py track-audit \
  --index results.json \
  --name flicker-audit --image IMAGE_NAME --source-commit HEAD --detach
```

The audit counts internal visible flashes and hidden gaps of one to three frames
across every track and view. It checks their surrounding observations and all
frames of the 64 highest-transition tracks per view against the corrected CPU
depth/object/window rule. Short runs are review flags; inconsistent labels are
reported separately. Reports include the exact observation coverage and examples.

Annotation archives and required depth/object frames are read through Modal's API
into local scratch. A bounded queue overlaps loading and checks; RGB, Blender
scenes and actor surface arrays are not loaded. Outputs are a new
`audits/<name>-<timestamp>/audit.tar` and `report.json` on `perpetua-tracking-reruns`.
Tracking annotations remain unchanged.
