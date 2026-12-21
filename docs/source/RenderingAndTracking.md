# Rendering and Tracking Packages

Rendering and tracking consume package manifests, not manually selected scene
files or camera arguments.

## Render

```bash
perpetua render \
  --scene-package outputs/scene/scene_package.json \
  --output-root outputs/render \
  --width 1920 \
  --height 1080 \
  --samples 256 \
  --exr-reader-python /opt/perpetua/bin/python \
  --device-type CUDA \
  --chunk-size 120
```

The command authenticates the scene package and derives the `.blend` path,
camera names, inclusive frame range, and fps from it. The output contains one
directory per camera plus `render_manifest.json`. A complete manifest binds the
render configuration and scene hash to the input scene-package hash and marks
every expected chunk and camera as finalized.

`--resume` accepts only matching, validated chunks from the same request.
`--overwrite` removes only render-owned paths. The selected Cycles backend and
denoiser are exact requests; there is no automatic backend fallback.

## Prepare tracking inputs

Prepare existing render data once, on local disk. The archive contains cameras,
depth/object maps, actor surfaces, and window openings. It contains no RGB,
scene binary, validation reports, or hashes.

```bash
perpetua track prepare-inputs \
  --scene-package outputs/scene --render-package outputs/render \
  --output-root /scratch/tracking-inputs --archive /scratch/tracking-inputs.tar
```

Use `--local-links` when the source render already resides on the same local
filesystem. Fresh generation does this automatically, then tracks directly from
the local files. Modal reruns copy one input archive from the Volume and extract
it under `/tmp`; frame evaluation never reads the network Volume.

## Track annotations

```bash
perpetua track all \
  --inputs /scratch/tracking-inputs \
  --work-root /scratch/tracking-work --output-root outputs/tracking \
  --backend warp --device cuda:0
```

Static points come from depth; actors follow saved surface attachments.
Visibility uses four surrounding pixels with matched object identity and depth:

```text
point_camera_z <= pixel_depth + 0.005 + 0.001 * point_camera_z
```

Any one matching pixel can support visibility. Window openings exclude rays
crossing the full opening before the target; opaque frame targets remain
eligible. Unusable and never-visible tracks are removed before query selection.
The sampling seed, actor interpolation precision and visibility rules are unchanged.

The output contains `tracking_manifest.json`, `annotations/`, descriptors,
selected source indices and an audit. Annotations contain XYZ, queries, visibility
and calibration. This is not a complete TAPVid dataset: tracking does not read
JPEGs or generate/copy depth and foreground masks.

Frame batches default to 32, capped at 256 MiB of depth/object input. Host/GPU
buffers are reused and window filtering runs before the single result readback.
Actual input reads, actor interpolation, GPU transfers/execution and writes have
separate timing records. Tracking performs no hashing or file-tree fingerprint
passes. It checks array dimensions needed for indexing when opened and handles
invalid point observations locally.

The same stages remain available separately:

```text
track candidates       sample point attachments
track evaluate-shard   calculate positions, visibility and validity
track merge            filter tracks and select queries
```

## Package a complete dataset

Fresh runs with RGB automatically execute this separate stage after tracking:

```bash
perpetua package \
  --annotations outputs/tracking --inputs /scratch/tracking-inputs \
  --render-package outputs/render --output-root outputs/dataset
```

JPEG compressed bytes are read once, without decoding or re-encoding. Depth and
foreground media are packaged once. Annotation arrays are hardlinked locally;
no second track-array copy or post-export validation scan is performed.

For review or republishing with existing local media:

```bash
perpetua package \
  --annotations outputs/tracking --media-root existing/sequence \
  --output-root outputs/dataset
```

The result is a standard `sequence/` TAPVid dataset plus `dataset_manifest.json`.
The existing media and annotation inputs must be on the same local filesystem.
Modal publishes complete dataset and reusable input archives for fresh runs;
tracking-only reruns publish only annotations and useful reports. See
[Modal deployment](../modal.md).
