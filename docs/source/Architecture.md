# Pipeline Architecture

The indoor pipeline owns policy and orchestration. It calls shared code that has
no knowledge of the scene type:

```text
perpetua/pipelines/
├── indoor/       Infinigen environment -> route -> actor -> camera -> package
│   ├── actor/    navigation, SMPL-X assembly, actor validation
│   └── camera/   scene extraction, camera optimization, validation
└── shared/
    ├── contracts/  scene, actor and render schemas
    ├── kimodo/     motion generation runtime
    ├── render/     chunked Cycles rendering and render manifests
    └── tracking/   candidates, visibility and TAPVid packaging
```

Shared code does not import the indoor pipeline. This is an executable Import
Linter contract in `pyproject.toml`; run it with:

```bash
lint-imports --config pyproject.toml
```

Actor and camera preparation are internal stages, not public commands. The
only application interface is:

```text
perpetua run <manifest>
perpetua render
perpetua track
```

## Artifact flow

Each run publishes authenticated packages:

```text
indoor work tree
  -> scene package (scene_package.json)
  -> render package (render_manifest.json)
  -> tracking package (tracking_manifest.json)
```

The scene manifest owns the final scene, environment metadata, actor and camera
recipes and validations, timeline, camera names, seeds, runtime identity, and
SHA-256 digests. Rendering derives its scene, cameras, and timeline only from
that manifest. Tracking requires both the scene package and its matching
completed render package. No downstream stage accepts a loose `.blend` path or
reconstructs ownership from sidecar naming conventions.

Candidate diagnostics, retry attempts, logs, render chunks, and tracking shards
remain in work directories. Only validated packages cross stage boundaries.
Publishing and final promotion are atomic and fail closed; there is no relaxed
validation, alternate generator, CPU motion fallback, or stale-artifact reuse.

## Container boundary

The OCI image owns stable dependencies and native artifacts only. It performs
neutral runtime preflight and then executes the generic command it receives.
The mounted pipeline checkout supplies `bin/perpetua`, its
Python command router, and all implementation modules. The Infinigen
submodule supplies its live Python modules. Consequently, ordinary Python edits in
either repository take effect in the next container process without rebuilding
the image.

A rebuild is required only when dependency locks, CUDA/Blender setup, the
neutral runtime entrypoint, Kimodo native inputs, or Infinigen native-extension
inputs change.
