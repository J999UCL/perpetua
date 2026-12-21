# Procedural Indoor Scene Packages

`perpetua run` with an indoor manifest is the supported
end-to-end indoor command.
It runs exactly one deterministic sequence:

1. Resolve a compact semantic room program, let Infinigen generate the complete
   environment, then audit its final collision geometry and save
   `scene_program.json`, `scene_quality.json`, `scene_layout.json`,
   `MaskTag.json`, and `solve_state.json`.
2. Run the NVIDIA Kimodo/SMPL-X actor service against that environment.
3. Run the validation-aware CUDA camera service against the animated actor
   scene, using the original environment `MaskTag.json` for semantics.
4. Validate all three accepted stages, assemble the canonical scene package,
   authenticate it, and atomically promote it to `--output-dir`.

There is no alternate environment generator, retry seed, or relaxed validation
path. A failed environment, actor, or camera stage stops the request.

## Output and work directories

The public output contains only the canonical scene package:

```text
<output-dir>/
├── scene_package.json
├── scene.blend
├── environment/
│   ├── scene_layout.json
│   ├── scene_program.json
│   ├── scene_quality.json
│   ├── MaskTag.json
│   └── solve_state.json
├── actor/
│   ├── actor_recipe.json
│   └── actor_validation.json
├── camera/
│   ├── camera_recipe.json
│   └── camera_validation.json
└── final_validation.json
```

Environment scenes, actor candidates, Kimodo logs, camera diagnostics, stage
markers, and the package-under-construction remain under `--work-dir`. The work
and output directories must share a filesystem so the completed package can be
promoted atomically.

Each request hashes the complete Infinigen, actor, camera, runtime, floor-plan,
and Gin configuration. `--resume` reuses only stages whose completion marker,
request digest, artifact list, and artifact hashes all match. An interrupted
stage restarts from its beginning; accepted earlier stages remain reusable.
`--overwrite` and `--resume` are mutually exclusive.

After updating only the pipeline repository, use
`--resume-from-request /path/to/old/run/request.json` to continue an incomplete
run created by the previous pipeline commit. This explicit mode keeps the old
request intact, requires every generation and runtime input to match, requires
the image, Infinigen commit, and runtime artifact to remain unchanged, and
revalidates the recorded inputs and artifacts of every completed stage. New
stages run against the current source commit, and the published package records
the current request digest and runtime identity. The flag is mutually exclusive
with `--resume` and `--overwrite`.

## Command

```bash
perpetua run configs/runs/indoor/single-room-full.toml \
  --run-root outputs/indoor_scene \
  --runtime-profile deployed \
  --set indoor.seed=42
```

The manifest selects reusable environment, route, actor, camera, render, and
tracking presets. Typed `--set` overrides adjust an existing leaf without
reintroducing machine-specific paths into a run configuration.

The host validates the container Python and external Kimodo runtime before
starting. Every Blender stage validates the pinned Blender, Infinigen native
extensions, runtime identity, Warp version, and requested CUDA device before it
does work.
