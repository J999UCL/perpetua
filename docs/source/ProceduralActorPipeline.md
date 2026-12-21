# Procedural Actor Pipeline

The production path starts from a completed Infinigen scene and produces a
route-constrained NVIDIA Kimodo SMPL-X actor, validated camera motion, rendered
views, and point tracks:

```text
completed Infinigen scene
  -> scene-derived route/navigation constraints
  -> nvidia/Kimodo-SMPLX-RP-v1 in an external CUDA runtime
  -> SMPL-X assembly and collision validation
  -> schema-v3 actor_recipe.json and actor_validation.json
  -> camera planning
  -> Infinigen rendering
  -> depth-consistent TAPVid-3D tracking
```

## Runtime boundary

The pipeline deliberately uses two Python runtimes:

1. **Infinigen/Blender runtime.** Opens the completed `scene.blend`, reads
   `MaskTag.json` and `solve_state.json`, builds the navigation volume, reserves
   a collision-aware route, invokes the external runtime, imports the resulting
   AMASS motion through the official SMPL-X add-on, validates the assembled
   actor, and saves the accepted scene and contracts.
2. **External CUDA runtime.** The interpreter supplied by `--kimodo-python`
   must be able to import this package and the NVIDIA Kimodo dependencies. It
   loads `nvidia/Kimodo-SMPLX-RP-v1`, requires CUDA, consumes the generated JSON
   request and route constraint, and writes candidate motion plus a runtime
   manifest. The scene runtime launches it as:

   ```text
   <kimodo-python> -m perpetua.actor.kimodo_runtime \
     --request <work-dir>/generation_request.json
   ```

PyTorch and Kimodo stay out of the Infinigen/Blender process. Blender scene
access and SMPL-X assembly stay out of the external generation process.

## Production orchestration

Actor and camera preparation are internal stages, not standalone public
commands. Run them through a composed end-to-end manifest:

```bash
perpetua run configs/runs/indoor/single-room-full.toml \
  --run-root outputs/indoor_scene \
  --runtime-profile deployed \
  --set pipeline.seed=42
```

The manifest owns the actor schedule and its domain-specific route behavior.
Create a named actor component for a new schedule rather than passing a raw
motion timeline on the command line.

Execution is deterministic for the same inputs, ordered segments, seed, and
model/runtime versions. The scene runtime hashes the source, plans an A* route
with the audited SMPL-X clearance envelope, converts that route to Kimodo root
constraints, and ranks generated candidates. It then canonicalizes the selected
30 fps AMASS data, assembles the SMPL-X armature and mesh, checks route alignment,
envelope limits, and environment penetration, and accepts only a fully valid
candidate.

## Saved outputs

The actor output directory contains:

- `scene.blend`: accepted animated actor scene; the input scene remains intact.
- `actor_recipe.json`: schema-v3 provenance, timeline, actor object names,
  camera target, motion selection, navigation route, assembly, and hashes.
- `actor_validation.json`: schema-v3 acceptance record tied by hashes to the
  recipe and saved scene.
- `_work/route_plan.json`, `_work/generation_request.json`,
  `_work/kimodo_runtime.log`, and `_work/runtime/runtime_manifest.json`, plus
  per-candidate `motion.npz` and AMASS artifacts.
- `navigation_floorplan.png` only with `--navigation-map`; rejected Blender
  scenes only with `--save-rejected-candidates`.

Camera planning consumes the actor directory and saves a new `scene.blend` plus
`camera_recipe.json`. Rendering that scene must produce, for every configured
camera, synchronized RGB JPEGs, float32 depth arrays, integer object-ID arrays,
camera intrinsics/extrinsics, and `object-index-table.json`. Tracking consumes
those renders together with the camera scene and `actor_recipe.json`; its work
tree records candidates, audit metadata, and optional frame shards, while the
published TAPVid-3D sequence contains `tracks_xyz.npy`, `queries_xytv.npy`, and
per-view image bytes, depth, actor foreground masks, visibility, intrinsics,
and world-to-camera extrinsics.

## Failure policy

All stages are fail-fast and have no fallback path. Missing or changed inputs,
an unavailable CUDA device, a model or fps mismatch, malformed runtime output,
an unsatisfied route, failed SMPL-X assembly, collision or envelope rejection,
invalid schema-v3 hashes, camera-optimization failure, incomplete renders, or
tracking contract violations stop the stage with a nonzero result. The pipeline
does not switch models, use CPU generation, substitute another motion source,
reuse stale artifacts, relax validation, or publish a partial actor or tracking
sequence.
