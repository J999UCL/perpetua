<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img src="docs/media/logo-light.svg" alt="Perpetua" width="300">
  </picture>
</h1>

<p align="center">Synthetic multi-view video with 3D point tracks</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#examples">Examples</a> ·
  <a href="docs/index.md">Docs</a> ·
  <a href="https://arxiv.org/abs/2609.01899">Paper</a> ·
  <a href="#citation">Cite</a>
</p>

Perpetua generates synthetic multi-view point-tracking data. It builds indoor
rooms with [Infinigen](https://github.com/princeton-vl/infinigen), adds moving
human actors and synchronized cameras, renders the scene with Blender Cycles,
and exports point tracks with visibility.

## What you get

- RGB video from several synchronized, moving cameras
- 3D point tracks on people and the room, with visibility in every view
- Depth and camera calibration for every frame

## Quick start

You need Linux x86-64 with an NVIDIA GPU, plus a few licensed files that are
[not included here](#what-you-need-to-supply).

```bash
git clone --recurse-submodules https://github.com/J999UCL/perpetua.git
cd perpetua
```

1. Place the licensed files as described in [docs/assets.md](docs/assets.md).
2. Build the runtime image and install it with
   [docs/installation.md](docs/installation.md).
3. Generate a scene:

```bash
./scripts/run-container.sh \
  --root /data/perpetua-install \
  --manifest configs/runs/indoor/single-room-pointtracking-4actors-240.toml \
  --gpu 0 \
  --name livingroom01
```

## Examples

![Four synchronized cameras with ground-truth tracks drawn on top](docs/media/tracks.webp)

*One generated bedroom seen by four moving cameras. Each colour is the same
physical point in every view, and the tails show where it was over the last 0.4
seconds. White points are on the room.*

| Living room | Kitchen | Dining room |
| --- | --- | --- |
| ![Living room clip](docs/media/living-room.webp) | ![Kitchen clip](docs/media/kitchen.webp) | ![Dining room clip](docs/media/dining-room.webp) |

## What you need to supply

This repository contains code only. It does not include SMPL-X, BEDLAM, model
weights or a prebuilt runtime image.

- **SMPL-X and BEDLAM**: register and download them yourself.
- **Kimodo, Llama 3 and LLM2Vec weights**: the installer downloads these with
  your Hugging Face token. Accept the terms on each model page first.
- **Runtime image**: build it from the included `Dockerfile`.

Several of these are limited to non-commercial research, which can also affect
what you may do with the data you generate. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Run a batch

To run several scenes in one container:

```bash
./scripts/run-container-batch.sh \
  --root /data/perpetua-install \
  --gpu 0 \
  --count 24 \
  --parallel 5 \
  --name perpetua-24
```

A batch builds one environment at a time while earlier scenes continue through
the later stages. It does not retry failed scenes. Each successful output holds
`scene.blend` and a `tracking/` directory. Logs, timings and resource usage are
saved at the batch root.

## Configure a run

A run is described by a TOML file in `configs/runs/`:

```toml
[pipeline]
kind = "indoor"
name = "single-room-pointtracking"
frame_count = 240
actor_count = 4
view_count = 4
seed = "random"
room_type = "LivingRoom"
room_area_m2 = 100.0
lens_mm = 50.0
image_width = 512
image_height = 512
render_samples = 16
points_per_view = 5120
actor_fraction = 0.30
scene_stages = ["environment", "route", "actor", "camera", "package"]
post_stages = ["render", "track"]

[stages]
environment = "../../defaults/indoor/environment/single-room-living-room.toml"
route = "../../defaults/indoor/route/adam-4actors.toml"
actor = "../../defaults/indoor/actor/default-360.toml"
camera = "../../defaults/indoor/camera/single-room-sdf-adam.toml"

[postprocess]
render = "../../defaults/indoor/render/pointtracking.toml"
tracking = "../../defaults/indoor/tracking/default.toml"
```

`seed = "random"` draws a new seed and records it with the run, so the scene can
be reproduced. Room types are `LivingRoom`, `Bedroom`, `DiningRoom`, `Kitchen`
and `Bathroom`.

Some files in `configs/runs/indoor/` start from an earlier run, for example
`single-room-camera-only.toml`. Replace `YOUR_RUN` and `YOUR_SCENE` in them with
your own output paths.

`configs/defaults/` holds the settings for each stage. Changing a file there
affects every run that references it.

`--set` overrides one setting without editing the file:

```bash
  --set 'pipeline.room_type="Bathroom"'
```

## Command line

Inside the runtime:

```bash
perpetua run --help      # generate a scene, then render and track it
perpetua render --help   # render an existing scene package
perpetua track --help    # track an existing render package
```

## Documentation

See [docs/index.md](docs/index.md) for the pipeline guides, cloud deployment and
testing.

`third_party/infinigen` is a submodule pointing at
[perpetua-infinigen](https://github.com/J999UCL/perpetua-infinigen), a modified
copy of Infinigen. Its `PERPETUA_CHANGES.md` lists what differs from upstream.

## Citation

Perpetua was developed for [TAPVid-MV](https://tapvidmv.github.io/). If you use
it, please cite both this repository and the paper:

```bibtex
@software{thakwani2026perpetua,
  title  = {Perpetua},
  author = {Jeet Thakwani},
  year   = {2026},
  url    = {https://github.com/J999UCL/perpetua}
}

@misc{koppula2026tapvidmv,
  title         = {TAPVid-MV: A Benchmark for Tracking Any Point in 3D Across Multiple Views},
  author        = {Skanda Koppula and Frano Rajic and Abdullah Faiz Ur Rahman and Yi Yang and Ignacio Rocco and Jeet Thakwani and Rishabh Kabra and Andrew Zisserman and Joao Carreira and Siyu Tang and Carl Doersch and Gabriel Brostow},
  year          = {2026},
  eprint        = {2609.01899},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.01899}
}
```

## Licence

Perpetua's own code is licensed under [Apache-2.0](LICENSE). Infinigen, Blender,
Kimodo, SMPL-X and BEDLAM keep their own terms, listed in
[THIRD_PARTY.md](THIRD_PARTY.md).
