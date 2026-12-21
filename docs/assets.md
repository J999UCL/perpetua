# Assets

Perpetua reads licensed files from an `assets` directory that you fill in. For a
local install with `--root /data/perpetua-install`, that directory is
`/data/perpetua-install/perpetua-data/assets`.

```text
assets/
├── smplx/
│   └── smplx-models.zip
└── bedlam/active/
    ├── bedlam_body_textures_meshcapade/
    │   └── smpl/MC_texture_skintones/<group>/skin/*.png
    ├── bedlam_smplx_textures_clothing/
    │   └── smplx_textures_clothing_2048_20220905a/*.png
    └── bedlam_accessories/
        ├── shoes/texture_maps/<shoe>/color_map.png
        └── grooms/
```

## SMPL-X

Register at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/), download the
SMPL-X Blender add-on, and save the zip as `smplx-models.zip`. It must contain
`smplx_blender_addon/data/smplx_model_lh_20230302.blend`. The installer checks
that model's SHA-256 against `runtime/deployment-lock.toml` and stops if it is a
different version.

## BEDLAM

Register at [bedlam.is.tue.mpg.de](https://bedlam.is.tue.mpg.de/) and download
the body textures, clothing textures, shoes and hair grooms. Extract them into
the layout above. `APPROVED_GROOM_FILENAMES` in
`src/perpetua/pipelines/indoor/actor/appearance.py` lists the groom files that
must be present.

The installer checks that the three top-level directories exist. It does not
check every texture.

## Model weights

The installer downloads the models listed in `runtime/deployment-lock.toml` from
Hugging Face at pinned revisions, about 17.5 GB in total. Your token needs access
to each of them, including the gated Llama 3 model.
