# Third-party components

The Apache-2.0 licence covers Perpetua's own code. It does not cover the
components below, which keep their own terms.

| Component | How Perpetua uses it | Terms |
| --- | --- | --- |
| [Infinigen](https://github.com/princeton-vl/infinigen) (modified) | Submodule | BSD 3-Clause |
| [infinigen_gpl](https://github.com/princeton-vl/infinigen_gpl) | Submodule of Infinigen, compiled into the runtime image | GPL-3.0 |
| [Blender](https://www.blender.org/about/license/) / `bpy` | Runtime dependency | GPL |
| [Kimodo](https://github.com/nv-tlabs/kimodo) code | Built into the runtime image from a pinned commit, with `runtime/patches/` applied | Apache-2.0 |
| [Kimodo-SMPLX-RP-v1](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1) weights | Downloaded by the user | NVIDIA R&D model licence, non-commercial research only |
| [Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) and LLM2Vec weights | Downloaded by the user | See each model page |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/) | Supplied by the user | Non-commercial, no redistribution |
| [BEDLAM](https://bedlam.is.tue.mpg.de/) | Supplied by the user | Non-commercial, no redistribution |

No SMPL-X or BEDLAM files and no model weights are included in this repository.
The SMPL-X and BEDLAM licences also prohibit using them to train models for
commercial use, so check them before using or sharing generated data.

If you distribute a runtime image you built, you must meet the terms of
everything inside it, including the GPL components.

`src/perpetua/pipelines/shared/tracking/assets/smplx_scalp.json` contains SMPL-X
vertex indices, not geometry. The file records the FLAME mask and vertex
correspondence it was derived from.
