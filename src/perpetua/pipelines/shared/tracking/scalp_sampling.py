"""Fixed scalp exclusion for the shared SMPL-X actor topology."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SMPLX_VERTEX_COUNT = 10475


@lru_cache(maxsize=1)
def _scalp_regions() -> tuple[np.ndarray, np.ndarray]:
    document = json.loads(
        (Path(__file__).parent / "assets" / "smplx_scalp.json").read_text()
    )
    mask = np.zeros(SMPLX_VERTEX_COUNT, dtype=bool)
    mask[document["vertex_ids"]] = True
    protected = np.zeros(SMPLX_VERTEX_COUNT, dtype=bool)
    protected[document["protected_vertex_ids"]] = True
    return mask, protected


def actor_sampling_faces(vertex_count: int, triangles: np.ndarray) -> np.ndarray:
    """Return original face indices eligible for area-weighted sampling.

    The fixed vertex mask applies to SMPL-X's 10,475-vertex topology. Other
    actor topologies retain their existing sampling behavior. The full scalp
    and forehead have priority, including scalp/neck overlaps. A one-ring face
    margin excludes border samples while protecting the remaining facial
    features and ears.
    """
    faces = np.arange(len(triangles), dtype=np.int64)
    if vertex_count == SMPLX_VERTEX_COUNT:
        scalp, protected = _scalp_regions()
        touching = np.any(scalp[triangles], axis=1)
        margin = scalp.copy()
        margin[triangles[touching].ravel()] = True
        excluded = np.any(margin[triangles], axis=1)
        excluded &= ~np.any(protected[triangles], axis=1)
        faces = faces[~excluded]
    return faces
