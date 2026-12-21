"""Blender-side smoke check for the checksum-locked SMPL-X add-on archive."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from perpetua.pipelines.indoor.actor.blender_assembly import (
    _extract_addon,
    _register_addon,
)
from perpetua.pipelines.shared.kimodo.envelope import SMPLXEnvelopeSpec


def main() -> int:
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    options = parser.parse_args(arguments)
    temporary_root = Path(os.environ["PERPETUA_RUNTIME_TEMP_ROOT"])
    with tempfile.TemporaryDirectory(
        prefix="smplx-smoke-", dir=temporary_root
    ) as temporary:
        package, model = _extract_addon(
            options.archive.resolve(strict=True), Path(temporary)
        )
        SMPLXEnvelopeSpec.from_model_file(model)
        module = _register_addon(package)
        import bpy

        assert hasattr(bpy.types, "OBJECT_OT_smplx_add_animation")
        if hasattr(module, "unregister"):
            module.unregister()
    print("Perpetua SMPL-X add-on and embedded model verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
