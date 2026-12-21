"""Validated configuration and result contracts for saved-scene rendering."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from infinigen2.exporters.render_cycles import DenoiseMode
from infinigen2.exporters.util.blender_render import DisplacementMode

OutputPass = Literal["rgb", "depth", "object_index"]
OUTPUT_PASSES: tuple[OutputPass, ...] = ("rgb", "depth", "object_index")
StaticPolicy = Literal["tagged", "off"]


@dataclass(frozen=True)
class RenderConfig:
    scene_path: Path
    output_root: Path
    camera_names: tuple[str, ...]
    start_frame: int
    end_frame: int
    fps: int
    width: int
    height: int
    samples: int
    exr_reader_python: Path | None
    seed: int = 0
    scene_package_manifest: Path | None = None
    min_samples: int = 1
    device_type: str = "OPTIX"
    denoise_mode: DenoiseMode = DenoiseMode.OPENIMAGEDENOISE
    displacement_mode: DisplacementMode = DisplacementMode.BUMP
    chunk_size: int | None = None
    resume: bool = False
    overwrite: bool = False
    output_passes: tuple[OutputPass, ...] = OUTPUT_PASSES
    encode_mpeg4: bool = False
    ffmpeg_path: str = "ffmpeg"
    mpeg4_quality: int = 5
    output_fps: int | None = None
    persistent_data: bool = True
    static_preprocess: bool = True
    static_culling: StaticPolicy = "tagged"
    culling_margin_m: float = 0.5
    actor_recipe_path: Path | None = None
    actor_validation_path: Path | None = None
    capture_actor_surfaces: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "scene_path", Path(self.scene_path).expanduser().resolve()
        )
        object.__setattr__(
            self, "output_root", Path(self.output_root).expanduser().resolve()
        )
        if self.exr_reader_python is not None:
            object.__setattr__(
                self,
                "exr_reader_python",
                Path(self.exr_reader_python).expanduser().resolve(),
            )
        if self.scene_package_manifest is not None:
            manifest = Path(self.scene_package_manifest).expanduser().resolve()
            if not manifest.is_file():
                raise FileNotFoundError(manifest)
            object.__setattr__(self, "scene_package_manifest", manifest)
        for name in ("actor_recipe_path", "actor_validation_path"):
            value = getattr(self, name)
            if value is not None:
                path = Path(value).expanduser().resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                object.__setattr__(self, name, path)
        if (self.actor_recipe_path is None) != (self.actor_validation_path is None):
            raise ValueError(
                "actor_recipe_path and actor_validation_path must be provided together"
            )
        if not isinstance(self.capture_actor_surfaces, bool):
            raise TypeError("capture_actor_surfaces must be a boolean")
        if self.capture_actor_surfaces and self.actor_recipe_path is None:
            raise ValueError("actor surface capture requires actor recipe metadata")
        if not self.camera_names:
            raise ValueError("at least one camera name is required")
        if len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("camera names must be unique")
        if any(not name for name in self.camera_names):
            raise ValueError("camera names cannot be empty")
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("frame range must be inclusive and non-empty")
        for name in ("fps", "width", "height", "samples", "min_samples"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**31
        ):
            raise ValueError("seed must be an integer in [0, 2**31)")
        if self.min_samples > self.samples:
            raise ValueError("min_samples cannot exceed samples")
        if self.chunk_size is not None and self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.resume and self.overwrite:
            raise ValueError("resume and overwrite are mutually exclusive")
        unknown_passes = set(self.output_passes) - set(OUTPUT_PASSES)
        if unknown_passes:
            raise ValueError(f"unsupported output passes: {sorted(unknown_passes)}")
        if not self.output_passes:
            raise ValueError("at least one output pass is required")
        if len(set(self.output_passes)) != len(self.output_passes):
            raise ValueError("output passes must be unique")
        object.__setattr__(
            self,
            "output_passes",
            tuple(name for name in OUTPUT_PASSES if name in self.output_passes),
        )
        if self.has_ground_truth and (
            self.exr_reader_python is None
            or not self.exr_reader_python.is_file()
            or not os.access(self.exr_reader_python, os.X_OK)
        ):
            raise ValueError(
                "exr_reader_python must be an existing executable file: "
                f"{self.exr_reader_python}"
            )
        if self.encode_mpeg4:
            if "rgb" not in self.output_passes:
                raise ValueError("MPEG-4 encoding requires the rgb output pass")
            executable = shutil.which(self.ffmpeg_path)
            if executable is None:
                raise ValueError(f"ffmpeg executable not found: {self.ffmpeg_path}")
            object.__setattr__(self, "ffmpeg_path", executable)
        if not 1 <= self.mpeg4_quality <= 31:
            raise ValueError("mpeg4_quality must be between 1 and 31")
        if self.output_fps is None:
            object.__setattr__(self, "output_fps", self.fps)
        if (
            isinstance(self.output_fps, bool)
            or not isinstance(self.output_fps, int)
            or self.output_fps <= 0
        ):
            raise ValueError("output_fps must be positive")
        sensor_width = 18 * self.width / self.height
        if not float(sensor_width).is_integer():
            raise ValueError(
                "resolution is incompatible with Infinigen camera calibration: "
                "18 * width / height must be an integer"
            )
        if self.device_type != "OPTIX":
            raise ValueError("device_type must be OPTIX")
        if self.denoise_mode is DenoiseMode.BEST:
            raise ValueError(
                "denoise_mode must be exact; BEST would introduce fallback"
            )
        if not isinstance(self.persistent_data, bool):
            raise ValueError("persistent_data must be a boolean")
        if not isinstance(self.static_preprocess, bool):
            raise ValueError("static_preprocess must be a boolean")
        if self.static_culling not in {"tagged", "off"}:
            raise ValueError("static_culling must be 'tagged' or 'off'")
        if (
            isinstance(self.culling_margin_m, bool)
            or not isinstance(self.culling_margin_m, (int, float))
            or self.culling_margin_m < 0.0
        ):
            raise ValueError("culling_margin_m must be nonnegative")
        object.__setattr__(self, "culling_margin_m", float(self.culling_margin_m))

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1

    @property
    def has_ground_truth(self) -> bool:
        return "depth" in self.output_passes or "object_index" in self.output_passes

    @property
    def effective_chunk_size(self) -> int:
        return self.frame_count if self.chunk_size is None else self.chunk_size

    @property
    def chunks(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (start, min(start + self.effective_chunk_size - 1, self.end_frame))
            for start in range(
                self.start_frame,
                self.end_frame + 1,
                self.effective_chunk_size,
            )
        )


@dataclass(frozen=True)
class RenderResult:
    output_root: Path
    camera_names: tuple[str, ...]
    frame_count: int


__all__ = ["OUTPUT_PASSES", "OutputPass", "RenderConfig", "RenderResult"]
