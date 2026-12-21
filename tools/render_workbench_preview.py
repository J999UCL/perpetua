"""Render one animated camera as a low-cost Blender Workbench preview."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    values = list(sys.argv[1:] if argv is None else argv)
    if "--" in values:
        values = values[values.index("--") + 1 :]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--ffmpeg-path", default="ffmpeg")
    parser.add_argument("--video-codec", default="h264_nvenc")
    parser.add_argument("--video-bitrate", default="2M")
    parser.add_argument("--progress-path", type=Path)
    parser.add_argument("--progress-log-path", type=Path)
    parser.add_argument("--pipeline-stages", nargs="+")
    parser.add_argument("--completed-stages", nargs="*")
    parser.add_argument("--timing-history", type=Path)
    parser.add_argument("--progress-profile")
    parser.add_argument("--render-frame-offset", type=int, default=0)
    parser.add_argument("--render-frame-total", type=int)
    parser.add_argument("--render-final-camera", action="store_true")
    args = parser.parse_args(values)
    if args.start_frame < 0 or args.end_frame < args.start_frame:
        raise ValueError("frame range must be inclusive and non-empty")
    if args.width <= 0 or args.height <= 0:
        raise ValueError("preview resolution must be positive")
    if args.fps is not None and args.fps <= 0:
        raise ValueError("preview fps must be positive")
    if not args.video_codec or not args.video_bitrate:
        raise ValueError("preview video settings must be nonempty")
    return args


def _encode_mp4(args: argparse.Namespace, output: Path, fps: int) -> Path:
    ffmpeg = shutil.which(args.ffmpeg_path)
    if ffmpeg is None:
        raise ValueError(f"ffmpeg executable not found: {args.ffmpeg_path}")
    codec = args.video_codec
    if codec == "h264_nvenc":
        encoders = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
        if "h264_nvenc" not in encoders:
            codec = "libx264"
    video = output / "video.mp4"
    temporary = output / ".video.tmp.mp4"
    temporary.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(args.start_frame),
        "-i",
        str(output / "frame_%04d.png"),
        "-frames:v",
        str(args.end_frame - args.start_frame + 1),
        "-c:v",
        codec,
        "-b:v",
        args.video_bitrate,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    subprocess.run(command, check=True)
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg did not produce {temporary}")
    os.replace(temporary, video)
    return video


def main(argv: Sequence[str] | None = None) -> int:
    import bpy

    args = _arguments(argv)
    reporter = None
    if args.progress_path is not None:
        from perpetua.pipelines.shared.progress import (
            PipelineProgressReporter,
        )

        reporter = PipelineProgressReporter(
            args.progress_path,
            stages=tuple(args.pipeline_stages or ("render",)),
            completed_stages=tuple(args.completed_stages or ()),
            history_path=args.timing_history,
            profile=args.progress_profile,
            log_path=args.progress_log_path,
        )
        reporter.stage_started("render", log_path=args.progress_log_path)
        reporter.phase("rendering Workbench preview", camera=args.camera_name)
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    camera = bpy.data.objects.get(args.camera_name)
    if camera is None or camera.type != "CAMERA":
        raise ValueError(f"camera not found: {args.camera_name}")

    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    fps = args.fps
    if fps is None:
        scene_fps = scene.render.fps / scene.render.fps_base
        if not scene_fps.is_integer():
            raise ValueError("preview requires an integer Blender scene fps")
        fps = int(scene_fps)

    output.mkdir(parents=True)
    total_frames = args.end_frame - args.start_frame + 1
    progress_total = (
        total_frames if args.render_frame_total is None else args.render_frame_total
    )
    for frame in range(args.start_frame, args.end_frame + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        scene.render.filepath = str(output / f"frame_{frame:04d}.png")
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result:
            raise RuntimeError(f"Workbench render failed at frame {frame}: {result}")
        if reporter is not None:
            reporter.units(
                args.render_frame_offset + frame - args.start_frame + 1,
                progress_total,
                "rendering Workbench preview",
                camera=args.camera_name,
                frame=frame,
            )

    if reporter is not None:
        reporter.phase("encoding Workbench preview", camera=args.camera_name)
    video = _encode_mp4(args, output, fps)

    (output / "preview_manifest.json").write_text(
        json.dumps(
            {
                "camera_name": args.camera_name,
                "end_frame": args.end_frame,
                "engine": scene.render.engine,
                "fps": fps,
                "frame_count": args.end_frame - args.start_frame + 1,
                "height": args.height,
                "start_frame": args.start_frame,
                "video": video.name,
                "video_bitrate": args.video_bitrate,
                "video_codec": args.video_codec,
                "width": args.width,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if reporter is not None and args.render_final_camera:
        reporter.stage_completed("render")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
