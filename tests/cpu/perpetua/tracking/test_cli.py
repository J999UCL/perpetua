# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from perpetua.pipelines.shared.tracking.cli import (
    build_parser,
    script_arguments,
)


def test_script_arguments_support_blender_separator() -> None:
    assert script_arguments(["scene.blend", "--", "merge", "--work-root", "x"]) == [
        "merge",
        "--work-root",
        "x",
    ]


def test_evaluate_shard_parser() -> None:
    arguments = build_parser().parse_args(
        [
            "evaluate-shard",
            "--work-root",
            "work",
            "--shard-index",
            "2",
            "--shard-count",
            "8",
        ]
    )
    assert arguments.stage == "evaluate-shard"
    assert arguments.shard_index == 2
    assert arguments.shard_count == 8


def test_tracking_commands_accept_shared_progress_arguments() -> None:
    arguments = build_parser().parse_args(
        [
            "all",
            "--inputs",
            "prepared",
            "--work-root",
            "work",
            "--output-root",
            "tracking",
            "--progress-path",
            "progress.json",
            "--progress-log-path",
            "track.log",
            "--pipeline-stages",
            "environment",
            "render",
            "track",
            "--completed-stages",
            "environment",
            "render",
            "--timing-history",
            "timings.jsonl",
            "--progress-profile",
            "composed-run",
        ]
    )
    assert arguments.progress_path == Path("progress.json")
    assert arguments.pipeline_stages == ["environment", "render", "track"]
    assert arguments.completed_stages == ["environment", "render"]


def test_candidate_defaults_match_tracking_contract() -> None:
    arguments = build_parser().parse_args(
        [
            "candidates",
            "--inputs",
            "prepared",
            "--work-root",
            "work",
        ]
    )
    assert arguments.points_per_view == 5120
    assert arguments.actor_fraction == 0.30
    assert arguments.anchor_interval_seconds == 60.0
    assert not hasattr(arguments, "rgb_template")
    assert not hasattr(arguments, "skip_input_hashes")
    assert arguments.backend == "warp"
    assert arguments.device == "cuda:0"
    assert arguments.visibility_batch_frames == 32


def test_candidate_parser_accepts_one_camera() -> None:
    arguments = build_parser().parse_args(
        [
            "candidates",
            "--inputs",
            "prepared",
            "--work-root",
            "work",
        ]
    )
    assert arguments.inputs == Path("prepared")


def test_prepare_inputs_parser_keeps_preparation_explicit() -> None:
    arguments = build_parser().parse_args([
        "prepare-inputs", "--scene-package", "scene", "--render-package", "render",
        "--output-root", "inputs", "--archive", "tracking-inputs.tar", "--local-links",
        "--capture-actor-surfaces", "--copy-workers", "4",
    ])
    assert arguments.scene_package == Path("scene")
    assert arguments.render_package == Path("render")
    assert arguments.output_root == Path("inputs")
    assert arguments.archive == Path("tracking-inputs.tar")
    assert arguments.local_links
    assert arguments.capture_actor_surfaces
    assert arguments.copy_workers == 4


def test_actor_preparation_parser_uses_already_local_inputs() -> None:
    arguments = build_parser().parse_args([
        "prepare-actor-surfaces", "--scene-package", "scene",
        "--render-package", "render", "--inputs", "prepared",
    ])
    assert arguments.inputs == Path("prepared")
    assert arguments.scene_package == Path("scene")
    assert arguments.render_package == Path("render")
