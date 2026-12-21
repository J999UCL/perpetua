# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

from dataclasses import FrozenInstanceError, replace

import pytest

from perpetua.pipelines.indoor.actor.prompt_schedule import (
    DEFAULT_SEGMENT_COUNT,
    DEFAULT_SEGMENT_FRAMES,
    DEFAULT_TOTAL_FRAMES,
    PromptCatalog,
    PromptCatalogEntry,
    PromptMode,
    PromptSchedule,
    PromptScheduleError,
    build_prompt_schedule,
    prompt_catalog_from_json,
    prompt_catalog_to_json,
    prompt_schedule_from_json,
    prompt_schedule_to_json,
)


def _contexts(mode):
    if mode is PromptMode.LOCOMOTION:
        names = (
            "start",
            "locomotion_to_locomotion",
            "in_place_to_locomotion",
        )
    else:
        names = (
            "start",
            "locomotion_to_in_place",
            "in_place_to_in_place",
        )
    return {name: f"{name}: perform the requested action." for name in names}


def _entry(action_id, mode, index):
    return PromptCatalogEntry(
        action_id=action_id,
        mode=mode,
        base_prompt=f"Perform {action_id}.",
        context_variants=_contexts(mode),
        audited_speed_mps=1.0 + index * 0.1 if mode is PromptMode.LOCOMOTION else 0.0,
        audited_root_drift_m=0.2 + index * 0.01,
        audited_envelope_radius_m=0.6 + index * 0.01,
        audited_envelope_height_m=1.8 + index * 0.01,
    )


def _catalog():
    return PromptCatalog(
        (
            _entry("walk-cautiously", PromptMode.LOCOMOTION, 0),
            _entry("jog-forward", PromptMode.LOCOMOTION, 1),
            _entry("sidestep", PromptMode.LOCOMOTION, 2),
            _entry("dance-in-place", PromptMode.IN_PLACE, 0),
            _entry("wave", PromptMode.IN_PLACE, 1),
            _entry("look-around", PromptMode.IN_PLACE, 2),
        )
    )


def test_catalog_entries_are_immutable_and_canonical():
    entry = _entry("Walk Cautiously", PromptMode.LOCOMOTION, 0)

    assert entry.action_id == "walk-cautiously"
    with pytest.raises(FrozenInstanceError):
        entry.action_id = "changed"
    with pytest.raises(TypeError):
        entry.context_variants["start"] = "changed"


def test_catalog_requires_complete_contexts_and_audited_measurements():
    with pytest.raises(PromptScheduleError, match="incomplete"):
        PromptCatalogEntry(
            action_id="walk",
            mode=PromptMode.LOCOMOTION,
            base_prompt="Walk.",
            context_variants={"start": "Start walking."},
            audited_speed_mps=1.0,
            audited_root_drift_m=0.1,
            audited_envelope_radius_m=0.5,
            audited_envelope_height_m=1.8,
        )

    with pytest.raises(PromptScheduleError, match="positive audited_speed"):
        replace(_entry("walk", PromptMode.LOCOMOTION, 0), audited_speed_mps=0.0)

    with pytest.raises(PromptScheduleError, match="finite and non-negative"):
        replace(
            _entry("dance", PromptMode.IN_PLACE, 0),
            audited_root_drift_m=float("nan"),
        )


def test_schedule_has_exact_duration_balance_and_run_constraints():
    schedule = build_prompt_schedule(_catalog(), seed=42)

    assert schedule.fps == 30
    assert schedule.duration_seconds == 600
    assert schedule.total_frames == DEFAULT_TOTAL_FRAMES
    assert len(schedule.segments) == DEFAULT_SEGMENT_COUNT
    assert all(
        segment.frame_count == DEFAULT_SEGMENT_FRAMES
        for segment in schedule.segments
    )
    assert schedule.segments[0].start_frame == 0
    assert schedule.segments[-1].end_frame_exclusive == DEFAULT_TOTAL_FRAMES
    assert sum(
        segment.mode is PromptMode.LOCOMOTION for segment in schedule.segments
    ) == 30
    assert sum(
        segment.mode is PromptMode.IN_PLACE for segment in schedule.segments
    ) == 30
    assert all(
        left.action_id != right.action_id
        for left, right in zip(schedule.segments, schedule.segments[1:])
    )

    run_length = 1
    for left, right in zip(schedule.segments, schedule.segments[1:]):
        run_length = run_length + 1 if left.mode is right.mode else 1
        assert run_length <= 2


def test_schedule_is_seeded_and_independent_of_catalog_order():
    catalog = _catalog()
    reversed_catalog = PromptCatalog(tuple(reversed(catalog.entries)))

    forward = build_prompt_schedule(catalog, seed="scene-17")
    reverse = build_prompt_schedule(reversed_catalog, seed="scene-17")
    different = build_prompt_schedule(catalog, seed="scene-18")

    assert forward == reverse
    assert forward.to_json() == reverse.to_json()
    assert forward.catalog_digest == reverse.catalog_digest
    assert forward != different


def test_schedule_uses_context_specific_prompt_variants():
    catalog = _catalog()
    entries = {entry.action_id: entry for entry in catalog.entries}
    schedule = build_prompt_schedule(catalog, seed=7)

    for index, segment in enumerate(schedule.segments):
        expected_context = (
            "start"
            if index == 0
            else (
                f"{schedule.segments[index - 1].mode.value}_to_"
                f"{segment.mode.value}"
            )
        )
        assert segment.context == expected_context
        assert segment.prompt == entries[segment.action_id].prompt_for(expected_context)


def test_catalog_and_schedule_round_trip_through_json():
    catalog = _catalog()
    schedule = build_prompt_schedule(catalog, seed=913)

    restored_catalog = prompt_catalog_from_json(prompt_catalog_to_json(catalog))
    restored_schedule = prompt_schedule_from_json(
        prompt_schedule_to_json(schedule, indent=2)
    )

    assert restored_catalog == catalog
    assert restored_catalog.digest == catalog.digest
    assert restored_schedule == schedule


def test_schedule_json_and_constructor_validation_are_strict():
    schedule = build_prompt_schedule(_catalog(), seed=42)
    malformed = schedule.to_dict()
    malformed["unexpected"] = True

    with pytest.raises(PromptScheduleError, match="invalid keys"):
        PromptSchedule.from_dict(malformed)

    with pytest.raises(PromptScheduleError, match="60 segments"):
        replace(schedule, segments=schedule.segments[:-1])

    repeated = list(schedule.segments)
    repeated[1] = replace(
        repeated[1],
        action_id=repeated[0].action_id,
        mode=repeated[0].mode,
        context=f"{repeated[0].mode.value}_to_{repeated[0].mode.value}",
        audited_speed_mps=repeated[0].audited_speed_mps,
        audited_root_drift_m=repeated[0].audited_root_drift_m,
        audited_envelope_radius_m=repeated[0].audited_envelope_radius_m,
        audited_envelope_height_m=repeated[0].audited_envelope_height_m,
    )
    with pytest.raises(PromptScheduleError, match="repeat an action"):
        replace(schedule, segments=tuple(repeated))
