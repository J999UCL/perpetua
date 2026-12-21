# Copyright 2026 Jeet Thakwani
# SPDX-License-Identifier: Apache-2.0

import pytest

from perpetua.pipelines.indoor.actor.repair_windows import (
    collision_repair_sections,
    select_collision_repair_section,
)

SECTIONS = ((0, 120), (120, 240), (240, 360))


def test_maps_failures_to_complete_motion_sections():
    assert collision_repair_sections([25, 119, 120, 241], SECTIONS) == SECTIONS


def test_deduplicates_multiple_failures_in_one_section():
    assert collision_repair_sections([5, 6, 100], SECTIONS) == ((0, 120),)


def test_returns_no_sections_without_failures():
    assert collision_repair_sections([], SECTIONS) == ()


def test_prefers_section_with_deepest_collision():
    assert select_collision_repair_section(
        [25, 241],
        SECTIONS,
        penetration_by_frame={25: 0.1, 241: 0.4},
    ) == (240, 360)


def test_rejects_empty_sections():
    with pytest.raises(ValueError, match="positive length"):
        collision_repair_sections([1], ((0, 0),))


def test_rejects_frames_outside_the_timeline():
    with pytest.raises(ValueError, match="outside"):
        collision_repair_sections([360], SECTIONS)
