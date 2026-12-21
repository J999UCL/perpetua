from collections import Counter
from pathlib import Path

import tools.queue_indoor_environments as queue
import tools.stress_route_planning as stress


def test_environment_queue_cycles_all_five_presets_four_times() -> None:
    specs = queue._scene_specs(
        count=20,
        seed_start=100,
        room_types=stress.ROOM_PRESETS,
        output_root=Path("/data/environments"),
    )

    assert [spec["scene_index"] for spec in specs] == list(range(1, 21))
    assert [spec["seed"] for spec in specs] == list(range(100, 120))
    assert Counter(spec["room_type"] for spec in specs) == {
        room_type: 4 for room_type in stress.ROOM_PRESETS
    }
    assert [spec["room_type"] for spec in specs[:5]] == list(stress.ROOM_PRESETS)
    assert set(stress.LAYOUT_ROOM_TYPES) == set(stress.ROOM_PRESETS)


def test_three_route_shards_cover_the_full_matrix_exactly_once() -> None:
    shards = [set(stress.shard_scenario_keys(index, 3)) for index in range(3)]
    combined = set().union(*shards)

    assert all(
        left.isdisjoint(right)
        for index, left in enumerate(shards)
        for right in shards[index + 1 :]
    )
    assert combined == set(stress.scenario_keys())
    assert sum(map(len, shards)) == 20 * 3 * 4
