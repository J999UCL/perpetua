from types import SimpleNamespace

from perpetua.pipelines.indoor import hooks


def _room(identifier, x0, x1, y0, y1):
    return {
        "id": identifier,
        "polygon": {
            "exterior": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            "holes": [],
        },
    }


def test_single_room_metrics_use_only_the_furnished_room():
    document = {
        "furnished_room_ids": ["target"],
        "rooms": (
            _room("target", 0.0, 10.0, 0.0, 10.0),
            _room("other", 10.0, 30.0, 0.0, 20.0),
        ),
        "portals": (),
    }

    area, expressive_fraction, has_square = hooks._layout_metrics(
        document, "single", 1.25, 3.0
    )

    assert area == 100.0
    assert expressive_fraction == 0.5625
    assert has_square


def test_single_room_requires_square_expressive_space():
    document = {
        "furnished_room_ids": ["target"],
        "rooms": (_room("target", 0.0, 10.0, 0.0, 5.0),),
        "portals": (),
    }

    area, expressive_fraction, has_square = hooks._layout_metrics(
        document, "single", 1.25, 3.0
    )

    assert area == 50.0
    assert expressive_fraction == 0.375
    assert not has_square


def test_multi_room_metrics_use_largest_door_reachable_open_plan_component():
    document = {
        "furnished_room_ids": [],
        "rooms": (
            _room("living", 0.0, 5.0, 0.0, 10.0),
            _room("kitchen", 5.0, 10.0, 0.0, 10.0),
            _room("bedroom", 10.0, 15.0, 0.0, 10.0),
            _room("isolated", 30.0, 36.0, 0.0, 5.0),
        ),
        "portals": (
            {
                "connector_type": "open",
                "connection_kind": "open_plan",
                "rooms": ("living", "kitchen"),
                "width_m": 4.0,
            },
            {
                "connector_type": "door",
                "connection_kind": "doorway",
                "rooms": ("kitchen", "bedroom"),
                "width_m": 1.1,
            },
        ),
    }

    area, expressive_fraction, has_square = hooks._layout_metrics(
        document, "multi", 1.25, 3.0
    )

    assert area == 150.0
    assert expressive_fraction > 0.0
    assert has_square


def test_hook_aligns_support_objects_before_writing_layout_metadata(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        hooks,
        "_brighten_indoor_lights",
        lambda: calls.append(("lights",)),
    )
    monkeypatch.setattr(
        hooks,
        "_align_support_objects",
        lambda context: calls.append(("align", context)),
    )
    monkeypatch.setattr(
        hooks,
        "write_indoor_layout_manifest",
        lambda context, path: calls.append(("manifest", context, path)),
    )
    context = SimpleNamespace(
        output_folder=tmp_path,
        state=object(),
        scene_seed=7,
        solver=object(),
        solved_rooms=(object(),),
    )
    pipeline_hooks = hooks.IndoorPipelineHooks()

    pipeline_hooks.after_population(context)

    assert calls == [
        ("lights",),
        ("align", context),
        ("manifest", context, tmp_path / "scene_layout.json"),
    ]
    assert not (tmp_path / "solver_residuals.json").exists()
