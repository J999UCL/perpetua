import ast
import inspect

from perpetua.pipelines.indoor.actor import blender_assembly


def _function_tree(function) -> ast.AST:
    return ast.parse(inspect.getsource(function))


def _called_names(function) -> list[str]:
    names = []
    for node in ast.walk(_function_tree(function)):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.append(node.func.attr)
    return names


def test_per_actor_assembly_skips_navigation_and_validation() -> None:
    calls = set(_called_names(blender_assembly._assemble_actor_from_manifest))

    assert calls.isdisjoint(
        {
            "adapt_blender_scene",
            "build_indoor_navigation",
            "root_path_diagnostics",
            "route_alignment_report",
            "select_compact_collision_frames",
            "_initial_collision_validation",
            "_block_room_report",
            "_section_validation_records",
        }
    )


def test_multi_actor_assembly_has_no_pairwise_separation_gate() -> None:
    names = {
        node.id
        for node in ast.walk(_function_tree(blender_assembly.prepare_actor_scene))
        if isinstance(node, ast.Name)
    }

    assert "pairwise" not in names
    assert "minimum_pair_separation" not in names
    assert "required_pair_separation" not in names


def test_multi_actor_scene_is_saved_once_after_in_memory_assembly() -> None:
    assert _called_names(blender_assembly._assemble_actor_from_manifest).count(
        "save_as_mainfile"
    ) == 0
    assert _called_names(blender_assembly.prepare_actor_scene).count(
        "save_as_mainfile"
    ) == 1
