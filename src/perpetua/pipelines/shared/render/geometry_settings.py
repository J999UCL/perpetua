"""Use render modifier settings when evaluating meshes outside Cycles."""


def use_render_geometry(objects):
    for obj in objects:
        for modifier in obj.modifiers:
            modifier.show_viewport = modifier.show_render
            if modifier.type == "SUBSURF":
                modifier.levels = modifier.render_levels
