from dataclasses import dataclass, field
from types import SimpleNamespace

from perpetua.pipelines.indoor.actor.scene_contracts import INDOOR_FLOOR_COLLECTION
from perpetua.pipelines.indoor.actor.scene_discovery import adapt_infinigen_scene


@dataclass
class FakeCollection:
    name: str
    objects: list["FakeObject"] = field(default_factory=list)

    @property
    def all_objects(self):
        return self.objects


@dataclass
class FakeObject:
    name: str
    semantics: tuple[str, ...] = ()
    type: str = "MESH"
    hide_render: bool = False
    parent: "FakeObject | None" = None
    users_collection: list[FakeCollection] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = SimpleNamespace(attributes={})

    def get(self, key):
        if key == "semantics":
            return self.semantics
        return None


def _put(collection: FakeCollection, *objects: FakeObject) -> None:
    for obj in objects:
        collection.objects.append(obj)
        obj.users_collection.append(collection)


def test_no_collision_mesh_is_visual_only_while_ordinary_mesh_remains_obstacle() -> None:
    floors = FakeCollection(INDOOR_FLOOR_COLLECTION)
    vegetation = FakeCollection("unique_assets:vegetation")
    rocks = FakeCollection("unique_assets:rocks")
    floor = FakeObject("floor")
    visual_bush = FakeObject("visual_bush", semantics=("no-collision",))
    hard_boulder = FakeObject("hard_boulder")
    _put(floors, floor)
    _put(vegetation, visual_bush)
    _put(rocks, hard_boulder)

    adapter = adapt_infinigen_scene(
        [floor, visual_bush, hard_boulder],
        [floors, vegetation, rocks],
    )

    assert adapter.obstacle_objects == (hard_boulder,)
