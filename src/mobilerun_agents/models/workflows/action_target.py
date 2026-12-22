from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from mobilerun.models.screen import ProjectedElement, ScreenView

from mobilerun_agents.config.settings import COORDINATE_GRID
from mobilerun_agents.utils.screen.elements import element_label


@dataclass(frozen=True)
class ActionTarget:
    index: int | None = None
    point: tuple[int, int] | None = None
    node: ProjectedElement | None = None
    focused: bool = False

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"index"} if self.index is not None else {"x", "y"})

    def label(self, limit: int | None = 60) -> str:
        if self.node is not None:
            return element_label(self.node, limit, focused=self.focused)
        return str(self.point)

    def identity(self) -> tuple[object, ...]:
        if self.node is not None:
            return (
                self.node.class_name,
                self.node.resource_id,
                self.label(limit=None),
                self.node.bounds,
            )
        assert self.point is not None
        return tuple(n // COORDINATE_GRID for n in self.point)

    @classmethod
    def resolve(
        cls, name: str, args: Mapping[str, object], ui: ScreenView | None
    ) -> ActionTarget | None:
        index = args.get("index")
        if type(index) is int and ui is not None and (node := ui.element(index)) is not None:
            return cls(index=index, node=node, focused=ui.focused_index == node.index)
        if name.rsplit(".", 1)[-1] in {"tap", "long_press", "long_press_at"}:

            def rounded(value: object) -> int | None:
                if type(value) is int:
                    return value
                return round(value) if type(value) is float and isfinite(value) else None

            x, y = (rounded(args.get(key)) for key in ("x", "y"))
            if x is not None and y is not None:
                point = (x, y)
                if ui is not None and (node := cls._element_at(ui, point)) is not None:
                    return cls(point=point, node=node, focused=ui.focused_index == node.index)
                return cls(point=point)
        return None

    @staticmethod
    def _element_at(ui: ScreenView, point: tuple[int, int]) -> ProjectedElement | None:
        """Resolve a unique visible target without assuming sibling draw order."""
        x, y = point
        rows = {row.index: row for row in ui.elements}
        parents: set[int] = set()
        hits: list[ProjectedElement] = []
        for row in ui.elements:
            if row.bounds is None or row.visible is False:
                continue
            left, top, right, bottom = row.bounds
            if not (left <= x < right and top <= y < bottom):
                continue
            visited = {row.index}
            parent = row.parent_index
            while (
                parent is not None
                and parent not in visited
                and (ancestor := rows.get(parent)) is not None
            ):
                if ancestor.visible is False:
                    break
                visited.add(parent)
                parent = ancestor.parent_index
            else:
                hits.append(row)
                parents.update(visited - {row.index})
        leaves = [row for row in hits if row.index not in parents]
        return leaves[0] if len(leaves) == 1 else None
