from enum import StrEnum

from pydantic import BaseModel, ConfigDict

STEPS = 4
EDGES = sum(2 + node for node in range(STEPS))


class CellType(StrEnum):
    FRONT = "front"
    MIDDLE = "middle"
    REAR = "rear"
    REDUCTION = "reduction"


class SpaceKind(StrEnum):
    HETEROGENEOUS = "heterogeneous"
    HOMOGENEOUS = "homogeneous"


class PruneScore(StrEnum):
    TYPE_MEAN = "type_mean"
    EDGE_MAX = "edge_max"


DARTS_OPS = (
    "skip_connect",
    "sep_conv_3x3",
    "sep_conv_5x5",
    "dil_conv_3x3",
    "dil_conv_5x5",
    "max_pool_3x3",
    "avg_pool_3x3",
)

HETEROGENEOUS_OPS: dict[CellType, tuple[str, ...]] = {
    CellType.FRONT: (
        "sep_conv_3x3",
        "sep_conv_5x5",
        "dil_conv_3x3",
        "skip_connect",
    ),
    CellType.MIDDLE: (
        "sep_conv_3x3",
        "sep_conv_5x5",
        "dil_conv_3x3",
        "dil_conv_5x5",
        "skip_connect",
    ),
    CellType.REAR: ("sep_conv_3x3", "dil_conv_3x3", "skip_connect"),
    CellType.REDUCTION: (
        "sep_conv_3x3",
        "sep_conv_5x5",
        "max_pool_3x3",
        "avg_pool_3x3",
    ),
}


class SearchSpace(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: SpaceKind

    def ops(self, *, cell_type: CellType) -> tuple[str, ...]:
        match self.kind:
            case SpaceKind.HETEROGENEOUS:
                return HETEROGENEOUS_OPS[cell_type]
            case SpaceKind.HOMOGENEOUS:
                return DARTS_OPS

    def types_with(self, op: str) -> list[CellType]:
        return [c for c in CellType if op in self.ops(cell_type=c)]

    def all_ops(self) -> list[str]:
        return sorted({op for c in CellType for op in self.ops(cell_type=c)})


def cell_layout(*, cells: int) -> list[CellType]:
    first, second = cells // 3, 2 * cells // 3
    layout = []
    for index in range(cells):
        if index in {first, second}:
            layout.append(CellType.REDUCTION)
        elif index < first:
            layout.append(CellType.FRONT)
        elif index < second:
            layout.append(CellType.MIDDLE)
        else:
            layout.append(CellType.REAR)
    return layout
