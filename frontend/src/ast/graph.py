"""Explicit execution graph data; opcode names belong to the selected target."""

from dataclasses import dataclass
from enum import Enum
from .layout import TileMajorLayout
from .common import DataType, MemorySpace, ImmediateValue


class ExecutionResource(str, Enum):
    LOAD = "load"
    STORE = "store"
    MATRIX = "matrix"
    ARITHMETIC = "arithmetic"
    SPECIAL_FUNCTION = "special_function"
    SHUFFLE = "shuffle"


@dataclass(frozen=True)
class KernelTensor:
    id: int
    name: str
    shape: tuple[int | str, ...]
    strides: tuple[int | str, ...]
    dtype: DataType
    tier: MemorySpace
    preloaded: bool
    read_only: bool
    tile_major: TileMajorLayout | None


@dataclass(frozen=True)
class CTA:
    id: int
    sm: int | None
    warps: int
    shared_bytes: int
    register_bytes: int


@dataclass(frozen=True)
class ArchInstruction:
    id: int
    name: str
    opcode: str
    resource: ExecutionResource
    cta: int
    warp: int
    tensor: int | None
    tile: tuple[int, ...]
    dtype: DataType
    leading_dim: int | None
    after_issue: tuple[int, ...]
    after_complete: tuple[int, ...]
    static_args: tuple[tuple[str, ImmediateValue], ...]
    pipeline_iteration: int | None


@dataclass(frozen=True)
class PrefetchBuffer:
    slot: int
    count: int
    epoch: int


@dataclass(frozen=True)
class PrefetchRange:
    tensor: int
    offset: int
    bytes: int


@dataclass(frozen=True)
class PrefetchWindow:
    buffer: PrefetchBuffer
    consumers: tuple[int, ...]
    ranges: tuple[PrefetchRange, ...]
