"""An encoded batch of clouds with every cloud repeated once per image of its scene, so
that each image is read against a copy of its own. Row ``k`` of a repeated level copies
row ``source[k]`` of the level it repeats, the copies of a cloud following one another,
and a row of a finer level keeps pointing at the coarser row of its own copy::

    source[k] = k − shift[copy(k)],
    inverse'[k] = inverse[source[k]] + shift_coarser[copy(k)],

with ``shift`` what a copy's rows are moved by from the rows they copy.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .point_transformer_v3 import Point, offset2bincount

_PARENT = "pooling_parent"
_INVERSE = "pooling_inverse"
_AXES = 3


def repeat_point(point: Point, views: Sequence[int]) -> Point:
    """The encoded clouds with each repeated once per image of its scene, at every
    pooling level.

    Args:
        point: Encoded clouds at their coarsest level, each level holding the finer one.
        views: Images of each cloud.
    """
    repeated, _ = _repeat_chain(point, views)
    return repeated


def repeat_coarsest(point: Point, views: Sequence[int]) -> Point:
    """The coarsest level alone of the encoded clouds with each repeated once per image
    of its scene, for a reading that needs no finer level of the copies.

    Args:
        point: Encoded clouds at their coarsest level.
        views: Images of each cloud.
    """
    level = _repeat_level(point, _layout(point.offset, views))
    return level


@dataclass(frozen=True)
class _Layout:
    """Where the rows of a repeated level come from.

    Attributes:
        source: Row of the repeated level's original each of its rows copies.
        rows: Rows of every copy.
        shift: What the rows of every copy are moved by from the rows they copy.
    """

    source: Tensor
    rows: Tensor
    shift: Tensor


def _repeat_chain(point: Point, views: Sequence[int]) -> tuple[Point, _Layout]:
    """A level and every finer level it holds, repeated, with the level's own layout.

    Args:
        point: The level to repeat.
        views: Images of each cloud.
    """
    layout = _layout(point.offset, views)
    level = _repeat_level(point, layout)
    if _PARENT in point.keys():
        parent, parent_layout = _repeat_chain(point[_PARENT], views)
        moved = torch.repeat_interleave(layout.shift, parent_layout.rows)
        level[_INVERSE] = point[_INVERSE][parent_layout.source] + moved
        level[_PARENT] = parent
    return level, layout


def _layout(offset: Tensor, views: Sequence[int]) -> _Layout:
    """The layout of a level repeated per image (module formula).

    Args:
        offset: Cumulative rows of the level's clouds.
        views: Images of each cloud.
    """
    per_cloud = offset2bincount(offset)
    counts = torch.tensor(list(views), device=offset.device)
    cloud = torch.repeat_interleave(
        torch.arange(len(counts), device=offset.device), counts
    )
    rows = per_cloud[cloud]
    shift = torch.cumsum(rows, dim=0) - rows - (offset - per_cloud)[cloud]
    positions = torch.arange(int(rows.sum()), device=offset.device)
    source = positions - torch.repeat_interleave(shift, rows)
    return _Layout(source, rows, shift)


def _repeat_level(point: Point, layout: _Layout) -> Point:
    """One level repeated: its rows gathered, every copy a cloud of the batch with its
    own place in the serialisation and in the sparse tensor.

    Args:
        point: The level to repeat.
        layout: Where the repeated rows come from.
    """
    device = layout.rows.device
    batch = torch.repeat_interleave(
        torch.arange(len(layout.rows), device=device), layout.rows
    )
    depth = point.serialized_depth
    position = point.serialized_code[:, layout.source] & ((1 << depth * _AXES) - 1)
    code = position | batch << depth * _AXES
    order = torch.argsort(code)
    ranks = torch.arange(code.shape[1], device=device).repeat(code.shape[0], 1)
    level = Point(
        feat=point.feat[layout.source],
        coord=point.coord[layout.source],
        grid_coord=point.grid_coord[layout.source],
        batch=batch,
        serialized_depth=depth,
        serialized_code=code,
        serialized_order=order,
        serialized_inverse=torch.zeros_like(order).scatter_(1, order, ranks),
        sparse_shape=point.sparse_shape,
    )
    level.sparsify()
    return level
