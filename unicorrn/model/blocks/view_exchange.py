"""Exchange among the copies of one point, each held by another image of its scene: a
copy reads the other copies of the same point by attention, or nothing::

    x_v ← x_v + P · Σ_{u ≠ v} a_vu · V x̂_u,
    a_vu = exp(s_vu) / (1 + Σ_{w ≠ v} exp(s_vw)),    s_vu = Q x̂_v · K x̂_u / √d,

with ``x̂`` the normalised tokens. The one in the denominator is the choice of reading
nothing, a score of zero beside those of the copies. It lets the scores say how much the
others are worth however few they are, and leaves a copy that they tell nothing, and the
only copy of a point, as it is.
"""

import math
from collections.abc import Sequence
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import Tensor, nn

CROSS_VIEW_BLOCKS_KEY = "CROSS_VIEW_BLOCKS"
_PARTS = 3


def scene_spans(scenes: Sequence[int]) -> list[tuple[int, int]]:
    """The batch positions ``[start, stop)`` of each scene's images, which follow one
    another, scenes in their batch order.

    Args:
        scenes: Images of each scene.
    """
    stops = accumulate(scenes)
    spans = [(stop - count, stop) for stop, count in zip(stops, scenes)]
    return spans


class ViewExchange(nn.Module):
    """Attention among the copies of every point of a scene (module formula)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        """Build the layer at its random initialisation.

        Args:
            dim: Width of the point tokens.
            num_heads: Attention heads, dividing the width.
            qkv_bias: Whether the query, key and value projections carry a bias.
            norm_layer: Normalisation applied to the tokens before they are read.
        """
        super().__init__()
        self.num_heads = num_heads
        self.norm = norm_layer(dim)
        self.qkv = nn.Linear(dim, dim * _PARTS, bias=qkv_bias)
        # Without a bias, so that nothing read adds nothing.
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, tokens: Tensor, offset: Tensor, scenes: Sequence[int]) -> Tensor:
        """The tokens after every copy has read the other copies of its point.

        Args:
            tokens: Point tokens of every copy ``[N, C]``, the copies of a scene
                following one another with their points in one order.
            offset: Cumulative rows of the copies.
            scenes: Copies of each scene.
        """
        ends = [0, *offset.tolist()]
        exchanged = []
        for start, stop in scene_spans(scenes):
            rows = tokens[ends[start] : ends[stop]]
            read = self._read_others(rows.unflatten(0, (stop - start, -1)))
            exchanged.append(rows + read)
        return torch.cat(exchanged)

    def _read_others(self, copies: Tensor) -> Tensor:
        """What every copy reads from the other copies of its point, ``[V · M, C]``. The
        attention is written out: its groups are many and tiny, where a kernel made for
        long sequences spends most of its work on padding.

        Args:
            copies: Tokens of the copies of one scene ``[V, M, C]``.
        """
        count, points, width = copies.shape
        heads = self.num_heads
        qkv = self.qkv(self.norm(copies))
        qkv = qkv.reshape(count, points, _PARTS, heads, width // heads)
        # A group for every point and head: (M · H, V, D).
        q, k, v = qkv.permute(2, 1, 3, 0, 4).flatten(1, 2).unbind(0)
        # The scores in single precision, as an attention kernel keeps them for its
        # softmax.
        with torch.autocast(copies.device.type, enabled=False):
            scores = torch.bmm(q.float(), k.float().transpose(1, 2))
        scores = scores / math.sqrt(q.shape[-1])
        own = torch.eye(count, dtype=torch.bool, device=copies.device)
        scores = F.pad(scores.masked_fill(own, -math.inf), (0, 1))
        weights = scores.softmax(dim=-1)[..., :count].to(v.dtype)
        attended = torch.bmm(weights, v).unflatten(0, (points, heads))
        read = self.proj(attended.permute(2, 0, 1, 3).reshape(count * points, width))
        return read


def keep_fresh_exchange(
    model: nn.Module, state: dict[str, Tensor]
) -> dict[str, Tensor]:
    """A copy of ``state`` in which every exchange layer it holds nothing of keeps the
    tensors the model was built with, so weights saved before the layers existed still
    cover the model.

    Args:
        model: Model the state is about to be loaded into.
        state: Checkpoint tensors keyed like the model's.
    """
    kept = dict(state)
    for name, module in model.named_modules():
        if isinstance(module, ViewExchange):
            own = {f"{name}.{key}": value for key, value in module.state_dict().items()}
            if not own.keys() & kept.keys():
                kept.update(own)
    return kept
