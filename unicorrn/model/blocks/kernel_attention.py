from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor
from xformers.ops import memory_efficient_attention

# Channels an attended position is padded to and split among the heads, so that its place
# among them decides the head a coordinate is read from.
COORDINATE_CHANNELS = 4
# What the positions of tokens span, by their number of axes: normalised image coordinates
# and points of the unit sphere.
_SPANS = {2: (0.0, 1.0), 3: (-1.0, 1.0)}
# Value columns per axis and unit length that carry a position through the kernel.
_COLUMNS_PER_UNIT = 8


def gaussian_augment(q, k):
    """Augmented (q', k') whose scaled dot product is -|q - k|^2 / C.

    Args:
        q: Queries ``(B, H, Nq, C)``.
        k: Keys ``(B, H, Nk, C)``.
    """
    q_norm = torch.sum(q ** 2, dim=-1, dtype=q.dtype, keepdim=True)
    k_norm = torch.sum(k ** 2, dim=-1, dtype=k.dtype, keepdim=True)
    q_filler = torch.zeros(*q_norm.shape[:-1], 6, dtype=q.dtype, device=q.device)
    k_filler = torch.zeros(*k_norm.shape[:-1], 6, dtype=k.dtype, device=k.device)
    q_prime = torch.cat([2.0 * q, torch.ones_like(q_norm), -q_norm, q_filler], dim=-1)
    k_prime = torch.cat([k, -k_norm, torch.ones_like(k_norm), k_filler], dim=-1)
    return q_prime, k_prime


def gaussian_memory_efficient_attn(q, k, v, **kwargs):
    q_prime, k_prime = gaussian_augment(q, k)
    attn_out = memory_efficient_attention(
        q_prime, k_prime, v, scale=1 / q.shape[-1], **kwargs
    )

    return attn_out


def gaussian_located_attn(
    q: Tensor, k: Tensor, v: Tensor, kpos: Tensor, attention: Callable[..., Tensor]
) -> tuple[Tensor, Tensor]:
    """The Gaussian attention over ``v`` and the position every head attends to, both from
    the same kernel call.

    With ``A`` a query's attention weights, ``c_k`` the position of key ``k`` and ``o`` an
    offset, the value column ``c_k - o`` comes out as

        y(o) = sum_k A_k (c_k - o) = m - o,    m = sum_k A_k c_k,

    since the weights sum to one: a line in ``o`` that crosses zero at the attended
    position ``m``. The kernel rounds a value in proportion to its size, so ``m`` is read
    off the columns on either side of the crossing, where the values are smallest; their
    ratio also cancels a sum of weights that rounding moves off one.

    Args:
        q: Queries ``(B, N, H, C)``.
        k: Keys ``(B, M, H, C)``.
        v: Values ``(B, M, H, C)``.
        kpos: Positions of the keys ``(B, M, axes)``, on two axes or three.
        attention: Dense attention over ``(B, N, H, D)`` tokens and a logit scale.

    Returns:
        The attended values ``(B, N, H, C)`` and positions ``(B, N, H, axes)``.
    """
    low, high = _SPANS[kpos.shape[-1]]
    count = int(_COLUMNS_PER_UNIT * (high - low))
    offsets = torch.linspace(low, high, count, dtype=kpos.dtype, device=kpos.device)
    lines = (kpos[..., None] - offsets).flatten(-2)
    values = torch.cat([v, lines[:, :, None].expand(-1, -1, v.shape[2], -1)], dim=-1)
    # The kernels take queries, keys and values of one width; zero columns change no product.
    width = values.shape[-1]
    q_prime, k_prime = (F.pad(x, (0, width - x.shape[-1])) for x in gaussian_augment(q, k))
    out = attention(q_prime, k_prime, values, softmax_scale=1 / q.shape[-1])
    attended, lines = out.split([v.shape[-1], lines.shape[-1]], dim=-1)
    positions = _crossing(lines.unflatten(-1, (-1, count)), offsets)
    return attended, positions


def _crossing(lines: Tensor, offsets: Tensor) -> Tensor:
    """Where the falling lines sampled at ``offsets`` cross zero, from the sample before the
    crossing and the one after it; beyond the samples from the last and the first, whose
    wide base keeps the rounding of such large values small.

    Args:
        lines: Samples ``(..., J)`` of every line.
        offsets: Offsets ``(J,)``, ascending.
    """
    positive = (lines > 0).sum(-1, keepdim=True)
    before, after = (positive - 1) % len(offsets), positive % len(offsets)
    above, below = lines.gather(-1, before), lines.gather(-1, after)
    width = offsets[after] - offsets[before]
    crossing = offsets[before] + width * above / (above - below)
    return crossing.squeeze(-1)


def _split_and_concat_multi_head(tensors, H):
    multi_head_out = []
    dim_per_head = []
    for x in tensors:
        *prefix, D = x.shape
        assert D % H == 0, f"{D} channels not divisible by {H} heads"
        _dim = D // H
        multi_head_out.append(x.view(*prefix, H, _dim))
        dim_per_head.append(_dim)

    return torch.cat(multi_head_out, dim=-1), dim_per_head


def _recover_concat_multi_head(concat_tensor, dim_per_head):
    *prefix, total_dim = concat_tensor.shape

    tensors = []
    offset = 0
    for _dim in dim_per_head:
        part = concat_tensor[..., offset: offset + _dim]
        tensors.append(part.view(*prefix, -1).contiguous())
        offset += _dim

    return tensors
