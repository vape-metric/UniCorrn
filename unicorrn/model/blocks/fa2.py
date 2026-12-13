"""FlashAttention-2 behind the fork's attention call sites, through the build PyTorch
ships. The kernel computes exact attention, so routing a module through it changes no
parameter and no function, and unlike FlashAttention-4 its backward runs on every card
with bf16.
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel


def half_attention(
    q: Tensor, k: Tensor, v: Tensor, softmax_scale: float, dropout_p: float = 0.0
) -> Tensor:
    """Dense attention for callers in any dtype: fp32 inputs run in bf16, the autocast
    dtype, and the result comes back in the value dtype.

    Args:
        q: Queries ``(B, N, H, D)``.
        k: Keys ``(B, M, H, D)``.
        v: Values ``(B, M, H, D)``.
        softmax_scale: Logit scale.
        dropout_p: Dropout on the attention weights.

    Raises:
        RuntimeError: If the inputs suit no flash kernel; no other one takes over.
    """
    dtype = torch.bfloat16 if v.dtype == torch.float32 else v.dtype
    heads_first = (t.to(dtype).transpose(1, 2) for t in (q, k, v))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(
            *heads_first, dropout_p=dropout_p, scale=softmax_scale
        )
    return out.transpose(1, 2).to(v.dtype)
