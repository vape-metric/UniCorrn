"""
LitePT model

Author: Yuanwen Yue (yuayue@ethz.ch)
Please cite our work if the code is helpful to you.
"""

import copy
from functools import partial
from addict import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import spconv.pytorch as spconv
import torch_scatter
from timm.layers import DropPath
from torch.utils.checkpoint import checkpoint

try:
    import flash_attn
except ImportError:
    flash_attn = None

from ...utils.config import configurable, optional_float
from ..blocks import fa4
from ..blocks.attention_kernels import ATTN_KERNEL_KEY, FA4, FLASH, check_kernel
from ..blocks.head_widening import MIN_HEAD_DIM_KEY, PACKED_QKV, head_width, rotate_first
from ..blocks.point_transformer_v3 import (
    Point,
    PointModule,
    PointSequential,
    offset2bincount,
)
from ..grad_ckpt import grad_checkpointing_enabled
from .build import ENCODER_REGISTRY
from .point_transformer_v3 import DEFAULT_ORDER

try:
    import pointrope as _kernels

    class PointROPE_func(torch.autograd.Function):

        @staticmethod
        def forward(ctx, tokens, positions, base, F0=1):
            ctx.save_for_backward(positions)
            ctx.saved_base = base
            ctx.saved_F0 = F0
            # tokens = tokens.clone() # uncomment this if inplace doesn't work
            _kernels.pointrope(tokens, positions, base, F0)
            ctx.mark_dirty(tokens)
            return tokens

        @staticmethod
        def backward(ctx, grad_res):
            positions, base, F0 = ctx.saved_tensors[0], ctx.saved_base, ctx.saved_F0
            # The kernel rotates in place and needs a contiguous tensor; the gradient of a
            # rotated slice of a wider head arrives strided.
            grad_res = grad_res.contiguous()
            _kernels.pointrope(grad_res, positions, base, -F0)
            ctx.mark_dirty(grad_res)
            return grad_res, None, None, None

    class PointROPE(torch.nn.Module):
        def __init__(self, freq=100.0, F0=1.0):
            super().__init__()
            self.base = freq
            self.F0 = F0

        def forward(self, tokens, positions):
            tokens = tokens.transpose(1, 2).contiguous()
            positions = positions.contiguous()
            tokens = PointROPE_func.apply(tokens, positions, self.base, self.F0)
            return tokens.transpose(1, 2).contiguous()

except Exception as e:
    print(
        f"[PointROPE] CUDA implementation unavailable ({type(e).__name__}: {e}). "
        "Using slower Pytorch fallback."
    )

    class PointROPE(torch.nn.Module):

        def __init__(self, freq=100.0, F0=1.0):
            super().__init__()
            self.base = freq
            self.F0 = F0
            self.cache = {}

        def get_cos_sin(self, D, seq_len, device, dtype):
            if (D, seq_len, device, dtype) not in self.cache:
                inv_freq = self.F0 / (
                    self.base ** (torch.arange(0, D, 2).float().to(device) / D)
                )
                t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
                freqs = torch.einsum("i,j->ij", t, inv_freq).to(dtype)
                freqs = torch.cat((freqs, freqs), dim=-1)
                cos = freqs.cos()
                sin = freqs.sin()
                self.cache[D, seq_len, device, dtype] = (cos, sin)
            return self.cache[D, seq_len, device, dtype]

        @staticmethod
        def rotate_half(x):
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        def apply_rope1d(self, tokens, pos1d, cos, sin):
            assert pos1d.ndim == 2
            cos = torch.nn.functional.embedding(pos1d, cos)[:, None, :, :]
            sin = torch.nn.functional.embedding(pos1d, sin)[:, None, :, :]
            return (tokens * cos) + (self.rotate_half(tokens) * sin)

        def forward(self, tokens, positions, max_seqlen=None):
            """
            input:
                * tokens: batch_size x nheads x ntokens x dim
                * positions: batch_size x ntokens x 3 (xyz position of each token)
            output:
                * tokens after appplying PointROPE (batch_size x nheads x ntokens x dim)
            """
            assert (
                tokens.size(3) % 3 == 0
            ), "number of dimensions should be a multiple of three"
            D = tokens.size(3) // 3
            assert positions.ndim == 3 and positions.shape[-1] == 3  # Batch, Seq, 3
            seq_len = int(positions.max()) + 1 if max_seqlen is None else max_seqlen + 1
            # One table per power-of-two length, so the cache stays bounded whatever the
            # clouds' extents; a longer table changes no rotation, rows are read by index.
            seq_len = 1 << (seq_len - 1).bit_length()
            cos, sin = self.get_cos_sin(D, seq_len, tokens.device, tokens.dtype)
            # split features into three parts along the feature dimension, and apply rope1d on each subspace
            x, y, z = tokens.chunk(3, dim=-1)
            x = self.apply_rope1d(x, positions[:, :, 0], cos, sin)
            y = self.apply_rope1d(y, positions[:, :, 1], cos, sin)
            z = self.apply_rope1d(z, positions[:, :, 2], cos, sin)
            tokens = torch.cat((x, y, z), dim=-1)
            return tokens


class PointROPEAttention(PointModule):
    head_projections = PACKED_QKV

    def __init__(
        self,
        channels,
        num_heads,
        patch_size,
        rope_freq,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        order_index=0,
        attn_kernel: str = FLASH,
        min_head_dim: int | None = None,
    ):
        super().__init__()
        assert channels % num_heads == 0
        check_kernel(attn_kernel, (FLASH, FA4), type(self).__name__, attn_drop)
        self.attn_kernel = attn_kernel
        self.channels = channels
        self.num_heads = num_heads
        self.native_head_dim = channels // num_heads
        self.head_dim = head_width(channels, num_heads, min_head_dim)
        self.scale = qk_scale or self.native_head_dim ** -0.5
        self.order_index = order_index

        self.patch_size = patch_size
        self.attn_drop = attn_drop

        inner = num_heads * self.head_dim
        self.qkv = torch.nn.Linear(channels, inner * 3, bias=qkv_bias)
        self.proj = torch.nn.Linear(inner, channels)
        self.proj_drop = torch.nn.Dropout(proj_drop)
        self.softmax = torch.nn.Softmax(dim=-1)

        # pointrope
        self.rope = PointROPE(freq=rope_freq)

    @torch.no_grad()
    def get_padding_and_inverse(self, point):
        pad_key = "pad"
        unpad_key = "unpad"
        cu_seqlens_key = "cu_seqlens_key"
        if (
            pad_key not in point.keys()
            or unpad_key not in point.keys()
            or cu_seqlens_key not in point.keys()
        ):
            offset = point.offset
            bincount = offset2bincount(offset)
            bincount_pad = (
                torch.div(
                    bincount + self.patch_size - 1,
                    self.patch_size,
                    rounding_mode="trunc",
                )
                * self.patch_size
            )
            # only pad point when num of points larger than patch_size
            mask_pad = bincount > self.patch_size
            bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
            _offset = nn.functional.pad(offset, (1, 0))
            _offset_pad = nn.functional.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
            pad = torch.arange(_offset_pad[-1], device=offset.device)
            unpad = torch.arange(_offset[-1], device=offset.device)
            cu_seqlens = []
            for i in range(len(offset)):
                unpad[_offset[i] : _offset[i + 1]] += _offset_pad[i] - _offset[i]
                if bincount[i] != bincount_pad[i]:
                    pad[
                        _offset_pad[i + 1]
                        - self.patch_size
                        + (bincount[i] % self.patch_size) : _offset_pad[i + 1]
                    ] = pad[
                        _offset_pad[i + 1]
                        - 2 * self.patch_size
                        + (bincount[i] % self.patch_size) : _offset_pad[i + 1]
                        - self.patch_size
                    ]
                pad[_offset_pad[i] : _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
                cu_seqlens.append(
                    torch.arange(
                        _offset_pad[i],
                        _offset_pad[i + 1],
                        step=self.patch_size,
                        dtype=torch.int32,
                        device=offset.device,
                    )
                )
            point[pad_key] = pad
            point[unpad_key] = unpad
            point[cu_seqlens_key] = nn.functional.pad(
                torch.concat(cu_seqlens), (0, 1), value=_offset_pad[-1]
            )
        return point[pad_key], point[unpad_key], point[cu_seqlens_key]

    def forward(self, point):

        H = self.num_heads
        K = self.patch_size
        D = self.head_dim

        pad, unpad, cu_seqlens = self.get_padding_and_inverse(point)

        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]

        # padding and reshape feat and batch for serialized point patch
        qkv = self.qkv(point.feat)[order]  # [N, C]

        ## apply pointrope
        pos = point.grid_coord[order]  # [N, 3]
        pos = pos.reshape(-1, 3).unsqueeze(0)

        q, k, v = qkv.half().chunk(3, dim=-1)
        q = q.reshape(-1, H, D).transpose(0, 1)[None]  # [1, H, N, head_dim]
        k = k.reshape(-1, H, D).transpose(0, 1)[None]  # [1, H, N, head_dim]

        q = self._rotate(q, pos)  # [1, H, N, head_dim]
        k = self._rotate(k, pos)  # [1, H, N, head_dim]

        # [N, H, head_dim] each. spconv's sparse CPE has no half-precision kernel in
        # this build, so the module runs in fp32 and only the attention input is cast,
        # matching how PTv3 feeds flash-attn in this repo.
        q = q.squeeze(0).transpose(0, 1)
        k = k.squeeze(0).transpose(0, 1)
        v = v.reshape(-1, H, D)
        if self.attn_kernel == FA4:
            feat = fa4.varlen_attention(q, k, v, cu_seqlens, self.patch_size, self.scale)
        else:
            feat = self._flash_attention(q, k, v, cu_seqlens)
        feat = feat.reshape(-1, H * D).to(qkv.dtype)
        feat = feat[inverse]

        # ffn
        feat = self.proj(feat)
        feat = self.proj_drop(feat)
        point.feat = feat
        return point

    def _rotate(self, tokens: Tensor, positions: Tensor) -> Tensor:
        """PointROPE over the native part of every head, in fp32 as the kernel wants.

        Args:
            tokens: ``[1, H, N, head_dim]`` queries or keys.
            positions: ``[1, N, 3]`` grid coordinates.
        """
        rotated = rotate_first(self.rope, tokens.float(), positions, self.native_head_dim)
        return rotated.to(tokens.dtype)

    def _flash_attention(self, q: Tensor, k: Tensor, v: Tensor, cu_seqlens: Tensor) -> Tensor:
        """flash-attn v2 over the patches, from the packed ``[N, 3, H, head_dim]`` input.

        Args:
            q: Rotated queries ``[N, H, head_dim]``, fp16.
            k: Rotated keys, same layout.
            v: Values, same layout.
            cu_seqlens: Int32 patch boundaries.
        """
        if flash_attn is None:
            raise ImportError(
                "LitePT forward requires flash_attn, but it is not installed. "
                "Please install flash_attn to run LitePT attention."
            )
        return flash_attn.flash_attn_varlen_qkvpacked_func(
            torch.stack([q, k, v], dim=1).half(),
            cu_seqlens,
            max_seqlen=self.patch_size,
            dropout_p=self.attn_drop if self.training else 0,
            softmax_scale=self.scale,
        )


class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def in_single_precision(module: PointModule, point: Point) -> Point:
    """Run a point module in single precision, whatever mixed precision surrounds it.

    Args:
        module: The module to run; it reads the features and the cached sparse tensor.
        point: The cloud, whose features and sparse tensor are recast in place.
    """
    with torch.autocast(device_type=point.feat.device.type, enabled=False):
        point.feat = point.feat.float()
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return module(point)


class Block(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size=48,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        order_index=0,
        cpe_indice_key=None,
        enable_conv=True,
        enable_attn=True,
        rope_freq=100.0,
        attn_kernel: str = FLASH,
        min_head_dim: int | None = None,
    ):
        super().__init__()
        self.channels = channels
        self.pre_norm = pre_norm

        self.enable_conv = enable_conv
        self.enable_attn = enable_attn

        if self.enable_conv:
            self.conv = PointSequential(
                spconv.SubMConv3d(
                    channels,
                    channels,
                    kernel_size=3,
                    bias=True,
                    indice_key=cpe_indice_key,
                ),
                nn.Linear(channels, channels),
                norm_layer(channels),
            )
        else:
            self.norm0 = PointSequential(
                norm_layer(channels),
            )

        if self.enable_attn:
            self.norm1 = PointSequential(norm_layer(channels))
            self.attn = PointROPEAttention(
                channels=channels,
                patch_size=patch_size,
                rope_freq=rope_freq,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                order_index=order_index,
                attn_kernel=attn_kernel,
                min_head_dim=min_head_dim,
            )
            self.norm2 = PointSequential(norm_layer(channels))
            self.mlp = PointSequential(
                MLP(
                    in_channels=channels,
                    hidden_channels=int(channels * mlp_ratio),
                    out_channels=channels,
                    act_layer=act_layer,
                    drop=proj_drop,
                )
            )
            self.drop_path = PointSequential(
                DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            )

    def forward(self, point: Point):
        if (
            grad_checkpointing_enabled()
            and self.training
            and torch.is_grad_enabled()
            and point.feat.requires_grad
        ):
            return checkpoint(self._forward_copy, point, point.feat, use_reentrant=False)
        return self._forward(point)

    def _forward_copy(self, point: Point, feat):
        # Recompute from a shallow copy (the block reassigns keys on its input Point); the
        # feature tensor argument makes the checkpoint restore the CUDA RNG for DropPath.
        point = copy.copy(point)
        point.feat = feat
        return self._forward(point)

    def _sparse_conv(self, point: Point):
        # spconv's inference path has no half-precision kernel for this convolution, so
        # under an outer autocast eval runs it in fp32 (the conv reads the cached sparse
        # tensor, which is re-wrapped too); training is untouched.
        if self.training:
            return self.conv(point)
        return in_single_precision(self.conv, point)

    def _forward(self, point: Point):
        if self.enable_conv:
            shortcut = point.feat
            point = self._sparse_conv(point)
            point.feat = shortcut + point.feat
        else:
            point = self.norm0(point)

        if self.enable_attn:
            shortcut = point.feat
            if self.pre_norm:
                point = self.norm1(point)
            point = self.drop_path(self.attn(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm1(point)

            shortcut = point.feat
            if self.pre_norm:
                point = self.norm2(point)
            point = self.drop_path(self.mlp(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm2(point)

        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class SceneNorm(nn.BatchNorm1d):
    """BatchNorm1d that normalises by the batch's own statistics in every mode.

    VAPE trains one scene per step, so the network only ever saw per-scene moments; the
    running averages mix scenes of different datasets, and normalising by them at
    inference shifts the features away from what the weights were fitted to (same
    checkpoint, 40 scenes: median translation error 1.25 m with running statistics,
    0.48 m with batch statistics). The running buffers are kept and still updated in
    training, so checkpoints load strictly either way.
    """

    def forward(self, x):
        momentum = self.momentum if self.training else 0.0
        return F.batch_norm(
            x, self.running_mean, self.running_var, self.weight, self.bias, True, momentum, self.eps
        )


class GridPooling(PointModule):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=2,
        norm_layer=None,
        act_layer=None,
        reduce="max",
        shuffle_orders=True,
        traceable=True,  # record parent and cluster
        re_serialization=False,
        serialization_order="z",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.stride = stride
        assert reduce in ["sum", "mean", "min", "max"]
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable

        self.proj = nn.Linear(in_channels, out_channels)
        if norm_layer is not None:
            self.norm = PointSequential(norm_layer(out_channels))
        if act_layer is not None:
            self.act = PointSequential(act_layer())

        self.re_serialization = re_serialization
        self.serialization_order = serialization_order

    def forward(self, point: Point):
        if "grid_coord" in point.keys():
            grid_coord = point.grid_coord
        elif {"coord", "grid_size"}.issubset(point.keys()):
            grid_coord = torch.div(
                point.coord - point.coord.min(0)[0],
                point.grid_size,
                rounding_mode="trunc",
            ).int()
        else:
            raise AssertionError(
                "[gird_coord] or [coord, grid_size] should be include in the Point"
            )
        grid_coord = torch.div(grid_coord, self.stride, rounding_mode="trunc")
        grid_coord = grid_coord | point.batch.view(-1, 1) << 48
        grid_coord, cluster, counts = torch.unique(
            grid_coord,
            sorted=True,
            return_inverse=True,
            return_counts=True,
            dim=0,
        )
        grid_coord = grid_coord & ((1 << 48) - 1)
        # indices of point sorted by cluster, for torch_scatter.segment_csr
        _, indices = torch.sort(cluster)
        # index pointer for sorted point, for torch_scatter.segment_csr
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        # head_indices of each cluster, for reduce attr e.g. code, batch
        head_indices = indices[idx_ptr[:-1]]
        point_dict = Dict(
            feat=torch_scatter.segment_csr(
                self.proj(point.feat)[indices], idx_ptr, reduce=self.reduce
            ),
            coord=torch_scatter.segment_csr(
                point.coord[indices], idx_ptr, reduce="mean"
            ),
            grid_coord=grid_coord,
            batch=point.batch[head_indices],
        )
        if "origin_coord" in point.keys():
            point_dict["origin_coord"] = torch_scatter.segment_csr(
                point.origin_coord[indices], idx_ptr, reduce="mean"
            )
        if "condition" in point.keys():
            point_dict["condition"] = point.condition
        if "context" in point.keys():
            point_dict["context"] = point.context
        if "name" in point.keys():
            point_dict["name"] = point.name
        if "split" in point.keys():
            point_dict["split"] = point.split
        if "color" in point.keys():
            point_dict["color"] = torch_scatter.segment_csr(
                point.color[indices], idx_ptr, reduce="mean"
            )
        if "grid_size" in point.keys():
            point_dict["grid_size"] = point.grid_size * self.stride
        if "mask" in point.keys():
            point_dict["mask"] = (
                torch_scatter.segment_csr(
                    point.mask[indices].float(), idx_ptr, reduce="mean"
                )
                > 0.5
            )

        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            point_dict["pooling_parent"] = point
        point = Point(point_dict)
        if self.norm is not None:
            point = self.norm(point)
        if self.act is not None:
            point = self.act(point)

        if self.re_serialization:
            point.serialization(
                order=self.serialization_order, shuffle_orders=self.shuffle_orders
            )
        point.sparsify()
        return point


class GridUnpooling(PointModule):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm_layer=None,
        act_layer=None,
        traceable=False,  # record parent and cluster
    ):
        super().__init__()
        self.proj = PointSequential(nn.Linear(in_channels, out_channels))
        self.proj_skip = PointSequential(nn.Linear(skip_channels, out_channels))

        if norm_layer is not None:
            self.proj.add(norm_layer(out_channels))
            self.proj_skip.add(norm_layer(out_channels))

        if act_layer is not None:
            self.proj.add(act_layer())
            self.proj_skip.add(act_layer())

        self.traceable = traceable

    def forward(self, point):
        assert "pooling_parent" in point.keys()
        assert "pooling_inverse" in point.keys()
        # A copy: checkpointed encoder blocks still hold the parent.
        parent = copy.copy(point.pop("pooling_parent"))
        inverse = point.pooling_inverse
        feat = point.feat

        parent = self.proj_skip(parent)
        parent.feat = parent.feat + self.proj(point).feat[inverse]
        parent.sparse_conv_feat = parent.sparse_conv_feat.replace_feature(parent.feat)

        if self.traceable:
            point.feat = feat
            parent["unpooling_parent"] = point
            parent["unpooling_inverse"] = inverse
        return parent


class Embedding(PointModule):
    def __init__(
        self,
        in_channels,
        embed_channels,
        norm_layer=None,
        act_layer=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_channels = embed_channels

        self.stem = PointSequential(
            conv=spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=5,
                padding=1,
                bias=False,
                indice_key="stem",
            )
        )
        if norm_layer is not None:
            self.stem.add(norm_layer(embed_channels), name="norm")
        if act_layer is not None:
            self.stem.add(act_layer(), name="act")

    def forward(self, point: Point) -> Point:
        """Embed the cloud's features in single precision.

        They hold raw coordinates, which half precision would move, and the stem's backward
        holds the encoder's largest gradients, the first to overflow half precision under a
        scaled loss.

        Args:
            point: The sparsified cloud.
        """
        return in_single_precision(self.stem, point)


class LitePT(PointModule):
    def __init__(
        self,
        in_channels=4,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(False, False, False, False),
        dec_attn=(False, False, False, False),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enc_mode=False,
        attn_kernel: str = FLASH,
        min_head_dim: int | None = None,
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.enc_mode = enc_mode
        self.shuffle_orders = shuffle_orders

        self.enc_conv = enc_conv
        self.enc_attn = enc_attn
        self.dec_conv = dec_conv
        self.dec_attn = dec_attn

        assert self.num_stages == len(stride) + 1
        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)
        assert self.enc_mode or self.num_stages == len(dec_depths) + 1
        assert self.enc_mode or self.num_stages == len(dec_channels) + 1
        assert self.enc_mode or self.num_stages == len(dec_num_head) + 1
        assert self.enc_mode or self.num_stages == len(dec_patch_size) + 1

        # norm layers
        bn_layer = partial(SceneNorm, eps=1e-3, momentum=0.01)
        ln_layer = nn.LayerNorm

        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # encoder
        enc_drop_path = [
            x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))
        ]
        self.enc = PointSequential()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[
                sum(enc_depths[:s]) : sum(enc_depths[: s + 1])
            ]
            enc = PointSequential()
            if s > 0:
                enc.add(
                    GridPooling(
                        in_channels=enc_channels[s - 1],
                        out_channels=enc_channels[s],
                        stride=stride[s - 1],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                        re_serialization=True,
                        serialization_order=self.order,
                    ),
                    name="down",
                )
            for i in range(enc_depths[s]):
                enc.add(
                    Block(
                        channels=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        enable_conv=enc_conv[s],
                        enable_attn=enc_attn[s],
                        rope_freq=enc_rope_freq[s],
                        attn_kernel=attn_kernel,
                        min_head_dim=min_head_dim,
                    ),
                    name=f"block{i}",
                )
            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

        # decoder
        if not self.enc_mode:
            dec_drop_path = [
                x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))
            ]
            self.dec = PointSequential()
            dec_channels = list(dec_channels) + [enc_channels[-1]]
            for s in reversed(range(self.num_stages - 1)):
                dec_drop_path_ = dec_drop_path[
                    sum(dec_depths[:s]) : sum(dec_depths[: s + 1])
                ]
                dec_drop_path_.reverse()
                dec = PointSequential()
                dec.add(
                    GridUnpooling(
                        in_channels=dec_channels[s + 1],
                        skip_channels=enc_channels[s],
                        out_channels=dec_channels[s],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                    ),
                    name="up",
                )
                for i in range(dec_depths[s]):
                    dec.add(
                        Block(
                            channels=dec_channels[s],
                            num_heads=dec_num_head[s],
                            patch_size=dec_patch_size[s],
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias,
                            qk_scale=qk_scale,
                            attn_drop=attn_drop,
                            proj_drop=proj_drop,
                            drop_path=dec_drop_path_[i],
                            norm_layer=ln_layer,
                            act_layer=act_layer,
                            pre_norm=pre_norm,
                            order_index=i % len(self.order),
                            cpe_indice_key=f"stage{s}",
                            enable_conv=dec_conv[s],
                            enable_attn=dec_attn[s],
                            rope_freq=dec_rope_freq[s],
                            attn_kernel=attn_kernel,
                            min_head_dim=min_head_dim,
                        ),
                        name=f"block{i}",
                    )
                self.dec.add(module=dec, name=f"dec{s}")

    def forward(self, data_dict):
        """
        data_dict is the batched input point cloud, it should contain as least:
        1. feat [N, input_dim]: input feature for the point cloud
        2. grid_coord [N, 3]: voxelized coordinate after grid sampling
           or/and
           coord [N, 3]: original coordinate + grid_size: grid_size used for grid sampling
        3. offset [batch_size]: separator of point clouds in batched data
           or/and
           batch [N]: batch index of each point
        """
        point = Point(data_dict)
        # LitePT serializes only where a stage attends, because its own decoder never
        # revisits the conv-only stages. UniCorrn's PTv3 upsampler unpools through every
        # stage and reads serialized_inverse there, so the order is needed everywhere; a
        # sort is cheap next to the attention it stands in for.
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()

        point = self.embedding(point)
        point = self.enc(point)

        if not self.enc_mode:
            point = self.dec(point)

        return point


@ENCODER_REGISTRY.register()
class LitePT_Encoder(LitePT):
    """
    LitePT Encoder Wrapper class.

    Mirrors ``PTv3_Encoder``'s config surface so LitePT can be swapped in as the
    point-cloud backbone: ``feat_channels`` is the width of ``pcd["feat"]``
    (e.g. 4 for xyz+intensity) while the stem consumes ``in_channels``.

    ``enc_attn`` defaults to attention on every stage: LitePT only serializes when
    a stage uses attention (``forward`` gates on ``enc_attn[0]`` and ``GridPooling``
    re-serializes on ``enc_attn[s]``), and the downstream PTv3 upsampler blocks read
    the serialized order off the pooled parents.
    """

    @configurable
    def __init__(
        self,
        in_channels=4,
        feat_channels=4,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2),
        enc_depths=(3, 6, 6),
        enc_channels=(32, 128, 512),
        enc_num_head=(2, 8, 32),
        enc_patch_size=(1024, 1024, 1024),
        enc_conv=None,
        enc_attn=None,
        enc_rope_freq=None,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enc_mode=True,
        project_dim=False,
        attn_kernel: str = FLASH,
        min_head_dim: int | None = None,
    ):
        num_stages = len(enc_depths)
        enc_conv = (True,) * num_stages if enc_conv is None else enc_conv
        enc_attn = (True,) * num_stages if enc_attn is None else enc_attn
        enc_rope_freq = (100.0,) * num_stages if enc_rope_freq is None else enc_rope_freq

        super(LitePT_Encoder, self).__init__(
            in_channels=in_channels,
            order=order,
            stride=stride,
            enc_depths=enc_depths,
            enc_channels=enc_channels,
            enc_num_head=enc_num_head,
            enc_patch_size=enc_patch_size,
            enc_conv=enc_conv,
            enc_attn=enc_attn,
            enc_rope_freq=enc_rope_freq,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            pre_norm=pre_norm,
            shuffle_orders=shuffle_orders,
            enc_mode=enc_mode,
            attn_kernel=attn_kernel,
            min_head_dim=min_head_dim,
        )

        self.input_project = nn.Identity()
        self.project = nn.Identity()

        if in_channels != feat_channels:
            self.input_project = nn.Linear(feat_channels, in_channels, bias=False)

        if project_dim and project_dim != -1:
            self.project = nn.Linear(enc_channels[-1], project_dim, bias=False)

    @classmethod
    def from_config(cls, cfg):
        return {
            "in_channels": cfg.IN_CHANNELS,
            "feat_channels": cfg.get("FEAT_CHANNELS", 4),
            "stride": cfg.STRIDE,
            "enc_depths": cfg.ENC_DEPTHS,
            "enc_channels": cfg.ENC_CHANNELS,
            "enc_num_head": cfg.ENC_NUM_HEADS,
            "enc_patch_size": cfg.ENC_PATCH_SIZE,
            "enc_conv": cfg.get("ENC_CONV", None),
            "enc_attn": cfg.get("ENC_ATTN", None),
            "enc_rope_freq": cfg.get("ENC_ROPE_FREQ", None),
            "mlp_ratio": cfg.MLP_RATIO,
            "qkv_bias": cfg.QKV_BIAS,
            "qk_scale": optional_float(cfg.QK_SCALE),
            "attn_drop": cfg.ATTN_DROP,
            "proj_drop": cfg.PROJ_DROP,
            "drop_path": cfg.DROP_PATH,
            "pre_norm": cfg.PRE_NORM,
            "order": cfg.get("ORDER", DEFAULT_ORDER),
            "shuffle_orders": cfg.SHUFFLE_ORDERS,
            "enc_mode": cfg.get("ENC_MODE", True),
            "project_dim": cfg.PROJECT_DIM,
            "attn_kernel": cfg.get(ATTN_KERNEL_KEY, FLASH),
            "min_head_dim": cfg.get(MIN_HEAD_DIM_KEY, None),
        }

    def forward(self, pcd, **kwargs):
        # The features hold raw coordinates, which half precision would move.
        with torch.autocast(device_type=pcd["feat"].device.type, enabled=False):
            pcd["feat"] = self.input_project(pcd["feat"].float())
        # UniCorrn hands the backbone an int32 grid; LitePT needs int64 because
        # GridPooling packs the batch index as ``grid_coord | batch << 48`` and
        # PointROPE indexes its rotary tables with the same coordinates.
        pcd["grid_coord"] = pcd["grid_coord"].long()

        output = super(LitePT_Encoder, self).forward(pcd)
        output.feat = self.project(output.feat)

        return output
