from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from ..embedder import InvertibleLinearPositionEmbedding, RoPE2D_Continuous, RoPE3D
from .blocks import DropPath, Mlp
from . import fa2, fa4
from .kernel_attention import COORDINATE_CHANNELS, gaussian_located_attn
from .utils import freeze_modules, offset2batch


class DualStreamCrossAttentionFA(nn.Module):
    """Gaussian cross attention with an appearance stream and a positional one, which carries
    the encoding of the position every head attends to."""

    def __init__(
        self, dim, res_dim, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        if attn_drop:
            raise ValueError(
                f"{type(self).__name__}: a dropped weight would move the attended position, "
                f"got attention dropout {attn_drop}"
            )
        self.num_heads = num_heads

        self.projq = nn.Linear(dim, dim, bias=qkv_bias)
        self.projk = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj_res = nn.Linear(res_dim, res_dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope2d = RoPE2D_Continuous()
        self.rope3d = RoPE3D()

        self.projv = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def attend(self, q: Tensor, k: Tensor, v: Tensor, kpos: Tensor) -> tuple[Tensor, Tensor]:
        """The Gaussian attention over the values and the position every head attends to.

        Args:
            q: Queries ``(B, N, H, C)``.
            k: Keys ``(B, M, H, C)``.
            v: Values ``(B, M, H, C)``.
            kpos: Positions of the keys ``(B, M, axes)``.
        """
        return gaussian_located_attn(q, k, v, kpos, fa2.half_attention)

    def forward_query_to_img(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        qpos: Tensor | None,
        kpos: Tensor,
        encoder: InvertibleLinearPositionEmbedding,
        img_query: bool,
        appearance_only: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Attend from the queries to the tokens of a batch of images.

        Args:
            query: Queries ``(B, N, C)``.
            key: Tokens the keys are projected from ``(B, M, C)``.
            value: Tokens the values are projected from ``(B, M, C)``.
            qpos: Position every query stands at; unused when attending by appearance alone.
            kpos: Positions of the tokens in their images ``(B, M, axes)``.
            encoder: Encoder of the tokens' positions.
            img_query: Whether the queries stand in an image, not in a cloud.
            appearance_only: Attend without rotating queries and keys by their positions.

        Returns:
            The appearance stream, the positional stream and the attended position.
        """
        attended, positions = self._locate(
            query, key, value, qpos, kpos, self.rope2d, img_query, appearance_only
        )
        return self._read(attended, positions, encoder)

    def forward_query_to_pcd(
        self,
        query: Tensor,
        key_batch: Sequence[Tensor],
        value_batch: Sequence[Tensor],
        qpos: Tensor | None,
        kpos_batch: Sequence[Tensor],
        encoder: InvertibleLinearPositionEmbedding,
        img_query: bool,
        appearance_only: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Attend from the queries of every batch element to the points of its cloud.

        Args:
            query: Queries ``(B, N, C)``.
            key_batch: Tokens of every cloud the keys are projected from, ``(M, C)`` each.
            value_batch: Tokens of every cloud the values are projected from, ``(M, C)`` each.
            qpos: Position every query stands at; unused when attending by appearance alone.
            kpos_batch: Positions of every cloud's points, ``(M, axes)`` each.
            encoder: Encoder of the points' positions.
            img_query: Whether the queries stand in an image, not in a cloud.
            appearance_only: Attend without rotating queries and keys by their positions.

        Returns:
            The appearance stream, the positional stream and the attended position.
        """
        clouds = []
        for idx, (key, value, kpos) in enumerate(zip(key_batch, value_batch, kpos_batch)):
            query_position = None if appearance_only else qpos[idx][None]
            located = self._locate(
                query[idx][None],
                key[None],
                value[None],
                query_position,
                kpos[None],
                self.rope3d,
                img_query,
                appearance_only,
            )
            clouds.append(located)
        attended, positions = (torch.cat(each) for each in zip(*clouds))
        return self._read(attended, positions, encoder)

    def _locate(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        qpos: Tensor | None,
        kpos: Tensor,
        rotate_keys: nn.Module,
        img_query: bool,
        appearance_only: bool,
    ) -> tuple[Tensor, Tensor]:
        """The attended values and the position every head attends to in one memory.

        Args:
            query: Queries ``(B, N, C)``.
            key: Tokens the keys are projected from ``(B, M, C)``.
            value: Tokens the values are projected from ``(B, M, C)``.
            qpos: Position every query stands at; unused when attending by appearance alone.
            kpos: Positions of the memory's tokens ``(B, M, axes)``.
            rotate_keys: Rotary embedding of the memory's positions.
            img_query: Whether the queries stand in an image, not in a cloud.
            appearance_only: Attend without rotating queries and keys by their positions.
        """
        q, k = self._heads(self.projq, query), self._heads(self.projk, key)
        if not appearance_only:
            rotate_queries = self.rope2d if img_query else self.rope3d
            q, k = rotate_queries(q, qpos), rotate_keys(k, kpos)
        v = self._heads(self.projv, value)
        # (batch_size, seqlen, nheads, headdim)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        return self.attend(q, k, v, kpos)

    def _heads(self, projection: nn.Linear, tokens: Tensor) -> Tensor:
        """Projected tokens with the heads first, ``(B, H, N, C / H)``.

        Args:
            projection: The layer that projects the tokens.
            tokens: Tokens ``(B, N, C)``.
        """
        heads = projection(tokens).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        return heads

    def _read(
        self, attended: Tensor, positions: Tensor, encoder: InvertibleLinearPositionEmbedding
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The appearance stream, the positional stream and the attended position every
        query reports.

        Args:
            attended: Attended values ``(B, N, H, C / H)``.
            positions: Position every head attends to ``(B, N, H, axes)``.
            encoder: Encoder of the memory's positions.
        """
        x = self.proj_drop(self.proj(attended.flatten(2)))
        res_out = self.proj_drop(self.proj_res(encoder.encode_attended(positions)))
        # A coordinate is one head's: the channels a position is padded to are split among them.
        axes = range(positions.shape[-1])
        heads = [axis * self.num_heads // COORDINATE_CHANNELS for axis in axes]
        located = torch.stack([positions[:, :, heads[axis], axis] for axis in axes], dim=-1)
        return x, res_out, located


class DualStreamCrossAttentionFA4(DualStreamCrossAttentionFA):
    """``DualStreamCrossAttentionFA`` through FlashAttention-4; same parameters, same
    attention."""

    def __init__(
        self,
        dim: int,
        res_dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """Build the parent after checking the kernel can run; ``attn_drop`` must be 0."""
        fa4.configure(type(self).__name__, attn_drop)
        super().__init__(dim, res_dim, num_heads, qkv_bias, attn_drop, proj_drop)

    def attend(self, q: Tensor, k: Tensor, v: Tensor, kpos: Tensor) -> tuple[Tensor, Tensor]:
        """The same attention and attended positions, through FlashAttention-4.

        Args:
            q: Queries ``(B, N, H, C)``.
            k: Keys ``(B, M, H, C)``.
            v: Values ``(B, M, H, C)``.
            kpos: Positions of the keys ``(B, M, axes)``.
        """
        return gaussian_located_attn(q, k, v, kpos, fa4.half_attention)


class DualStreamQueryDecoderBlockFA(nn.Module):
    attention_cls: type[DualStreamCrossAttentionFA] = DualStreamCrossAttentionFA

    def __init__(
        self,
        dim,
        num_heads,
        res_dim=None,
        mlp_ratio=4,
        qkv_bias=True,
        drop=0.0,
        cross_attn_drop=0.0,
        drop_path=0.0,
        act_layer="gelu",
        norm_layer=nn.LayerNorm,
        norm_mem=True,
        init=False,
        pos_decoder2d=None,
        pos_decoder3d=None,
        **kwargs
    ):
        super().__init__()
        res_dim = dim if res_dim is None else res_dim
        self.cross_attn = self.attention_cls(
            dim,
            res_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=cross_attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm_tgt = norm_layer(dim)
        self.norm_mem = norm_layer(dim) if norm_mem else nn.Identity()
        # self.norm_res = norm_layer(res_dim)

        self.init = init
        if not init:
            assert pos_decoder2d is not None and pos_decoder3d is not None
        self.pos_decoder2d = pos_decoder2d
        self.pos_decoder3d = pos_decoder3d

        self.norm_hidden_ca = norm_layer(res_dim)
        self.norm_hidden_mlp = norm_layer(res_dim)

        self.mlp_hidden = Mlp(
            in_features=res_dim,
            hidden_features=int(res_dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

        self.norm_tgt_ca = norm_layer(dim)
        self.mlp_tgt = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        # self.norm_tgt_mlp = norm_layer(dim)

    def freeze_2d_weights(self):
        freeze_modules(
            self.cross_attn,
            self.drop_path,
            self.norm_tgt,
            self.norm_mem,
            self.norm_hidden_ca,
            self.norm_hidden_mlp,
            self.mlp_hidden,
            self.norm_tgt_ca,
            self.mlp_tgt,
        )

    def forward_query_to_img(
        self, tgt, mem, kpos, encoder, hidden_state, img_query, locate=False
    ):
        tgt = self.norm_tgt(tgt)
        mem = self.norm_mem(mem)

        if not self.init:
            if img_query:
                qpos = self.pos_decoder2d(hidden_state)[..., :2]
            else:
                qpos = self.pos_decoder3d(hidden_state)[..., :3]
        else:
            qpos = None
        tgt2, hidden_tgt, gm_tgt = self.cross_attn.forward_query_to_img(
            query=tgt,
            key=mem,
            value=mem,
            qpos=qpos,
            kpos=kpos,
            encoder=encoder,
            img_query=img_query,
            appearance_only=self.init,
        )

        # Update
        if not self.init:
            hidden_state = hidden_state + self.drop_path(hidden_tgt)
            hidden_state = self.norm_hidden_ca(hidden_state)
        else:
            hidden_state = hidden_tgt

        hidden_state = hidden_state + self.drop_path(self.mlp_hidden(hidden_state))
        hidden_state = self.norm_hidden_mlp(hidden_state)

        tgt = tgt + self.drop_path(tgt2)
        tgt = self.norm_tgt_ca(tgt)
        tgt = tgt + self.drop_path(self.mlp_tgt(tgt))

        if locate:
            return tgt, hidden_state, gm_tgt
        return tgt, hidden_state

    def forward_query_to_pcd(
        self, tgt, mem, kpos, mem_offsets, encoder, hidden_state, img_query, locate=False
    ):
        tgt = self.norm_tgt(tgt)
        mem = self.norm_mem(mem)

        mem_batch, kpos_batch = offset2batch(mem, kpos, mem_offsets)

        # Cross attention
        if not self.init:
            if img_query:
                qpos = self.pos_decoder2d(hidden_state)[..., :2]
            else:
                qpos = self.pos_decoder3d(hidden_state)[..., :3]
        else:
            qpos = None
        tgt2, hidden_tgt, gm_tgt = self.cross_attn.forward_query_to_pcd(
            query=tgt,
            key_batch=mem_batch,
            value_batch=mem_batch,
            qpos=qpos,
            kpos_batch=kpos_batch,
            encoder=encoder,
            img_query=img_query,
            appearance_only=self.init,
        )

        # Update
        if not self.init:
            hidden_state = hidden_state + self.drop_path(hidden_tgt)
            hidden_state = self.norm_hidden_ca(hidden_state)
        else:
            hidden_state = hidden_tgt

        hidden_state = hidden_state + self.drop_path(self.mlp_hidden(hidden_state))
        hidden_state = self.norm_hidden_mlp(hidden_state)

        tgt = tgt + self.drop_path(tgt2)
        tgt = self.norm_tgt_ca(tgt)
        tgt = tgt + self.drop_path(self.mlp_tgt(tgt))

        if locate:
            return tgt, hidden_state, gm_tgt
        return tgt, hidden_state


class DualStreamQueryDecoderBlockFA4(DualStreamQueryDecoderBlockFA):
    """The flash-attention decoder block with FlashAttention-4 cross attention."""

    attention_cls = DualStreamCrossAttentionFA4
