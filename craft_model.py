"""Model-only implementation of CRAFT.

Each stackable block follows the paper decomposition
X_tilde = Transport(X) and X_next = Bridge(X_tilde).
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, NamedTuple, Tuple, Optional, Dict, Any


__all__ = [
    "ModelInput",
    "CRAFTModel",
    "CRAFTBlock",
    "ContextualResidualFeatureTransport",
    "CRAFTBridge",
    "IntentGenerator",
    "CompressedFieldTokenizer",
    "TokenSubspaceMixer",
]


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict
    seq_lens: dict
    seq_time_buckets: dict
    seq_time_hours: dict
    seq_time_weekdays: dict
    seq_time_minutes: dict
    seq_time_days: dict
    seq_time_months: dict
    seq_gap_buckets: dict
    sample_hour: torch.Tensor
    sample_weekday: torch.Tensor
    sample_minute: torch.Tensor


# ═══════════════════════════════════════════════════════════════════════════════
# Feature hashing configuration
# ═══════════════════════════════════════════════════════════════════════════════
# ID encoding convention in this codebase:
#   0 = pad/missing, 1/2 = special tokens, raw_id >= 0 → raw_id + 3
# The RESERVED_TOKEN_COUNT (3) separates special tokens from hashed buckets.

RESERVED_TOKEN_COUNT: int = 3

# Default hash bucket size for high-cardinality features
DEFAULT_HASH_BUCKETS: int = 200_000


def _remap_hashed_ids(ids: torch.Tensor, bucket_count: int) -> torch.Tensor:
    """Hash large sparse ids into fixed bucket range, preserving special tokens.

    IDs < RESERVED_TOKEN_COUNT (pad/null/special) are left unchanged.
    IDs >= RESERVED_TOKEN_COUNT are mapped via modulo into
    [RESERVED_TOKEN_COUNT, RESERVED_TOKEN_COUNT + bucket_count).
    """
    if bucket_count <= 0:
        return ids
    remapped = torch.remainder(ids - RESERVED_TOKEN_COUNT, bucket_count) + RESERVED_TOKEN_COUNT
    return torch.where(ids >= RESERVED_TOKEN_COUNT, remapped, ids)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def _rms_norm_no_weight(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).type_as(x)


class ContextualResidualFeatureTransport(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = max(d_model // 2, 64)
        self.context_norm = RMSNorm(d_model)
        self.reliability_gate = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.modulator = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 6 * d_model),
        )
        final_linear = self.modulator[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def _context(self, ns_tokens: torch.Tensor) -> torch.Tensor:
        token_logits = self.reliability_gate(self.context_norm(ns_tokens))
        token_weights = torch.softmax(token_logits, dim=1)
        return torch.sum(token_weights * ns_tokens, dim=1)

    def forward(
        self,
        intent_tokens_list: List[torch.Tensor],
        sequence_tokens_list: List[torch.Tensor],
        initial_intent_tokens_list: List[torch.Tensor],
        initial_sequence_tokens_list: List[torch.Tensor],
        context_tokens: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cond = self._context(context_tokens)
        gamma_seq, beta_seq, gate_seq, gamma_q, beta_q, gate_q = self.modulator(cond).chunk(6, dim=-1)
        gamma_seq = gamma_seq.unsqueeze(1)
        beta_seq = beta_seq.unsqueeze(1)
        gate_seq = 0.1 * torch.tanh(gate_seq).unsqueeze(1)
        gamma_q = gamma_q.unsqueeze(1)
        beta_q = beta_q.unsqueeze(1)
        gate_q = 0.1 * torch.tanh(gate_q).unsqueeze(1)

        next_seqs = []
        for seq_tokens, init_seq_tokens in zip(sequence_tokens_list, initial_sequence_tokens_list):
            modulated = seq_tokens + gamma_seq * _rms_norm_no_weight(seq_tokens) + beta_seq
            modulated = modulated + gate_seq * (init_seq_tokens - modulated)
            next_seqs.append(modulated)

        next_intents = []
        for intent_tokens, initial_intent_tokens in zip(intent_tokens_list, initial_intent_tokens_list):
            modulated = intent_tokens + gamma_q * _rms_norm_no_weight(intent_tokens) + beta_q
            modulated = modulated + gate_q * (initial_intent_tokens - modulated)
            next_intents.append(modulated)

        return next_intents, next_seqs


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[1]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class RoPEMultiheadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        if rope_cos is not None and rope_sin is not None:
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)
            if self.rope_on_q:
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        sdpa_attn_mask = None
        if key_padding_mask is not None:
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            bool_attn = (attn_mask == 0)
            bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask & bool_attn
            else:
                sdpa_attn_mask = bool_attn

        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )

        out = torch.nan_to_num(out, nan=0.0)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = RMSNorm(d_model)
            self.norm_kv = RMSNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class TokenSubspaceMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_total: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full'
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(f"d_model={d_model} must be divisible by T={n_total}.")
            self.d_sub = d_model // n_total

        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
        self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
        self.dropout = nn.Dropout(dropout)
        self.post_norm = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model,hidden_mult=8)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        B, T, D = Q.shape
        Q_split = Q.view(B, T, self.T, self.d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        if self.mode == 'none':
            return Q

        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:
            Q_hat = Q

        x = self.norm(Q_hat)
        x = self.fc1(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        Q_e = self.fc2(x)

        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class IntentGenerator(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_intents: int,
        num_sequences: int,
        hidden_mult: int = 4
    ) -> None:
        super().__init__()
        self.num_intents = num_intents
        self.num_sequences = num_sequences
        self.d_model = d_model

        global_info_dim = (num_ns + 1) * d_model
        self.global_info_norm = RMSNorm(global_info_dim)

        self.intent_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    RMSNorm(d_model),
                )
                for _ in range(num_intents)
            ])
            for _ in range(num_sequences)
        ])

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list
    ) -> list:
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)

        intent_tokens_list = []
        for i in range(self.num_sequences):
            valid_mask = ~seq_padding_masks[i]
            valid_mask_expanded = valid_mask.unsqueeze(-1).float()
            seq_sum = (seq_tokens_list[i] * valid_mask_expanded).sum(dim=1)
            seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)
            seq_pooled = seq_sum / seq_count

            global_info = torch.cat([ns_flat, seq_pooled], dim=-1)
            global_info = self.global_info_norm(global_info)

            intents = [ffn(global_info) for ffn in self.intent_ffns_per_seq[i]]
            intent_tokens = torch.stack(intents, dim=1)
            intent_tokens_list.append(intent_tokens)

        return intent_tokens_list


class SwiGLUEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask


class LongerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        self.ffn_norm = RMSNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        device = x.device

        valid_len = (~key_padding_mask).sum(dim=1)
        actual_k = torch.clamp(valid_len, max=self.top_k)
        start_pos = valid_len - actual_k

        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)
        indices = start_pos.unsqueeze(1) + offsets
        indices = torch.clamp(indices, min=0, max=L - 1)

        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        new_valid_len = actual_k
        pad_count = self.top_k - new_valid_len
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)

        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()
        position_indices = indices

        return top_k_tokens, new_padding_mask, position_indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape

        if L > self.top_k:
            q, new_mask, q_pos_indices = self._gather_top_k(x, key_padding_mask)

            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                head_dim = rope_cos.shape[2]
                cos_expanded = rope_cos.expand(B, -1, -1)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
            )
            out = q + attn_out
        else:
            new_mask = key_padding_mask

            x_normed = self.norm_q(x)
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device)

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            out = x + attn_out

        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out

        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False
) -> nn.Module:
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout)
    elif encoder_type == 'longer':
        return LongerEncoder(d_model, num_heads, top_k, hidden_mult, dropout, causal)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


class CRAFTBridge(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_intents: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        field_mixer_mode: str = 'full'
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_intents = num_intents
        self.num_ns = num_ns

        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal
            )
            for _ in range(num_sequences)
        ])

        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

        n_total = num_intents * num_sequences + num_ns
        self.mixer = TokenSubspaceMixer(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=field_mixer_mode
        )

    def forward(
        self,
        intent_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        S = self.num_sequences
        num_intents = self.num_intents

        next_seqs = []
        next_masks = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            next_seq_i, mask_i = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)

        decoded_intents = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            decoded_intent = self.cross_attns[i](
                intent_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            decoded_intents.append(decoded_intent)

        combined = torch.cat(decoded_intents + [ns_tokens], dim=1)
        boosted = self.mixer(combined)

        next_intent_list = []
        offset = 0
        for _ in range(S):
            next_intent_list.append(boosted[:, offset:offset + num_intents, :])
            offset += num_intents
        next_ns = boosted[:, offset:, :]

        return next_intent_list, next_ns, next_seqs, next_masks


class CRAFTBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_intents: int,
        num_context_tokens: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        field_mixer_mode: str = 'full',
    ) -> None:
        super().__init__()
        self.transport = ContextualResidualFeatureTransport(d_model=d_model, dropout=dropout)
        self.bridge = CRAFTBridge(
            d_model=d_model,
            num_heads=num_heads,
            num_intents=num_intents,
            num_ns=num_context_tokens,
            num_sequences=num_sequences,
            seq_encoder_type=seq_encoder_type,
            hidden_mult=hidden_mult,
            dropout=dropout,
            top_k=top_k,
            causal=causal,
            field_mixer_mode=field_mixer_mode,
        )

    def forward(
        self,
        intent_tokens_list: List[torch.Tensor],
        context_tokens: torch.Tensor,
        sequence_tokens_list: List[torch.Tensor],
        sequence_padding_masks: List[torch.Tensor],
        initial_intent_tokens_list: List[torch.Tensor],
        initial_sequence_tokens_list: List[torch.Tensor],
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        transported_intents, transported_sequences = self.transport(
            intent_tokens_list,
            sequence_tokens_list,
            initial_intent_tokens_list,
            initial_sequence_tokens_list,
            context_tokens,
        )
        return self.bridge(
            intent_tokens_list=transported_intents,
            ns_tokens=context_tokens,
            seq_tokens_list=transported_sequences,
            seq_padding_masks=sequence_padding_masks,
            rope_cos_list=rope_cos_list,
            rope_sin_list=rope_sin_list,
        )


class GroupedFieldTokenizer(nn.Module):
    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
        hash_bucket_size: int = 0,
    ) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold

        # Decide per-feature: original embedding, hashed embedding, or skip
        self._feat_hash_buckets: List[int] = []
        embs = []
        for vs, offset, length in feature_specs:
            should_skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if should_skip and hash_bucket_size > 0 and int(vs) > 0:
                # Feature would be skipped, but hash recovers it
                self._feat_hash_buckets.append(hash_bucket_size)
                embs.append(nn.Embedding(hash_bucket_size + RESERVED_TOKEN_COUNT, emb_dim))
            elif should_skip:
                self._feat_hash_buckets.append(0)
                embs.append(None)
            else:
                self._feat_hash_buckets.append(0)
                embs.append(nn.Embedding(int(vs) + RESERVED_TOKEN_COUNT, emb_dim))
        self.embs = nn.ModuleList([e for e in embs if e is not None])

        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                RMSNorm(d_model),
            )
            for group in groups
        ])

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    hb = self._feat_hash_buckets[fid_idx]
                    if length == 1:
                        raw_ids = int_feats[:, offset].long() + RESERVED_TOKEN_COUNT
                        if hb > 0:
                            raw_ids = _remap_hashed_ids(raw_ids, hb)
                        fid_emb = emb_layer(raw_ids)
                    else:
                        vals = int_feats[:, offset:offset + length].long()
                        shifted = vals + RESERVED_TOKEN_COUNT
                        if hb > 0:
                            shifted = _remap_hashed_ids(shifted, hb)
                        emb_all = emb_layer(shifted)
                        mask = (vals >= 0).float().unsqueeze(-1)
                        count = mask.sum(dim=1).clamp(min=1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs, dim=-1)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))
        return torch.cat(tokens, dim=1)


class CompressedFieldTokenizer(nn.Module):
    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
        hash_bucket_size: int = 0,
    ) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold

        self._feat_hash_buckets: List[int] = []
        embs = []
        for vs, offset, length in feature_specs:
            should_skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if should_skip and hash_bucket_size > 0 and int(vs) > 0:
                self._feat_hash_buckets.append(hash_bucket_size)
                embs.append(nn.Embedding(hash_bucket_size + RESERVED_TOKEN_COUNT, emb_dim))
            elif should_skip:
                self._feat_hash_buckets.append(0)
                embs.append(None)
            else:
                self._feat_hash_buckets.append(0)
                embs.append(nn.Embedding(int(vs) + RESERVED_TOKEN_COUNT, emb_dim))
        self.embs = nn.ModuleList([e for e in embs if e is not None])

        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        self.token_projs = nn.Linear(total_emb_dim, d_model * num_ns_tokens)
        self.token_lns = nn.ModuleList([
            RMSNorm(d_model)
            for _ in range(num_ns_tokens)
        ])

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    hb = self._feat_hash_buckets[fid_idx]
                    if length == 1:
                        raw_ids = int_feats[:, offset].long() + RESERVED_TOKEN_COUNT
                        if hb > 0:
                            raw_ids = _remap_hashed_ids(raw_ids, hb)
                        fid_emb = emb_layer(raw_ids)
                    else:
                        vals = int_feats[:, offset:offset + length].long()
                        shifted = vals + RESERVED_TOKEN_COUNT
                        if hb > 0:
                            shifted = _remap_hashed_ids(shifted, hb)
                        emb_all = emb_layer(shifted)
                        mask = (vals >= 0).float().unsqueeze(-1)
                        count = mask.sum(dim=1).clamp(min=1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count
                all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)
        cat_emb = self.token_projs(cat_emb)
        chunks = cat_emb.split(self.d_model, dim=-1)

        tokens = []
        for chunk, ln in zip(chunks, self.token_lns):
            tokens.append(F.silu(ln(chunk)))
        return torch.stack(tokens, dim=1)


class ItemDenseTokenizer(nn.Module):
    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        d_model: int,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.feature_specs = feature_specs  # [(fid, offset, length), ...]
        self.d_model = d_model

        self.feature_bns = nn.ModuleList()
        self.feature_mlps = nn.ModuleList()
        self.fid129_tokenizer: Optional[StableVectorTokenizer] = None
        self._fid129_idx: int = -1

        for idx, (fid, _, length) in enumerate(feature_specs):
            if fid == 129:
                # The aligned vector field uses the same stable-prefix projection.
                self._fid129_idx = idx
                self.fid129_tokenizer = StableVectorTokenizer(
                    input_vec_dim=128, d_model=d_model, dropout=dropout_rate,
                )
                self.feature_bns.append(nn.Identity())  # placeholder
                self.feature_mlps.append(nn.Identity())  # placeholder
            else:
                self.feature_bns.append(nn.BatchNorm1d(length))

                if length <= 1:
                    mlp = nn.Sequential(
                        nn.Linear(1, d_model),
                        RMSNorm(d_model),
                        nn.SiLU(),
                    )
                else:
                    hidden = max(d_model, min(length * 2, d_model * 2))
                    mlp = nn.Sequential(
                        nn.Linear(length, hidden),
                        RMSNorm(hidden),
                        nn.SiLU(),
                        nn.Dropout(dropout_rate),
                        nn.Linear(hidden, d_model),
                        RMSNorm(d_model),
                        nn.SiLU(),
                    )
                self.feature_mlps.append(mlp)

        self.score = nn.Linear(d_model, 1)
        self.out_ln = RMSNorm(d_model)

    def forward(self, item_dense_feats: torch.Tensor) -> torch.Tensor:
        if item_dense_feats.shape[1] == 0 or len(self.feature_specs) == 0:
            B = item_dense_feats.shape[0]
            return item_dense_feats.new_zeros(B, 1, self.d_model)

        tokens = []
        for idx, ((fid, offset, length), bn, mlp) in enumerate(
            zip(self.feature_specs, self.feature_bns, self.feature_mlps)
        ):
            x = item_dense_feats[:, offset:offset + length]
            x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if idx == self._fid129_idx and self.fid129_tokenizer is not None:
                tok = self.fid129_tokenizer(x)
            else:
                x = bn(x)
                if length == 1:
                    x = x.view(x.shape[0], 1)
                tok = mlp(x)
            tokens.append(tok)

        feat_tokens = torch.stack(tokens, dim=1)
        attn = torch.softmax(self.score(feat_tokens).squeeze(-1), dim=1).unsqueeze(-1)
        pooled = (feat_tokens * attn).sum(dim=1)
        pooled = self.out_ln(pooled)
        return pooled.unsqueeze(1)


class DenseVectorTokenizer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(d_model, min(input_dim * 2, d_model * hidden_mult))

        self.input_bn = nn.BatchNorm1d(input_dim)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        x = self.input_bn(x)
        return self.proj(x)


# ---------------------------------------------------------------------------
# Structure-aware dense tokenizers
# ---------------------------------------------------------------------------

class PositionConditionedDenseTokenizer(nn.Module):
    """user_dense_feats_130: 263-dim = [pos0=4, pos1∈{0..4}, pos2=64, 256-dim body (4x64 unit vecs), 4-dim tail stats].

    The tail acts as global context and is fused with the pooled body and position token.
    Remove per-segment sigmoid gate. Keep pos1 embedding.
    """

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        # pos1 embedding: 6 entries (0,1,2,3,4,5=unknown)
        self.pos1_emb = nn.Embedding(6, d_model)
        # Project each 64-dim segment to d_model
        self.seg_proj = nn.Linear(64, d_model)
        self.seg_ln = RMSNorm(d_model)
        # Tail: BN all 4 values together, then project as global context
        self.tail_bn = nn.BatchNorm1d(4)
        self.tail_proj = nn.Sequential(
            nn.Linear(4, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        # Attention pooling for 4 segments
        self.pool_score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.pool_ln = RMSNorm(d_model)
        # Final interaction: body + tail + pos1
        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 263]
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        B = x.shape[0]

        # pos1: x[:, 1], clamp to 0-5
        pos1_raw = x[:, 1].long()
        pos1_idx = pos1_raw.clamp(0, 4)
        valid_mask = (pos1_raw >= 0) & (pos1_raw <= 4) & (x[:, 1] == pos1_raw.float())
        pos1_idx = torch.where(valid_mask, pos1_idx, torch.full_like(pos1_idx, 5))
        pos1_token = self.pos1_emb(pos1_idx)  # [B, d_model]

        # 4 segments of 64-dim body: x[:, 3:259]
        body = x[:, 3:259].view(B, 4, 64)   # [B, 4, 64]
        seg_tokens = self.seg_ln(self.seg_proj(body))  # [B, 4, d_model]

        # Attention pool 4 segments → 1 (no tail gating on segments)
        scores = self.pool_score(seg_tokens).squeeze(-1)  # [B, 4]
        weights = F.softmax(scores, dim=1).unsqueeze(-1)   # [B, 4, 1]
        pooled = (seg_tokens * weights).sum(dim=1)          # [B, d_model]
        pooled = self.pool_ln(pooled)

        # 4 tail values: BN(4) + project as global context
        tail = x[:, 259:263]  # [B, 4]
        tail_token = self.tail_proj(self.tail_bn(tail))  # [B, d_model]

        # Fuse body + tail + pos1
        out = self.gate(torch.cat([pooled, tail_token, pos1_token], dim=-1))  # [B, d_model]
        return out


class StableVectorTokenizer(nn.Module):
    """user_dense_feats_131: 258-dim = [256-dim vector, 1 float, 1 timestamp_int, 1 zero].

    Only the stable vector prefix is projected into the model space.
    """

    def __init__(self, input_vec_dim: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.input_vec_dim = input_vec_dim  # 256 for fid131, 128 for fid129
        self.vec_proj = nn.Sequential(
            nn.Linear(input_vec_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        vec = x[:, :self.input_vec_dim]        # [B, 256] or [B, 128]
        out = self.vec_proj(vec)                # [B, d_model]
        return out


class SegmentedDenseTokenizer(nn.Module):
    """user_dense_feats_87: 320-dim = 10 segments of 32-dim unit vectors.

    Each non-zero segment is a valid unit vector; zero segments are padding.
    1. Project each 32-dim segment to d_model via shared Linear (no BN).
    2. Mask out zero-norm segments.
    3. Attention-pool 10 segments into 1 token.
    """

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.seg_proj = nn.Linear(32, d_model)
        self.seg_ln = RMSNorm(d_model)
        # Attention pooling with mask
        self.pool = AttentivePool1D(d_model=d_model, hidden_mult=2, dropout=dropout)
        self.out_ln = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 320]
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        B = x.shape[0]
        segs = x.view(B, 10, 32)                          # [B, 10, 32]
        seg_norms = segs.norm(dim=2)                       # [B, 10]
        mask = seg_norms > 0.01                            # [B, 10] — non-zero segments

        tokens = self.seg_ln(self.seg_proj(segs))          # [B, 10, d_model]

        # If all segments are zero for a sample, set mask to all-True to avoid NaN
        all_zero = ~mask.any(dim=1)                        # [B]
        if all_zero.any():
            mask = mask | all_zero.unsqueeze(1)

        pooled = self.pool(tokens, mask)                   # [B, d_model]
        return self.out_ln(pooled)


class AttentivePool1D(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = d_model * hidden_mult
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.pool_proj(x).squeeze(-1)
        scores = scores.masked_fill(~mask, float('-inf'))
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (x * weights).sum(dim=1)
        return pooled


class PairFeatureTokenizer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        emb_dim: int,
        d_model: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
        emb_skip_threshold: int = 0,
        hash_bucket_size: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.dense_clip_value = 10.0

        should_skip = (
            self.vocab_size <= 0
            or (emb_skip_threshold > 0 and self.vocab_size > emb_skip_threshold)
        )
        if should_skip and hash_bucket_size > 0 and self.vocab_size > 0:
            self._pair_hash_buckets = hash_bucket_size
            self.int_emb = nn.Embedding(hash_bucket_size + RESERVED_TOKEN_COUNT, emb_dim)
            self.skip_emb = False
        elif should_skip:
            self._pair_hash_buckets = 0
            self.int_emb = None
            self.skip_emb = True
        else:
            self._pair_hash_buckets = 0
            self.int_emb = nn.Embedding(self.vocab_size + RESERVED_TOKEN_COUNT, emb_dim)
            self.skip_emb = False

        self.dense_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            RMSNorm(emb_dim),
            nn.SiLU(),
        )

        fuse_in = emb_dim * 4
        hidden = d_model * hidden_mult
        self.position_fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.pool = AttentivePool1D(d_model, hidden_mult=2, dropout=dropout)

    def _preprocess_dense_vals(self, dense_vals: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        dense_vals = torch.nan_to_num(dense_vals.float(), nan=0.0, posinf=0.0, neginf=0.0)
        dense_vals = dense_vals * valid_mask.float()
        dense_vals = torch.sign(dense_vals) * torch.log1p(dense_vals.abs())
        dense_vals = torch.clamp(dense_vals, -self.dense_clip_value, self.dense_clip_value)
        dense_vals = dense_vals * valid_mask.float()
        return dense_vals

    def forward(self, int_vals: torch.Tensor, dense_vals: torch.Tensor) -> torch.Tensor:
        B, L = int_vals.shape

        valid_mask = (int_vals >= 0) | (dense_vals.abs() > 1e-12)

        if self.int_emb is None:
            int_e = torch.zeros(B, L, self.emb_dim, device=int_vals.device, dtype=torch.float32)
        else:
            shifted_ids = int_vals.long() + RESERVED_TOKEN_COUNT
            if self._pair_hash_buckets > 0:
                shifted_ids = _remap_hashed_ids(shifted_ids, self._pair_hash_buckets)
            int_e = self.int_emb(shifted_ids)

        dense_vals = self._preprocess_dense_vals(dense_vals, valid_mask)
        dense_e = self.dense_proj(dense_vals.unsqueeze(-1))

        inter_mul = int_e * dense_e
        inter_sub = int_e - dense_e

        x = torch.cat([int_e, dense_e, inter_mul, inter_sub], dim=-1)
        x = self.position_fuse(x)

        no_valid = ~valid_mask.any(dim=1)
        if no_valid.any():
            valid_mask = valid_mask.clone()
            valid_mask[no_valid, 0] = True
            x = x.clone()
            x[no_valid, 0] = 0

        token = self.pool(x, valid_mask)
        return token


class CRAFTModel(nn.Module):
    def __init__(
        self,
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        item_dense_feature_specs: List[Tuple[int, int, int]],
        seq_vocab_sizes: "dict[str, List[int]]",
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        d_model: int = 64,
        emb_dim: int = 64,
        item_emb_dim: int = 128,
        num_intents: int = 1,
        num_craft_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        field_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        field_tokenizer_type: str = 'compressed',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        ns_use_gate: bool = False,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.item_emb_dim = item_emb_dim
        self.action_num = action_num
        self.num_intents = num_intents
        self.seq_domains = sorted(seq_vocab_sizes.keys())
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.field_mixer_mode = field_mixer_mode
        self.use_rope = use_rope
        self.emb_skip_threshold = emb_skip_threshold
        self.seq_id_threshold = seq_id_threshold
        self.field_tokenizer_type = field_tokenizer_type

        self.user_int_feature_specs = user_int_feature_specs
        self.item_int_feature_specs = item_int_feature_specs

        if field_tokenizer_type == 'group':
            self.user_ns_tokenizer = GroupedFieldTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                hash_bucket_size=DEFAULT_HASH_BUCKETS,
            )
            num_user_ns_base = len(user_ns_groups)

            self.item_ns_tokenizer = GroupedFieldTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=item_emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                hash_bucket_size=DEFAULT_HASH_BUCKETS,
            )
            num_item_ns_base = len(item_ns_groups)
        elif field_tokenizer_type == 'compressed':
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)

            self.user_ns_tokenizer = CompressedFieldTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                hash_bucket_size=DEFAULT_HASH_BUCKETS,
            )
            num_user_ns_base = user_ns_tokens

            self.item_ns_tokenizer = CompressedFieldTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=item_emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                hash_bucket_size=DEFAULT_HASH_BUCKETS,
            )
            num_item_ns_base = item_ns_tokens
        else:
            raise ValueError(f"Unknown field_tokenizer_type: {field_tokenizer_type}")

        self.user_int_fid_to_spec: Dict[int, Tuple[int, int, int]] = {}
        self._user_int_schema_known = [
            1, 48, 49, 50, 51, 52, 55, 57, 58, 59,
            62, 63, 64, 65, 66, 82, 86, 89, 90, 91, 92, 93, 94,
            95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
            108, 109, 110, 118, 121
        ]
        if len(self._user_int_schema_known) == len(user_int_feature_specs):
            for fid, spec in zip(self._user_int_schema_known, user_int_feature_specs):
                self.user_int_fid_to_spec[fid] = spec
        else:
            logging.warning(
                "user_int_feature_specs length does not match built-in fid order; "
                "pair user_dense features may be partially disabled."
            )

        self._user_dense_schema_order = [
            (61, 256),
            (62, 7),
            (63, 20),
            (64, 34),
            (65, 120),
            (66, 231),
            (87, 320),
            (89, 10),
            (90, 10),
            (91, 10),
            (118, 30),
            (120, 256),
            (121, 100),
            (123, 128),
            (130, 263),
            (131, 258),
            (132, 128),
        ]
        self._user_dense_slices: Dict[int, Tuple[int, int]] = {}
        dense_offset = 0
        for fid, length in self._user_dense_schema_order:
            self._user_dense_slices[fid] = (dense_offset, length)
            dense_offset += length

        if user_dense_dim > 0 and dense_offset != user_dense_dim:
            logging.warning(
                f"user_dense_dim={user_dense_dim} != expected structured sum={dense_offset}. "
                f"Structured user_dense processing will use overlapping slices only."
            )

        self.special_user_dense_fids = [61, 87, 120, 123, 130, 131, 132]
        self.special_user_dense_tokenizers = nn.ModuleDict()
        self.special_user_dense_token_count = 0
        for fid in self.special_user_dense_fids:
            if fid in self._user_dense_slices:
                _, length = self._user_dense_slices[fid]
                if fid == 130:
                    tokenizer = PositionConditionedDenseTokenizer(
                        d_model=d_model, dropout=dropout_rate,
                    )
                elif fid == 87:
                    tokenizer = SegmentedDenseTokenizer(
                        d_model=d_model, dropout=dropout_rate,
                    )
                elif fid == 131:
                    tokenizer = StableVectorTokenizer(
                        input_vec_dim=256, d_model=d_model, dropout=dropout_rate,
                    )
                else:
                    tokenizer = DenseVectorTokenizer(
                        input_dim=length,
                        d_model=d_model,
                        hidden_mult=hidden_mult,
                        dropout=dropout_rate,
                    )
                self.special_user_dense_tokenizers[str(fid)] = tokenizer
                self.special_user_dense_token_count += 1

        self.paired_user_fids = [62, 63, 64, 65, 66, 89, 90, 91, 118, 121]
        self.pair_tokenizers = nn.ModuleDict()
        self.pair_token_count = 0
        for fid in self.paired_user_fids:
            if fid in self._user_dense_slices and fid in self.user_int_fid_to_spec:
                dense_offset, dense_len = self._user_dense_slices[fid]
                vs, int_offset, int_len = self.user_int_fid_to_spec[fid]
                seq_len = min(dense_len, int_len)
                if seq_len <= 0:
                    continue
                if dense_len != int_len:
                    logging.warning(
                        f"Paired fid={fid} length mismatch: int_len={int_len}, dense_len={dense_len}, "
                        f"using min_len={seq_len}"
                    )
                self.pair_tokenizers[str(fid)] = PairFeatureTokenizer(
                    vocab_size=vs,
                    seq_len=seq_len,
                    emb_dim=emb_dim,
                    d_model=d_model,
                    hidden_mult=hidden_mult,
                    dropout=dropout_rate,
                    emb_skip_threshold=emb_skip_threshold,
                    hash_bucket_size=DEFAULT_HASH_BUCKETS,
                )
                self.pair_token_count += 1

        self.has_item_dense = item_dense_dim > 0 and len(item_dense_feature_specs) > 0
        if self.has_item_dense:
            self.item_dense_tokenizer = ItemDenseTokenizer(
                feature_specs=item_dense_feature_specs,
                d_model=d_model,
                dropout_rate=dropout_rate,
            )

        self.sample_hour_emb = nn.Embedding(24 + 4, d_model)

        self.num_ns = (
            num_user_ns_base
            + self.special_user_dense_token_count
            + self.pair_token_count
            + num_item_ns_base
            + (1 if self.has_item_dense else 0)
            + 1
        )

        T = num_intents * self.num_sequences + self.num_ns
        if field_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by "
                f"{num_intents}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        def _make_seq_embs(vocab_sizes, hash_bucket_size=0):
            embs_raw = []
            slot_hash_buckets = []
            for vs in vocab_sizes:
                should_skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
                if should_skip and hash_bucket_size > 0 and int(vs) > 0:
                    # High-cardinality feature: hash into fixed-size table
                    slot_hash_buckets.append(hash_bucket_size)
                    embs_raw.append(nn.Embedding(hash_bucket_size + RESERVED_TOKEN_COUNT, emb_dim))
                elif should_skip:
                    slot_hash_buckets.append(0)
                    embs_raw.append(None)
                else:
                    slot_hash_buckets.append(0)
                    embs_raw.append(nn.Embedding(int(vs) + RESERVED_TOKEN_COUNT, emb_dim))
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])

            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)

            is_id = [(int(vs) > seq_id_threshold) or (slot_hash_buckets[i] > 0)
                      for i, vs in enumerate(vocab_sizes)]
            return module_list, index_map, is_id, slot_hash_buckets

        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}
        self._seq_is_id = {}
        self._seq_vocab_sizes = {}
        self._seq_hash_buckets = {}
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id, hash_bkts = _make_seq_embs(vs, hash_bucket_size=DEFAULT_HASH_BUCKETS)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_vocab_sizes[domain] = vs
            self._seq_hash_buckets[domain] = hash_bkts
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                RMSNorm(d_model),
            )

        if num_time_buckets > 0:
            self.time_embedding = nn.Embedding(num_time_buckets + 4, d_model)

        self.seq_hour_embedding = nn.Embedding(24 + 4, d_model)
        self.seq_weekday_embedding = nn.Embedding(7 + 4, d_model)
        self.seq_minute_embedding = nn.Embedding(60 + 4, d_model)
        self.seq_day_embedding = nn.Embedding(31 + 4, d_model)
        self.seq_month_embedding = nn.Embedding(12 + 4, d_model)
        self.seq_gap_bucket_embedding = nn.Embedding(num_time_buckets + 4, d_model)

        self.intent_generator = IntentGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_intents=num_intents,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
        )

        self.blocks = nn.ModuleList([
            CRAFTBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_intents=num_intents,
                num_context_tokens=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                field_mixer_mode=field_mixer_mode,
            )
            for _ in range(num_craft_blocks)
        ])

        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        self.output_proj = nn.Sequential(
            nn.Linear(num_intents * self.num_sequences * d_model, d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )

        self.emb_dropout = nn.Dropout(dropout_rate)

        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # Auxiliary head: predict log1p(label_time - timestamp)
        self.aux_time_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

        self.ns_use_gate = ns_use_gate
        if ns_use_gate:
            self.ns_gate_net = nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.SiLU(),
                nn.Linear(d_model // 4, self.num_ns),
            )

        self._init_params()

        logging.info(
            f"Structured user_dense enabled: "
            f"special_dense_tokens={self.special_user_dense_token_count}, "
            f"pair_tokens={self.pair_token_count}, total_num_ns={self.num_ns}, "
            f"ns_use_gate={ns_use_gate}, "
            f"craft_blocks={num_craft_blocks}, "
            f"user_emb_dim={self.emb_dim}, item_emb_dim={self.item_emb_dim}"
        )

        if emb_skip_threshold > 0:
            def _count_hash_stats(vocab_sizes, emb_index, hash_bkts=None):
                skipped = sum(1 for idx in emb_index if idx == -1)
                hashed = sum(1 for b in (hash_bkts or []) if int(b) > 0)
                return skipped, hashed, len(vocab_sizes)

            for domain in self.seq_domains:
                s, h, t = _count_hash_stats(
                    self._seq_vocab_sizes[domain],
                    self._seq_emb_index[domain],
                    self._seq_hash_buckets.get(domain, []),
                )
                if s > 0 or h > 0:
                    logging.info(
                        f"emb_skip_threshold={emb_skip_threshold}: {domain} "
                        f"skipped {s}/{t} features; hashed {h}/{t}"
                    )

            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                s = sum(1 for idx in tokenizer._emb_index if idx == -1)
                h = sum(1 for b in getattr(tokenizer, "_feat_hash_buckets", []) if int(b) > 0)
                t = len(tokenizer._emb_index)
                if s > 0 or h > 0:
                    logging.info(
                        f"emb_skip_threshold={emb_skip_threshold}: {name} "
                        f"skipped {s}/{t} features; hashed {h}/{t}"
                    )

    def _init_params(self) -> None:
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[2, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            for emb in tokenizer.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[2, :] = 0

        for module in self.pair_tokenizers.values():
            if module.int_emb is not None:
                nn.init.xavier_normal_(module.int_emb.weight.data)
                module.int_emb.weight.data[2, :] = 0

        if self.num_time_buckets > 0:
            nn.init.xavier_normal_(self.time_embedding.weight.data)
            self.time_embedding.weight.data[2, :] = 0

        for emb in [
            self.seq_hour_embedding,
            self.seq_weekday_embedding,
            self.seq_minute_embedding,
            self.seq_day_embedding,
            self.seq_month_embedding,
            self.seq_gap_bucket_embedding,
            self.sample_hour_emb,
        ]:
            nn.init.xavier_normal_(emb.weight.data)
            emb.weight.data[2, :] = 0

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for d in self.seq_domains:
            emb_list = self._seq_embs[d]
            vocab_sizes = self._seq_vocab_sizes[d]
            emb_index = self._seq_emb_index[d]
            hash_bkts = self._seq_hash_buckets.get(d, [])
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    continue
                emb = emb_list[real_idx]
                hb = hash_bkts[i] if i < len(hash_bkts) else 0
                effective_card = hb if hb > 0 else int(vs)
                if effective_card > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[2, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for tokenizer, specs in [
            (self.user_ns_tokenizer, self.user_ns_tokenizer.feature_specs),
            (self.item_ns_tokenizer, self.item_ns_tokenizer.feature_specs),
        ]:
            hash_bkts = getattr(tokenizer, "_feat_hash_buckets", [])
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                hb = hash_bkts[i] if i < len(hash_bkts) else 0
                effective_card = hb if hb > 0 else int(vs)
                if effective_card > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[2, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for module in self.pair_tokenizers.values():
            if module.int_emb is not None:
                if module.vocab_size > cardinality_threshold:
                    nn.init.xavier_normal_(module.int_emb.weight.data)
                    module.int_emb.weight.data[2, :] = 0
                    reinit_ptrs.add(module.int_emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        if self.num_time_buckets > 0:
            skip_count += 1

        logging.info(
            f"Re-initialized {reinit_count} high-cardinality Embeddings "
            f"(vocab>{cardinality_threshold}), kept {skip_count}"
        )
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _slice_user_dense(self, user_dense_feats: torch.Tensor, fid: int) -> Optional[torch.Tensor]:
        if fid not in self._user_dense_slices:
            return None
        offset, length = self._user_dense_slices[fid]
        if offset >= user_dense_feats.shape[1]:
            return None
        end = min(offset + length, user_dense_feats.shape[1])
        out = user_dense_feats[:, offset:end]
        if out.shape[1] < length:
            out = F.pad(out, (0, length - out.shape[1]))
        return out

    def _slice_user_int(self, user_int_feats: torch.Tensor, fid: int) -> Optional[torch.Tensor]:
        if fid not in self.user_int_fid_to_spec:
            return None
        _, offset, length = self.user_int_fid_to_spec[fid]
        if offset >= user_int_feats.shape[1]:
            return None
        end = min(offset + length, user_int_feats.shape[1])
        out = user_int_feats[:, offset:end]
        if out.shape[1] < length:
            out = F.pad(out, (0, length - out.shape[1]), value=-1)
        return out

    def _build_user_dense_tokens(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> List[torch.Tensor]:
        ns_tokens: List[torch.Tensor] = []

        for fid in self.special_user_dense_fids:
            if str(fid) not in self.special_user_dense_tokenizers:
                continue
            x = self._slice_user_dense(user_dense_feats, fid)
            if x is None:
                continue
            token = self.special_user_dense_tokenizers[str(fid)](x).unsqueeze(1)
            ns_tokens.append(token)

        for fid in self.paired_user_fids:
            if str(fid) not in self.pair_tokenizers:
                continue
            int_x = self._slice_user_int(user_int_feats, fid)
            dense_x = self._slice_user_dense(user_dense_feats, fid)
            if int_x is None or dense_x is None:
                continue
            pair_len = min(int_x.shape[1], dense_x.shape[1])
            token = self.pair_tokenizers[str(fid)](
                int_x[:, :pair_len],
                dense_x[:, :pair_len],
            ).unsqueeze(1)
            ns_tokens.append(token)

        return ns_tokens

    def _build_sample_time_token(
        self,
        sample_hour: torch.Tensor,
    ) -> torch.Tensor:
        h = self.sample_hour_emb(sample_hour.long() + 3)  # [B, d_model]
        return h.unsqueeze(1)  # [B, 1, d_model]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        hash_buckets: List[int],
        time_bucket_ids: torch.Tensor,
        time_hour_ids: torch.Tensor,
        time_weekday_ids: torch.Tensor,
        time_minute_ids: torch.Tensor,
        time_day_ids: torch.Tensor,
        time_month_ids: torch.Tensor,
        gap_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        B, S, L = seq.shape
        emb_list = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                raw_ids = seq[:, i, :] + RESERVED_TOKEN_COUNT
                hb = hash_buckets[i] if i < len(hash_buckets) else 0
                if hb > 0:
                    raw_ids = _remap_hashed_ids(raw_ids, hb)
                e = emb(raw_ids)
                if is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)
        token_emb = F.gelu(proj(cat_emb))

        if self.num_time_buckets > 0:
            token_emb = token_emb + self.time_embedding(time_bucket_ids + 3)

        token_emb = token_emb + self.seq_hour_embedding(time_hour_ids + 3)
        token_emb = token_emb + self.seq_weekday_embedding(time_weekday_ids + 3)
        token_emb = token_emb + self.seq_minute_embedding(time_minute_ids + 3)
        token_emb = token_emb + self.seq_day_embedding(time_day_ids + 3)
        token_emb = token_emb + self.seq_month_embedding(time_month_ids + 3)
        token_emb = token_emb + self.seq_gap_bucket_embedding(gap_bucket_ids + 3)

        return token_emb

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)
        return idx >= seq_len.unsqueeze(1)

    def _run_multi_seq_blocks(
        self,
        intent_tokens_list: list,
        context_tokens: torch.Tensor,
        sequence_tokens_list: list,
        sequence_masks_list: list,
        apply_dropout: bool = True
    ) -> torch.Tensor:
        if apply_dropout:
            intent_tokens_list = [self.emb_dropout(intent) for intent in intent_tokens_list]
            context_tokens = self.emb_dropout(context_tokens)
            sequence_tokens_list = [self.emb_dropout(sequence) for sequence in sequence_tokens_list]

        current_intents = intent_tokens_list
        current_context = context_tokens
        current_sequences = sequence_tokens_list
        current_masks = sequence_masks_list
        initial_intents = [intent.detach() for intent in current_intents]
        initial_sequences = [sequence.detach() for sequence in current_sequences]

        for block in self.blocks:
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = current_sequences[0].device
                for seq_i in current_sequences:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            current_intents, current_context, current_sequences, current_masks = block(
                intent_tokens_list=current_intents,
                context_tokens=current_context,
                sequence_tokens_list=current_sequences,
                sequence_padding_masks=current_masks,
                initial_intent_tokens_list=initial_intents,
                initial_sequence_tokens_list=initial_sequences,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )

        batch_size = current_intents[0].shape[0]
        all_intents = torch.cat(current_intents, dim=1)
        output = all_intents.view(batch_size, -1)
        output = self.output_proj(output)

        return output

    def _build_ns_tokens(self, inputs: ModelInput) -> torch.Tensor:
        user_ns = self.user_ns_tokenizer(inputs.user_int_feats)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)

        ns_parts = [user_ns]

        if inputs.user_dense_feats is not None and inputs.user_dense_feats.shape[1] > 0:
            structured_user_dense_tokens = self._build_user_dense_tokens(
                inputs.user_int_feats,
                inputs.user_dense_feats,
            )
            ns_parts.extend(structured_user_dense_tokens)

        ns_parts.append(item_ns)

        if self.has_item_dense:
            item_dense_tok = self.item_dense_tokenizer(inputs.item_dense_feats)
            ns_parts.append(item_dense_tok)

        sample_time_tok = self._build_sample_time_token(
            inputs.sample_hour,
        )
        ns_parts.append(sample_time_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)

        if self.ns_use_gate:
            token_summary = ns_tokens.mean(dim=1)
            delta = torch.tanh(self.ns_gate_net(token_summary)).unsqueeze(-1)
            ns_tokens = ns_tokens * (1.0 + delta)

        return ns_tokens

    def forward(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        ns_tokens = self._build_ns_tokens(inputs)

        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain],
                self._seq_proj[domain],
                self._seq_is_id[domain],
                self._seq_emb_index[domain],
                self._seq_hash_buckets[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_time_hours[domain],
                inputs.seq_time_weekdays[domain],
                inputs.seq_time_minutes[domain],
                inputs.seq_time_days[domain],
                inputs.seq_time_months[domain],
                inputs.seq_gap_buckets[domain],
            )
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        intent_tokens_list = self.intent_generator(ns_tokens, seq_tokens_list, seq_masks_list)

        output = self._run_multi_seq_blocks(
            intent_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training
        )

        logits = self.clsfier(output)
        aux_time_pred = self.aux_time_head(output).squeeze(-1)
        return logits, aux_time_pred

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        ns_tokens = self._build_ns_tokens(inputs)

        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain],
                self._seq_proj[domain],
                self._seq_is_id[domain],
                self._seq_emb_index[domain],
                self._seq_hash_buckets[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_time_hours[domain],
                inputs.seq_time_weekdays[domain],
                inputs.seq_time_minutes[domain],
                inputs.seq_time_days[domain],
                inputs.seq_time_months[domain],
                inputs.seq_gap_buckets[domain],
            )
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        intent_tokens_list = self.intent_generator(ns_tokens, seq_tokens_list, seq_masks_list)

        output = self._run_multi_seq_blocks(
            intent_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False
        )

        logits = self.clsfier(output)
        return logits, output
