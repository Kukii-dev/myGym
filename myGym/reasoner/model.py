"""
Reasoner Module — multimodal reasoning for object grounding and action sequencing.

Architecture overview:
  1. Encoders: HumanPoseEncoder (GCN + pointing ray), ObjectSetEncoder
     (MLP+Transformer), LanguageEncoder (Transformer)
  2. Fusion: cross-attention, language + gesture tokens query the objects
  3. Heads: target pointer, reference pointer (+ "none"), autoregressive
     action decoder (<START> A G M D W <END>)

Object colour/shape embeddings and word embeddings share one table, so
"green" the word and "green" the colour start as the same vector.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_softmax_weights(x: torch.Tensor, query: torch.Tensor,
                            mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Attention weights (B, L) of x (B, L, D) w.r.t. a learned query (D,). mask: True = ignore."""
    scores = torch.matmul(x, query) / math.sqrt(x.size(-1))
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


def _masked_softmax_pool(x: torch.Tensor, query: torch.Tensor,
                         mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Attention pooling of x (B, L, D) with a learned query (D,) → (B, D)."""
    w = _masked_softmax_weights(x, query, mask)
    return torch.bmm(w.unsqueeze(1), x).squeeze(1)


# ---------------------------------------------------------------------------
# Human Pose Encoder — Graph Convolutional Network
# ---------------------------------------------------------------------------

class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.matmul(x, self.weight)
        return torch.matmul(adj, support) + self.bias


class HumanPoseEncoder(nn.Module):
    """
    GCN over the skeleton joints of every gesture frame (max-pooled over joints),
    plus a gesture-order embedding and a temporal convolution over frames.

    Two attention distributions over the joints give the pointing ray origin and
    tip. ray_prior=(origin_idx, tip_idx) initialises them (e.g. elbow → wrist);
    both stay trainable.

    Input:  pose (B, T, K, 3) or (B, K, 3); pose_mask (B, T), True = padded frame
    """

    def __init__(
        self,
        num_joints: int = 41,
        coord_dim: int = 3,
        hidden_dim: int = 64,
        out_dim: int = 128,
        adjacency: Optional[torch.Tensor] = None,
        max_frames: int = 4,
        ray_prior: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        self.num_joints = num_joints
        if adjacency is None:
            adjacency = torch.ones(num_joints, num_joints)
        self.register_buffer("adj", self._normalise_adjacency(adjacency.float()))
        self.gc1  = GraphConvolution(coord_dim, hidden_dim)
        self.gc2  = GraphConvolution(hidden_dim, hidden_dim)
        self.gc3  = GraphConvolution(hidden_dim, out_dim)
        self.frame_embed = nn.Embedding(max_frames, out_dim)
        self.temporal    = nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(out_dim)

        # Joint attentions of the pointing ray: feature-dependent part + per-joint bias
        self.ray_origin_att  = nn.Linear(out_dim, 1)
        self.ray_tip_att     = nn.Linear(out_dim, 1)
        for lin in (self.ray_origin_att, self.ray_tip_att):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.ray_origin_bias = nn.Parameter(torch.zeros(num_joints))
        self.ray_tip_bias    = nn.Parameter(torch.zeros(num_joints))
        if ray_prior is not None:
            self.set_ray_prior(*ray_prior)

    def set_ray_prior(self, origin_idx: int, tip_idx: int, strength: float = 6.0):
        with torch.no_grad():
            if 0 <= origin_idx < self.num_joints:
                self.ray_origin_bias[origin_idx] = strength
            if 0 <= tip_idx < self.num_joints:
                self.ray_tip_bias[tip_idx] = strength

    @staticmethod
    def _normalise_adjacency(adj: torch.Tensor) -> torch.Tensor:
        """D^-1/2 (A + I) D^-1/2"""
        adj = ((adj > 0) | torch.eye(adj.size(0), dtype=torch.bool, device=adj.device)).float()
        d = adj.sum(dim=1).clamp(min=1).pow(-0.5)
        return d.unsqueeze(1) * adj * d.unsqueeze(0)

    def _joint_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, self.adj))
        x = F.relu(self.gc2(x, self.adj))
        return self.gc3(x, self.adj)

    def _ray_weights(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Joint attention (…, K) of the ray origin and tip."""
        a_o = torch.softmax(self.ray_origin_att(h).squeeze(-1) + self.ray_origin_bias, dim=-1)
        a_t = torch.softmax(self.ray_tip_att(h).squeeze(-1) + self.ray_tip_bias, dim=-1)
        return a_o, a_t

    @torch.no_grad()
    def ray_attention(self, pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Joint attention of the ray origin and tip for every gesture, (B, T, K) each."""
        if pose.dim() == 3:
            pose = pose.unsqueeze(1)
        B, T, K, C = pose.shape
        a_o, a_t = self._ray_weights(self._joint_features(pose.reshape(B * T, K, C)))
        return a_o.view(B, T, K), a_t.view(B, T, K)

    def _pointing_ray(self, h: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        a_o, a_t = self._ray_weights(h)
        origin = torch.bmm(a_o.unsqueeze(1), coords).squeeze(1)
        tip    = torch.bmm(a_t.unsqueeze(1), coords).squeeze(1)
        d = tip - origin
        return {"tip": tip, "dir": d / (d.norm(dim=-1, keepdim=True) + 1e-6)}

    def encode(self, pose: torch.Tensor, pose_mask: Optional[torch.Tensor] = None,
               return_rays: bool = False):
        """
        Returns:
            tokens (B, T, D), pose_mask (B, T), pooled (B, D)
            [, rays {"tip": (B, T, 3), "dir": (B, T, 3)}]
        """
        if pose.dim() == 3:
            pose = pose.unsqueeze(1)
        B, T, K, C = pose.shape
        if pose_mask is None:
            pose_mask = torch.zeros(B, T, dtype=torch.bool, device=pose.device)

        flat = pose.reshape(B * T, K, C)
        h = self._joint_features(flat)
        x = h.max(dim=1).values.view(B, T, -1)
        order = torch.arange(T, device=pose.device).clamp(max=self.frame_embed.num_embeddings - 1)
        x = x + self.frame_embed(order).unsqueeze(0)
        keep = (~pose_mask).unsqueeze(-1).float()
        x = x * keep
        x = x + F.relu(self.temporal(x.transpose(1, 2)).transpose(1, 2))
        tokens = self.norm(x) * keep

        pooled = tokens.masked_fill(pose_mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        if not return_rays:
            return tokens, pose_mask, pooled
        rays = {k: v.view(B, T, -1) for k, v in self._pointing_ray(h, flat[..., :3]).items()}
        return tokens, pose_mask, pooled, rays

    def forward(self, pose: torch.Tensor, pose_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encode(pose, pose_mask)[2]


class PointingRayScorer(nn.Module):
    """
    Scores (B, T, N) how well each object lies on each gesture's pointing ray.
    Features: cosine of the angle, perpendicular distance, distance along the
    ray and Euclidean distance (all from the tip). The +cos −perp term starts
    the scorer as a ray-casting rule.
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.cos_w  = nn.Parameter(torch.tensor(2.0))
        self.perp_w = nn.Parameter(torch.tensor(2.0))

    @staticmethod
    def features(tip: torch.Tensor, dirn: torch.Tensor, obj_pos: torch.Tensor) -> torch.Tensor:
        rel   = obj_pos.unsqueeze(1) - tip.unsqueeze(2)                  # (B, T, N, 3)
        along = (rel * dirn.unsqueeze(2)).sum(-1)
        dist  = rel.norm(dim=-1) + 1e-6
        perp  = (dist ** 2 - along ** 2).clamp(min=1e-8).sqrt()
        cos   = along / dist
        return torch.stack([cos, 5.0 * perp, 2.0 * along, 2.0 * dist], dim=-1)

    def forward(self, tip: torch.Tensor, dirn: torch.Tensor, obj_pos: torch.Tensor) -> torch.Tensor:
        f = self.features(tip, dirn, obj_pos)
        return self.mlp(f).squeeze(-1) + self.cos_w * f[..., 0] - self.perp_w * f[..., 1]


# ---------------------------------------------------------------------------
# Object Set Encoder
# ---------------------------------------------------------------------------

class ObjectSetEncoder(nn.Module):
    """
    Input:
        objects  (B, N, 6)  — continuous [x, y, z, roll, pitch, yaw]
        obj_cat  (B, N, C)  — [color, shape, size, texture] ids in the language vocab
                              (fewer columns are padded)
    Returns:
        obj_emb   (B, N, out_dim)  — contextualised object embeddings
        color_emb (B, N, E)        — raw colour embedding (pre-MLP)
        shape_emb (B, N, E)        — raw shape  embedding (pre-MLP)
    """

    CONT_DIM = 6

    def __init__(
        self,
        lang_vocab_size: int,
        cat_embed_dim: int = 32,
        hidden_dim: int = 128,
        out_dim: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        num_cats: int = 4,
    ):
        super().__init__()
        self.num_cats  = num_cats
        self.cat_embed = nn.Embedding(lang_vocab_size, cat_embed_dim)
        self.obj_mlp = nn.Sequential(
            nn.Linear(self.CONT_DIM + num_cats * cat_embed_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim), nn.ReLU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=out_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                                 enable_nested_tensor=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        objects: torch.Tensor,
        obj_cat: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obj_cat = F.pad(obj_cat, (0, max(0, self.num_cats - obj_cat.size(-1))))[..., :self.num_cats]
        cat_embs = self.cat_embed(obj_cat)                     # (B, N, num_cats, E)
        x = self.obj_mlp(torch.cat([objects, cat_embs.flatten(2)], dim=-1))
        x = self.transformer(x, src_key_padding_mask=mask)
        return self.norm(x), cat_embs[:, :, 0], cat_embs[:, :, 1]


# ---------------------------------------------------------------------------
# Language Encoder
# ---------------------------------------------------------------------------

class LanguageEncoder(nn.Module):
    """
    Returns:
        seq_out:  (B, T, D) — post-transformer per-token vectors
        sent_vec: (B, D)    — mean-pooled sentence vector
        raw_emb:  (B, T, D) — pre-transformer token embeddings
    """

    def __init__(
        self,
        vocab_size: int = 0,
        embed_dim: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 64,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim) if vocab_size > 0 else None
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads,
            dim_feedforward=embed_dim * 4, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                                 enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_emb = self.embedding(tokens) if tokens.dtype in (torch.long, torch.int) else tokens
        x = raw_emb + self.pos_encoding[:, :raw_emb.size(1), :]
        seq_out = self.norm(self.transformer(x, src_key_padding_mask=mask))

        if mask is not None:
            lengths  = (~mask).sum(dim=1, keepdim=True).clamp(min=1)
            sent_vec = (seq_out * (~mask).unsqueeze(-1).float()).sum(1) / lengths
        else:
            sent_vec = seq_out.mean(dim=1)
        return seq_out, sent_vec, raw_emb


# ---------------------------------------------------------------------------
# Multimodal Cross-Attention Fusion
# ---------------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Queries = language tokens + gesture tokens, Keys/Values = encoded objects.

    Returns:
        fused      (B, L+T, D) — queries enriched with the attended objects
        fused_mask (B, L+T)    — True = padding
        context    (B, D)      — attention-pooled multimodal context vector
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.type_embed = nn.Embedding(2, d_model)          # 0 = language, 1 = gesture
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(),
                                   nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.pool_query = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(
        self,
        lang_seq: torch.Tensor,
        gest_tokens: torch.Tensor,
        obj_embeddings: torch.Tensor,
        lang_mask: Optional[torch.Tensor] = None,
        gest_mask: Optional[torch.Tensor] = None,
        obj_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = lang_seq.shape
        T = gest_tokens.size(1)
        if lang_mask is None:
            lang_mask = torch.zeros(B, L, dtype=torch.bool, device=lang_seq.device)
        if gest_mask is None:
            gest_mask = torch.zeros(B, T, dtype=torch.bool, device=lang_seq.device)

        q = torch.cat([lang_seq + self.type_embed.weight[0],
                       gest_tokens + self.type_embed.weight[1]], dim=1)
        q_mask = torch.cat([lang_mask, gest_mask], dim=1)

        attn, _ = self.cross_attn(q, obj_embeddings, obj_embeddings, key_padding_mask=obj_mask)
        x = self.norm1(q + attn)
        x = self.norm2(x + self.ffn(x))
        return x, q_mask, _masked_softmax_pool(x, self.pool_query, q_mask)


# ---------------------------------------------------------------------------
# Pointer-network grounding heads (target / reference)
# ---------------------------------------------------------------------------

class PointerGroundingHead(nn.Module):
    """
    Pointer network over the N scene objects for one role (target or reference).

    logits_n = α · gated raw colour/shape match   (shared embedding table)
             + β · gated contextual token match
             + γ · <W_p pose_role, obj_n>         (gesture embedding)
             + δ · <W_c ctx_role, obj_n>          (pointer on fusion context)
             + η · g_role · Σ_t w_t · ray_t,n     (pointing-ray geometry)

    w_t selects the gesture of this role (1st → target, 2nd → destination);
    the gate g_role ∈ (0, 1) can switch the gesture term off.
    with_null=True appends a "no such object" logit at index N.
    """

    def __init__(self, d_model: int = 128, with_null: bool = False,
                 alpha_init: float = 4.0, null_init: float = 4.0, ray_gate_init: float = 2.0):
        super().__init__()
        self.with_null  = with_null
        self.ctx_query  = nn.Parameter(torch.randn(d_model) * 0.02)
        self.pose_query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.ctx_proj   = nn.Linear(d_model, d_model)
        self.pose_proj  = nn.Linear(d_model, d_model)
        self.token_gate = nn.Linear(d_model, 1)
        nn.init.zeros_(self.token_gate.weight)
        nn.init.constant_(self.token_gate.bias, 3.0)     # gates start open
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.beta  = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.delta = nn.Parameter(torch.tensor(1.0))
        self.eta   = nn.Parameter(torch.tensor(1.0))
        self.ray_gate = nn.Linear(d_model, 1)
        nn.init.zeros_(self.ray_gate.weight)
        nn.init.constant_(self.ray_gate.bias, ray_gate_init)
        if with_null:
            self.null_proj = nn.Linear(d_model, 1)
            nn.init.constant_(self.null_proj.bias, null_init)

    def forward(
        self,
        raw_lang:    torch.Tensor,             # (B, T, D) raw word embeddings
        lang_seq:    torch.Tensor,             # (B, T, D) contextual word vectors
        obj_emb:     torch.Tensor,             # (B, N, D)
        color_emb:   torch.Tensor,             # (B, N, E)
        shape_emb:   torch.Tensor,             # (B, N, E)
        gest_tokens: torch.Tensor,             # (B, F, D)
        fused:       torch.Tensor,             # (B, L, D)
        obj_mask:    Optional[torch.Tensor] = None,
        lang_mask:   Optional[torch.Tensor] = None,
        gest_mask:   Optional[torch.Tensor] = None,
        fused_mask:  Optional[torch.Tensor] = None,
        point_scores: Optional[torch.Tensor] = None,   # (B, F, N)
    ) -> torch.Tensor:
        D = obj_emb.size(-1)
        E = color_emb.size(-1)

        # Per-token relevance gate for this role (log-space)
        g = F.logsigmoid(self.token_gate(lang_seq)).squeeze(-1)
        if lang_mask is not None:
            g = g.masked_fill(lang_mask, float("-inf"))
        g = g.unsqueeze(1)                                                    # (B, 1, T)

        # Raw match, divided by E so an identical word/attribute pair scores ≈1 at init
        raw_l = raw_lang[:, :, :E].transpose(1, 2)
        raw_score = ((torch.bmm(color_emb, raw_l) / E + g).max(dim=2).values
                     + (torch.bmm(shape_emb, raw_l) / E + g).max(dim=2).values)

        ctx_score = (torch.bmm(obj_emb, lang_seq.transpose(1, 2)) / math.sqrt(D) + g).max(dim=2).values

        frame_w    = _masked_softmax_weights(gest_tokens, self.pose_query, gest_mask)   # (B, F)
        pose_role  = torch.bmm(frame_w.unsqueeze(1), gest_tokens).squeeze(1)
        pose_score = torch.bmm(obj_emb, self.pose_proj(pose_role).unsqueeze(-1)).squeeze(-1) / math.sqrt(D)

        ctx_role  = _masked_softmax_pool(fused, self.ctx_query, fused_mask)
        ptr_score = torch.bmm(obj_emb, self.ctx_proj(ctx_role).unsqueeze(-1)).squeeze(-1) / math.sqrt(D)

        logits = (self.alpha * raw_score + self.beta * ctx_score
                  + self.gamma * pose_score + self.delta * ptr_score)
        if point_scores is not None:
            ray_score = torch.bmm(frame_w.unsqueeze(1), point_scores).squeeze(1)
            logits = logits + self.eta * torch.sigmoid(self.ray_gate(ctx_role)) * ray_score
        if obj_mask is not None:
            logits = logits.masked_fill(obj_mask, float("-inf"))
        if self.with_null:
            logits = torch.cat([logits, self.null_proj(ctx_role)], dim=-1)
        return logits


# ---------------------------------------------------------------------------
# Action Sequencer Head — Autoregressive Transformer Decoder
# ---------------------------------------------------------------------------

class ActionSequencerHead(nn.Module):
    """
    Autoregressive Transformer decoder over [context vector, fused sequence].
    Trained with teacher forcing; generate() decodes greedily until <END>.
    """

    def __init__(
        self,
        action_vocab_size: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 32,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.max_seq_len  = max_seq_len
        self.token_embed  = nn.Embedding(action_vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4, batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.output_proj = nn.Linear(d_model, action_vocab_size)

    @staticmethod
    def _causal_mask(size: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()

    @staticmethod
    def _memory(context, memory, memory_mask):
        mem = context.unsqueeze(1)
        mem_mask = torch.zeros(context.size(0), 1, dtype=torch.bool, device=context.device)
        if memory is not None:
            mem = torch.cat([mem, memory], dim=1)
            if memory_mask is None:
                memory_mask = torch.zeros(memory.shape[:2], dtype=torch.bool, device=context.device)
            mem_mask = torch.cat([mem_mask, memory_mask], dim=1)
        return mem, mem_mask

    def _decode(self, tokens, mem, mem_mask, tgt_mask=None):
        S = tokens.size(1)
        x = self.token_embed(tokens) + self.pos_encoding[:, :S, :]
        out = self.transformer_decoder(x, mem, tgt_mask=self._causal_mask(S, x.device),
                                       tgt_key_padding_mask=tgt_mask,
                                       memory_key_padding_mask=mem_mask)
        return self.output_proj(out)

    def forward(
        self,
        context: torch.Tensor,
        tgt_tokens: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mem, mem_mask = self._memory(context, memory, memory_mask)
        return self._decode(tgt_tokens, mem, mem_mask, tgt_mask)

    @torch.no_grad()
    def generate(
        self,
        context: torch.Tensor,
        start_token_id: int = 1,
        end_token_id: int = 2,
        max_len: int = 20,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, device = context.size(0), context.device
        mem, mem_mask = self._memory(context, memory, memory_mask)
        tokens = torch.full((B, 1), start_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(min(max_len, self.max_seq_len) - 1):
            next_t = self._decode(tokens, mem, mem_mask)[:, -1].argmax(dim=-1)
            next_t = next_t.masked_fill(finished, self.pad_token_id)
            tokens = torch.cat([tokens, next_t.unsqueeze(1)], dim=1)
            finished |= next_t == end_token_id
            if finished.all():
                break
        return tokens


# ---------------------------------------------------------------------------
# Full Reasoner Model
# ---------------------------------------------------------------------------

class ReasonerModel(nn.Module):
    """
    Human pose sequence + object set + language →
    target object, reference object and robot action sequence.
    """

    def __init__(
        self,
        num_joints: int = 41,
        lang_vocab_size: int = 64,
        cat_embed_dim: Optional[int] = None,
        action_vocab_size: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        max_action_len: int = 32,
        max_seq_len: int = 64,
        pad_token_id: int = 0,
        adjacency: Optional[torch.Tensor] = None,
        num_obj_cats: int = 4,
        max_gestures: int = 4,
        ray_prior: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        cat_embed_dim = cat_embed_dim or d_model

        self.pose_encoder = HumanPoseEncoder(
            num_joints=num_joints, coord_dim=3,
            hidden_dim=d_model, out_dim=d_model, adjacency=adjacency,
            max_frames=max_gestures, ray_prior=ray_prior,
        )
        self.ray_scorer = PointingRayScorer()
        self.object_encoder = ObjectSetEncoder(
            lang_vocab_size=lang_vocab_size, cat_embed_dim=cat_embed_dim,
            hidden_dim=d_model, out_dim=d_model, n_heads=n_heads, num_cats=num_obj_cats,
        )
        self.language_encoder = LanguageEncoder(
            vocab_size=lang_vocab_size, embed_dim=d_model,
            n_heads=n_heads, max_seq_len=max_seq_len,
        )
        # Shared word / object attribute embeddings
        if cat_embed_dim == d_model:
            self.object_encoder.cat_embed.weight = self.language_encoder.embedding.weight

        self.fusion      = CrossAttentionFusion(d_model=d_model, n_heads=n_heads)
        self.object_head = PointerGroundingHead(d_model=d_model, with_null=False)
        self.ref_head    = PointerGroundingHead(d_model=d_model, with_null=True)
        self.action_head = ActionSequencerHead(
            action_vocab_size=action_vocab_size, d_model=d_model,
            n_heads=n_heads, max_seq_len=max_action_len, pad_token_id=pad_token_id,
        )

    def _encode(self, pose, objects, obj_cat, lang_tokens, obj_mask, lang_mask, pose_mask):
        gest_tokens, gest_mask, _, rays = self.pose_encoder.encode(pose, pose_mask, return_rays=True)
        point_scores = self.ray_scorer(rays["tip"], rays["dir"], objects[..., :3])
        obj_emb, color_emb, shape_emb = self.object_encoder(objects, obj_cat, mask=obj_mask)
        seq_out, _, raw_emb = self.language_encoder(lang_tokens, mask=lang_mask)
        fused, fused_mask, context = self.fusion(
            seq_out, gest_tokens, obj_emb,
            lang_mask=lang_mask, gest_mask=gest_mask, obj_mask=obj_mask,
        )
        head_in = dict(
            raw_lang=raw_emb, lang_seq=seq_out, obj_emb=obj_emb,
            color_emb=color_emb, shape_emb=shape_emb, gest_tokens=gest_tokens,
            fused=fused, obj_mask=obj_mask, lang_mask=lang_mask,
            gest_mask=gest_mask, fused_mask=fused_mask, point_scores=point_scores,
        )
        return head_in, fused, fused_mask, context

    def forward(
        self,
        pose: torch.Tensor,
        objects: torch.Tensor,
        obj_cat: torch.Tensor,
        lang_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        obj_mask: Optional[torch.Tensor] = None,
        lang_mask: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        pose_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        head_in, fused, fused_mask, context = self._encode(
            pose, objects, obj_cat, lang_tokens, obj_mask, lang_mask, pose_mask)
        return {
            "obj_logits": self.object_head(**head_in),                  # (B, N)
            "ref_logits": self.ref_head(**head_in),                     # (B, N+1), N = none
            "action_logits": self.action_head(context, action_tokens, tgt_mask=action_mask,
                                              memory=fused, memory_mask=fused_mask),
            "context": context,
        }

    @torch.no_grad()
    def predict(
        self,
        pose: torch.Tensor,
        objects: torch.Tensor,
        obj_cat: torch.Tensor,
        lang_tokens: torch.Tensor,
        obj_mask: Optional[torch.Tensor] = None,
        lang_mask: Optional[torch.Tensor] = None,
        start_token_id: int = 1,
        end_token_id: int = 2,
        max_action_len: int = 20,
        pose_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        self.eval()
        head_in, fused, fused_mask, context = self._encode(
            pose, objects, obj_cat, lang_tokens, obj_mask, lang_mask, pose_mask)

        obj_logits = self.object_head(**head_in)
        ref_logits = self.ref_head(**head_in)
        ref_idx = ref_logits.argmax(dim=-1)
        ref_idx = ref_idx.masked_fill(ref_idx == obj_logits.size(1), -1)   # "none" → -1

        action_seq = self.action_head.generate(
            context, start_token_id=start_token_id, end_token_id=end_token_id,
            max_len=max_action_len, memory=fused, memory_mask=fused_mask,
        )
        return {"obj_logits": obj_logits, "obj_idx": obj_logits.argmax(dim=-1),
                "ref_logits": ref_logits, "ref_idx": ref_idx,
                "action_seq": action_seq, "context": context}
