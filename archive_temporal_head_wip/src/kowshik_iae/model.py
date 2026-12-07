"""TriDet-style temporal detector: Conv1D+LayerNorm backbone -> parameter-free
Max/Avg pooling pyramid -> shared cls/reg heads.

Spec source: docs/plan.md sec 6/8 (paper: arXiv:2502.08299, adapted -- DINOv3
per-frame features instead of their clip-based dual-branch input).

Kept deliberately small: one video = one sample (batch size 1), so there is
no padding/masking logic anywhere in this file.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# level l covers events of duration [2^l, 2^(l+1)) seconds, except level 0
# (which also covers everything below 2s) and the last level (covers
# everything above its lower bound). Matches the level<->duration mapping
# in docs/plan.md sec 6/8 (level 0 approx 1s/cell ... level 6 approx 64s/cell).
def level_duration_ranges(num_levels):
    bounds = [2 ** l for l in range(num_levels + 2)]  # 1,2,4,8,...
    ranges = []
    for l in range(num_levels + 1):
        lo = 0 if l == 0 else bounds[l]
        hi = float("inf") if l == num_levels else bounds[l + 1]
        ranges.append((lo, hi))
    return ranges


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dim of a (B, C, T) tensor."""

    def __init__(self, num_channels):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class ConvBackbone(nn.Module):
    """Two Conv1D + LayerNorm layers, per the paper's spec."""

    def __init__(self, in_dim=384, hidden_dim=256):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.ln1 = ChannelLayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.ln2 = ChannelLayerNorm(hidden_dim)
        self.act = nn.GELU()

    def forward(self, x):  # x: (B, in_dim, T)
        x = self.act(self.ln1(self.conv1(x)))
        x = self.act(self.ln2(self.conv2(x)))
        return x  # (B, hidden_dim, T)


class PoolingPyramid(nn.Module):
    """Parameter-free Max/Avg pooling pyramid (paper Eq. 4): Zl = Zl_max + Zl_avg."""

    def __init__(self, num_levels=7):
        super().__init__()
        self.num_levels = num_levels
        self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        self.avgpool = nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True)

    def forward(self, z1):  # z1: (B, C, T)
        levels = [z1]
        zm, za = z1, z1
        for _ in range(self.num_levels):
            zm = self.maxpool(zm)
            za = self.avgpool(za)
            levels.append(zm + za)
        return levels  # list of (B, C, T_l), length num_levels + 1


class Heads(nn.Module):
    """Shared classification + regression heads, applied independently at
    each pyramid level (standard FPN-style weight sharing)."""

    def __init__(self, hidden_dim=256, num_classes=2):
        super().__init__()
        self.cls_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.cls_out = nn.Conv1d(hidden_dim, num_classes, kernel_size=3, padding=1)
        self.reg_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.reg_out = nn.Conv1d(hidden_dim, 2, kernel_size=3, padding=1)  # left, right distance
        self.act = nn.ReLU()

    def forward(self, feat):  # feat: (B, C, T)
        cls_logits = self.cls_out(self.act(self.cls_conv(feat)))  # (B, num_classes, T)
        reg = F.relu(self.reg_out(self.act(self.reg_conv(feat))))  # (B, 2, T), non-negative
        return cls_logits, reg


class SpatialAdapter(nn.Module):

    def __init__(self, in_dim=384, hidden_dim=128):
        super().__init__()
        self.attn_score = nn.Linear(in_dim, 1)
        self.refine = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, patch_tokens):
        weights = torch.softmax(self.attn_score(patch_tokens), dim=2)
        pooled = (patch_tokens * weights).sum(dim=2) 
        return pooled + self.refine(pooled) 


class MultiDepthSpatialAdapter(nn.Module):
    """[ablation, docs/plan.md] Same idea as SpatialAdapter, but pools patch
    tokens from several transformer-block depths independently (one
    attn-pool head per depth, no shared refine MLP) and fuses the pooled
    vectors with a single linear layer -- the same shape of idea as
    DBT-Bleed's multi-depth spatial adapters (their MFCFC variant: pool
    per depth, concat, fully-connected fuse), not a line-for-line copy.

    Depths themselves are decided at feature-extraction time (which
    transformer blocks got cached, see extract_patch_features_mid.py) --
    this module just fuses however many depths it's handed.

    v2 fix (docs/plan.md): v1 had no residual on `fuse`'s output, so at
    init the entire signal fed downstream was whatever an untrained
    LayerNorm->Linear->GELU->Linear produced -- not close to any sensible
    default, unlike SpatialAdapter's `pooled + refine(pooled)`, which
    starts anchored near plain average-pooling. `fuse` here takes a
    concat of all depths as input but must output single-depth width, so
    the residual can't be a raw add against the concat -- it's added
    against the *mean* of the per-depth pooled vectors instead (the
    natural multi-depth analogue of "start near average pooling"), and
    `fuse`'s last layer is zero-initialized (weight and bias) so
    `fuse(concat) == 0` at init and the module starts as exactly that mean,
    with `fuse` free to learn a nonzero correction from there.
    """

    def __init__(self, in_dim=384, hidden_dim=128, num_depths=2):
        super().__init__()
        self.num_depths = num_depths
        self.attn_scores = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(num_depths)])
        self.fuse = nn.Sequential(
            nn.LayerNorm(in_dim * num_depths),
            nn.Linear(in_dim * num_depths, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, patch_tokens_by_depth):  # list of (B, T, P, C), len num_depths
        assert len(patch_tokens_by_depth) == self.num_depths
        pooled = []
        for tokens, attn_score in zip(patch_tokens_by_depth, self.attn_scores):
            weights = torch.softmax(attn_score(tokens), dim=2)  # (B, T, P, 1)
            pooled.append((tokens * weights).sum(dim=2))  # (B, T, C)
        concat = torch.cat(pooled, dim=-1)  # (B, T, C * num_depths)
        mean_pooled = torch.stack(pooled, dim=0).mean(dim=0)  # (B, T, C)
        return mean_pooled + self.fuse(concat)  # (B, T, C) -- zero-init fuse -> starts at mean_pooled


class TemporalAdapter(nn.Module):
    """[ablation, docs/plan.md] Lets each frame's pooled feature attend to
    nearby frames in the same video, before the ConvBackbone -- the same
    shape of idea as DBT-Bleed's Multi-scale Temporal Adapter (MTA, see
    docs/adapter_code_walkthrough.md Part 1.2: learned frame-position
    embeddings + a small self-attention Transformer over time), with two
    differences forced by our task rather than chosen for style:

    1. DBT-Bleed pools the transformer's output down to one vector per
       *video* (clip classification only needs that); that would throw
       away exactly the per-frame resolution our regression head needs
       to localize events in time, so this keeps the full (B, T, C)
       sequence -- mixes information across time, never collapses it.
    2. DBT-Bleed's adapter runs over short clips (num_frames=16, or up to
       their 300-frame windows at most) -- full O(T^2) self-attention is
       cheap at that length. Our videos run up to ~10,700 frames (full
       Strasbourg videos, not clips); a literal copy of their design
       (attention over the whole video, one learned position embedding
       per absolute frame index) would mean a >10,000^2 attention matrix
       per layer, and a position-embedding table mostly never trained
       (few videos are long enough to reach its later entries). Neither
       is a reasonable ablation. Fixed by chunking the video into
       non-overlapping windows of `window` frames and running
       self-attention *within* each chunk independently (frames in
       different chunks don't exchange information through this module
       at all) -- bounded cost, a position table sized to the window
       instead of the video, and still materially more temporal context
       per frame than the ConvBackbone's kernel-3 convolutions have on
       their own. The pyramid's own pooling already mixes information
       across chunk boundaries at coarser levels, downstream of this.

    Residual with a learned, zero-initialized scale (`out_scale`): starts
    at exactly `x` (identity) regardless of the Transformer's own random
    init, same fix pattern as `SpatialAdapter`/`MultiDepthSpatialAdapter`
    (docs/plan.md's "Correction on single-depth" / "the actual bug"
    sections) -- applied from the start here instead of discovered as a
    bug afterward.
    """

    def __init__(self, in_dim=384, num_layers=2, num_heads=6, window=512, dropout=0.1):
        super().__init__()
        self.window = window
        self.frame_position_embeddings = nn.Embedding(window, in_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_dim, nhead=num_heads, dim_feedforward=in_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):  # x: (B, T, C)
        b, t, c = x.shape
        w = self.window
        pad = (-t) % w
        x_padded = F.pad(x, (0, 0, 0, pad)) if pad else x  # pad along T with zeros
        t_padded = x_padded.shape[1]
        num_chunks = t_padded // w

        chunks = x_padded.reshape(b * num_chunks, w, c)  # each chunk its own "batch" item -- attention stays within it
        position_ids = torch.arange(w, device=x.device).unsqueeze(0).expand(chunks.shape[0], -1)
        chunks = chunks + self.frame_position_embeddings(position_ids)
        out = self.transformer(chunks)
        out = out.reshape(b, t_padded, c)[:, :t]  # back to (B, T, C), drop padding

        return x + self.out_scale * out  # identity at init (out_scale == 0)


class TemporalDetector(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=256, num_levels=7, class_names=("bleeding", "mechanical"),
                 use_spatial_adapter=False, spatial_adapter_hidden=128,
                 use_multidepth_adapter=False, multidepth_num_depths=2,
                 use_temporal_adapter=False, temporal_adapter_layers=2, temporal_adapter_heads=6):
        super().__init__()
        self.class_names = list(class_names)
        self.num_levels = num_levels
        assert not (use_spatial_adapter and use_multidepth_adapter), "pick one spatial-adapter mode"
        if use_spatial_adapter:
            self.spatial_adapter = SpatialAdapter(in_dim, spatial_adapter_hidden)
        elif use_multidepth_adapter:
            self.spatial_adapter = MultiDepthSpatialAdapter(in_dim, spatial_adapter_hidden, multidepth_num_depths)
        else:
            self.spatial_adapter = None
        self.temporal_adapter = (
            TemporalAdapter(in_dim, temporal_adapter_layers, temporal_adapter_heads)
            if use_temporal_adapter else None
        )
        self.backbone = ConvBackbone(in_dim, hidden_dim)
        self.pyramid = PoolingPyramid(num_levels)
        self.heads = Heads(hidden_dim, num_classes=len(self.class_names))
        self.level_ranges = level_duration_ranges(num_levels)

    def forward(self, x):
        """x: (B, T, in_dim) pooled features [existing behaviour, unchanged],
        (B, T, P, in_dim) patch tokens if a single-depth spatial adapter is
        attached, or a list of (B, T, P, in_dim) tensors (one per depth) if
        a multi-depth adapter is attached. Returns a list of per-level dicts."""
        if isinstance(x, (list, tuple)):
            assert isinstance(self.spatial_adapter, MultiDepthSpatialAdapter), \
                "got a list of depth tensors but no multi-depth adapter attached"
            x = self.spatial_adapter(x)  # list of (B, T, P, C) -> (B, T, C)
        elif x.dim() == 4:
            assert self.spatial_adapter is not None, "got patch tokens (4D input) but no spatial adapter attached"
            x = self.spatial_adapter(x)  # (B, T, P, C) -> (B, T, C)
        if self.temporal_adapter is not None:
            x = self.temporal_adapter(x)  # (B, T, C) -> (B, T, C), time-mixed
        x = x.transpose(1, 2)  # (B, in_dim, T)
        z1 = self.backbone(x)
        levels = self.pyramid(z1)
        outputs = []
        for l, feat in enumerate(levels):
            cls_logits, reg = self.heads(feat)
            stride = 2 ** l
            t_l = feat.shape[-1]
            outputs.append({
                "level": l,
                "stride": stride,
                "cls_logits": cls_logits,  # (B, num_classes, T_l)
                "reg": reg,  # (B, 2, T_l)
                "center_time": (torch.arange(t_l, device=feat.device, dtype=torch.float32) + 0.5) * stride,
            })
        return outputs
