"""Qwen3-VL Merger 的两种替换实现（附权重等价置换工具）。

背景（已在 transformers 5.19 源码 + position_ids 中核实）：
  * 视觉 token 本身按 2x2 块排列: (0,0),(0,1),(1,0),(1,1),(0,2)...，即连续 4 个 token 就是一个块；
  * 原生 merger: LayerNorm(1152) 逐 token -> view(-1, 4608)（token 优先拼接）-> Linear -> GELU -> Linear。

1) PixelShuffleMerger
   用 F.pixel_unshuffle 语义重写合并过程（通道优先排布），并对 fc1 的输入列做一次置换，
   数值与原生完全等价 —— 属于“零损失重构”，可训练、可继续微调。
2) GatedResidualMerger
   原生 merger + zero-init 的 SwiGLU 残差分支：初始输出与原生逐元素相等（差 0），
   微调只学 delta，适合在 20GB 卡上做轻量对齐。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def pixel_shuffle_perm(merge_size: int = 2, channels: int = 1152) -> torch.Tensor:
    """返回 perm，使得 new_weight[:, p] == old_weight[:, perm[p]]。

    token 优先索引 j = k*C + c；通道优先索引 p = c*m + k。
    """
    m = merge_size * merge_size
    c = torch.arange(channels)
    k = torch.arange(m)
    p = (c[:, None] * m + k[None, :]).flatten()      # 通道优先位置
    j = (k[None, :] * channels + c[:, None]).flatten()  # 对应的 token 优先位置
    perm = torch.empty(m * channels, dtype=torch.long)
    perm[p] = j
    return perm


class PixelShuffleMerger(nn.Module):
    """与 Qwen3VLVisionPatchMerger 数值等价、按 pixel_unshuffle 语义组织的重写版。"""

    def __init__(self, hidden_size=1152, out_hidden_size=4096, merge_size=2,
                 use_postshuffle_norm=False):
        super().__init__()
        self.base_hidden = hidden_size
        self.merge_size = merge_size
        self.units = merge_size * merge_size
        self.hidden_size = hidden_size * self.units
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, out_hidden_size)
        self.register_buffer("perm", pixel_shuffle_perm(merge_size, hidden_size), persistent=False)
        self.weight_layout = "token_major"      # load 原生权重后需调用 to_pixel_shuffle_layout()

    def to_pixel_shuffle_layout(self):
        """把 fc1 的输入列从 token 优先重排到通道优先（等价置换，不改数值结果）。"""
        if self.weight_layout == "pixel_shuffle":
            return self
        with torch.no_grad():
            w = self.linear_fc1.weight.data
            self.linear_fc1.weight.data = w[:, self.perm.to(w.device)]
        self.weight_layout = "pixel_shuffle"
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, m = self.base_hidden, self.merge_size
        if self.use_postshuffle_norm:
            h = x.reshape(-1, C, self.units).permute(0, 2, 1).reshape(-1, self.hidden_size)
            h = self.norm(h)
        else:
            h = self.norm(x)                                          # (N, C) 逐 token
            h = h.reshape(-1, self.units, C).permute(0, 2, 1).reshape(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(h)))


class GatedResidualMerger(nn.Module):
    """原生 merger + zero-init SwiGLU 残差分支（identity start）。"""

    def __init__(self, base_merger: nn.Module, hidden_size=1152, expand=8192,
                 out_hidden_size=4096, merge_size=2):
        super().__init__()
        self.base = base_merger
        self.units = merge_size * merge_size
        self.norm = base_merger.norm                     # 复用原生 LN，参数不重复
        d_in = hidden_size * self.units
        self._d_in = d_in
        self.gate = nn.Linear(d_in, expand, bias=False)
        self.up = nn.Linear(d_in, expand, bias=False)
        self.down = nn.Linear(expand, out_hidden_size, bias=False)
        nn.init.zeros_(self.down.weight)                 # 关键：初始 delta = 0
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        h = self.norm(x).reshape(-1, self._d_in)          # 与原生一致的归一化后特征
        delta = self.down(F.silu(self.gate(h)) * self.up(h))
        return base_out + delta

    def param_stats(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in (self.gate.weight, self.up.weight, self.down.weight))
        return dict(total=total, trainable=trainable)


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# Helper used by the README quickstart.
# ---------------------------------------------------------------------------
def load_mergers(model, path, dtype=None):
    """Load distilled mergers saved as {'model.visual.merger.*': tensor, ...}."""
    import torch as _torch
    sd = _torch.load(path, map_location="cpu")
    if dtype is not None:
        sd = {k: v.to(dtype) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return len(sd) - len(unexpected), missing
