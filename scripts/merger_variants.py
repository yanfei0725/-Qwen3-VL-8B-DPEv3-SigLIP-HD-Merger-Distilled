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
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchMerger

# Qwen3-VL 的 4 个 merger：主 merger + 3 个 deepstack merger（与 align2 ckpt 的 24 keys 对应）
MERGER_PATHS = (
    "model.visual.merger",
    "model.visual.deepstack_merger_list.0",
    "model.visual.deepstack_merger_list.1",
    "model.visual.deepstack_merger_list.2",
)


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
        # 必须与原生 PatchMerger 的 norm 口径一致：
        # use_postshuffle_norm=True 时 norm 是 LayerNorm(4*C)，要先 view 再 norm。
        if getattr(self.base, "use_postshuffle_norm", False):
            h = self.norm(x.reshape(-1, self._d_in))
        else:
            h = self.norm(x).reshape(-1, self._d_in)
        delta = self.down(F.silu(self.gate(h)) * self.up(h))
        return base_out + delta

    def param_stats(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in (self.gate.weight, self.up.weight, self.down.weight))
        return dict(total=total, trainable=trainable)


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# 主线接线 helper：必须在 align2 权重 load_state_dict 之后调用
# ---------------------------------------------------------------------------
def install_merger_variant(model, variant="base", expand=8192, hidden_size=1152,
                           out_hidden_size=4096, merge_size=2, verbose=True):
    """把 Qwen3VLForConditionalGeneration 的 4 个 PatchMerger 换成指定变体。

    variant:
      base            -> 不动（默认）
      pixel_shuffle   -> 等价布局重构（零新增容量，仅作结构对齐实验）
      gated_residual  -> 原生 merger + zero-init SwiGLU 残差（真新增容量）

    返回 [(path, module), ...]，供后续解冻 / 保存权重使用。
    """
    if variant == "base":
        return []
    if variant not in ("pixel_shuffle", "gated_residual"):
        raise ValueError("unknown merger variant: %s" % variant)

    installed = []
    for path in MERGER_PATHS:
        try:
            base = model.get_submodule(path)
        except AttributeError:
            if verbose:
                print("[merger] skip missing:", path, flush=True)
            continue
        if not isinstance(base, Qwen3VLVisionPatchMerger):
            if verbose:
                print("[merger] skip non-PatchMerger:", path, type(base).__name__, flush=True)
            continue

        ref_p = next(base.parameters())
        dev, dt = ref_p.device, ref_p.dtype
        if variant == "pixel_shuffle":
            new = PixelShuffleMerger(hidden_size, out_hidden_size, merge_size,
                                     use_postshuffle_norm=base.use_postshuffle_norm)
            # 先继承原生（含 align2）权重，再做 fc1 输入列等价置换
            new.load_state_dict(base.state_dict(), strict=False)
            new.to_pixel_shuffle_layout()
        else:
            new = GatedResidualMerger(base, hidden_size=hidden_size, expand=expand,
                                      out_hidden_size=out_hidden_size, merge_size=merge_size)
        new = new.to(device=dev, dtype=dt)

        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        if child.isdigit():
            parent[int(child)] = new
        else:
            setattr(parent, child, new)
        installed.append((path, new))

    if verbose:
        print("[merger] installed %s x%d (paths=%s)" %
              (variant, len(installed), [p for p, _ in installed]), flush=True)
    return installed


def collect_gated_state(installed):
    """只导出 gate/up/down 分支权重；base merger 权重仍由 align2 ckpt 负责。"""
    out = {}
    for path, mod in installed:
        if not isinstance(mod, GatedResidualMerger):
            continue
        for k, v in mod.state_dict().items():
            if k.startswith(("gate.", "up.", "down.")):
                out[path + "." + k] = v.detach().cpu()
    return out


def unfreeze_gated(installed, extra_log=True):
    """peft 包装后会冻结所有非 LoRA 参数，需在 optimizer 收集前调用。"""
    params = []
    for _, mod in installed:
        if isinstance(mod, GatedResidualMerger):
            for p in (mod.gate.weight, mod.up.weight, mod.down.weight):
                p.requires_grad_(True)
                params.append(p)
    if extra_log and params:
        print("gated merger unfrozen: %.3fM params" %
              (sum(p.numel() for p in params) / 1e6), flush=True)
    return params
