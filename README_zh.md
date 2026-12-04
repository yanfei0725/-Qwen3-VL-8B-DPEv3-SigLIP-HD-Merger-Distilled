# Qwen3-VL-8B-DPEv3 · SigLIP-HD · Merger-Distilled

**把 Qwen3-VL 的视觉塔换成 SigLIP-HD，重新对齐投影层，并继续探索 CE / LoRA 后续路线——同时给出一条超过原生模型的推荐推理栈。**

> **推荐栈（2026-12-03）**：实测最好的结果**不是**换塔，而是原封不动的社区 DPE v3 快照 + LoRA adapter + 36 层 residual 外挂——**0.755 vs 原生 0.735**，零退化。详见 [CE_MERGER.md](docs/CE_MERGER.md)。下面的 SigLIP-HD 换塔作为一条可复现的研究线保留。

<p>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Base" src="https://img.shields.io/badge/base-Qwen3--VL--8B--DPE__v3-orange">
  <img alt="Encoder" src="https://img.shields.io/badge/encoder-SigLIP--HD-green">
  <img alt="Status" src="https://img.shields.io/badge/status-experimental-red">
  <img alt="Hardware" src="https://img.shields.io/badge/tested%20on-RX%207900%20XT%20%2F%20ROCm%207.2-lightgrey">
</p>

---

## 基于 DPE v3

本模型是在 **[`hongruijia/Qwen3_VL_8B_Instruct_DPE_v3`](https://huggingface.co/hongruijia/Qwen3_VL_8B_Instruct_DPE_v3)**
（*DPE v3*，commit `f1cd2c34`）之上改进得到的。8B 语言主干、tokenizer、4 个 merger 模块全部沿用，
只改了两处：

| | |
|---|---|
| 基座 checkpoint | `hongruijia/Qwen3_VL_8B_Instruct_DPE_v3` |
| 视觉编码器 | SigLIP2-so400m → **SigLIP-HD**（327 个张量） |
| 投影层 | 4 个 merger **重新蒸馏**（可训 160.5M） |
| 语言主干 | 在**特征蒸馏阶段**不动；后续 CE / LoRA SFT 路线另见 [CE_MERGER.md](docs/CE_MERGER.md) |

本仓库的一切都是 DPE v3 之上的增量，不是一个新基座。若上游发布新版 DPE v3，
重跑 `scripts/swap_vision_siglip_hd.py` + `scripts/apply_and_eval.py` 即可迁移。

---

## 一句话结论

Qwen3-VL-8B 的视觉塔本身就是一套 SigLIP2-so400m。我们把它的权重换成了
[SigLIP-HD](https://huggingface.co/LiheYoung/SigLIP-HD)——结构完全一致，特征空间完全不同——
然后**只训练 4 个 merger/投影模块（160.5M）**，把 SigLIP-HD 的特征翻译回冻结的 8B LLM 认识的分布。

| 阶段 | 结果 |
|---|---|
| 权重替换（327 个张量） | 严格加载 **750/750**，无 missing / unexpected |
| 直接换、不对齐 | 特征 cos **0.16**，把 `1,284.50` 读成 **`SGD 2`** |
| 纯 merger 回归，合成数据，500 步 | cos 0.53 封顶，特征被压扁（std ratio 0.67）——**失败** |
| 端到端（merger + LoRA，200 步） | 能读出订单号和金额，但记住了合成词表 |
| 特征蒸馏，真实文档 | cos 停在 ≈0.608；只对齐不加训练的 checkpoint 在 17 题上只有 **0.093** |
| CE 训 gated merger（50 步） | **0.326**——链路验证通过、不遗忘 VQA，但低于 v5 LoRA |
| 换塔分支上的 LoRA SFT（v5） | **0.554**——换塔路线里最好 |
| **原生 DPE v3 + v5 外挂层** | **0.755**——推荐，比原生 0.735 零退化提升 |

真正值得说的不是换塔，而是：**对齐阶段根本不需要 LLM 参与**；以及在 Windows/ROCm 上，
“训练慢”多半不是算力不够，而是内核在按形状反复重编译。
更关键的结论来自后面：在这套 17 题评测上，**不换塔、只叠加 LoRA + residual 外挂反而同时超过官方和社区原版**。
详见 [CE_MERGER.md](docs/CE_MERGER.md)。

---

## 为什么必须对齐

[SigLIP-HD](https://huggingface.co/LiheYoung/SigLIP-HD) 是经过 fine-to-coarse 自蒸馏的 SigLIP2，保留了高频细节，
对小字、图表、密集文本更友好。它的 ViT 与 Qwen3-VL 的视觉塔**结构完全一致**
（27 层 / 1152 宽 / 16 头 / patch 16），所以权重可以干净地搬过去。

但结构一致 ≠ 表征一致。自蒸馏之后特征空间实际上被旋转了，冻结的投影层和 LLM 看到的是噪声：

| 视觉塔 | 与原塔 cos | 同一张图的 OCR 输出 |
|---|---|---|
| 原 Qwen3-VL ViT | 1.000 | `... Invoice Total: 1,284.50 CNY` ✅ |
| SigLIP-HD（pos 插值） | 0.163 | `SGD 2` ❌ |
| SigLIP-HD（pos 按 std 缩放） | −0.005 | `$1,250.00` ❌ |
| SigLIP-HD（保留 Qwen pos） | −0.010 | 读错 ❌ |

所以必须把投影层重新教一遍，这就是本仓库做的事。

---

## 结果

### 特征对齐（留出 64 页 DocVQA，512×512）

| step | cos | std ratio（student/teacher） |
|---|---|---|
| 1（热启动） | 0.817 | 1.00 |
| 250 | 0.588 | 0.859 |
| 500 | 0.612 | 0.871 |
| 750 | 0.622 | 1.007 |
| 1400 | 0.608 | 平台化，不再提升 |

`std ratio` 是第一次尝试失败的关键指标：只用 MSE + cosine 时，模型会倾向于把 student 特征整体缩小
（ratio 0.67）——MSE 下降了，信息也丢了。加入显式的方差项之后回到 1.00。但 cos 随后停在 0.608 附近；
**只做特征对齐并没有教会冻结的 LLM 读懂新视觉 token**（只对齐的 checkpoint 只有 0.093）。
这正是后面 CE / LoRA 路线存在的原因——见 [CE_MERGER.md](docs/CE_MERGER.md)。

### OCR / JSON 输出

在 17 题 / 10 类评测上实测（合成 OCR、白底验收、真实扫描字段与问答、无字负样本、通用 VQA、多图与视频帧）。
推荐栈——原生 DPE v3 + v5 外挂层——得分 **0.755**（白底验收 0.834 → 1.000，其余各类持平）。
评测脚本：`scripts/apply_and_eval.py` 与 `scripts/infer_json.py`。

---

## 方法

```
                    ┌──────────── 冻结 ────────────┐
图像 ──► SigLIP-HD ViT ──► merger(1152→4096) ──► student 特征 ─┐
                                                              ├─► MSE + cos + var
图像 ──► SigLIP2 ViT   ──► merger(1152→4096) ──► teacher 特征 ─┘
                    └──────────── 冻结 ────────────┘
                          只有两个 merger 有梯度
```

**Teacher** 是*原版* Qwen3-VL 视觉塔**经过 merger 之后**的 4096 维输出，加上 3 个 deepstack 输出。
不能拿 SigLIP2 的 1152 维特征当 teacher——维度不匹配，而且 LLM 认的是 Qwen 空间。

**Student** 是 SigLIP-HD + 我们的 merger。两个 ViT 都跑在 `torch.no_grad()` 下，
merger 的前向必须放在 `no_grad` **外面**，否则参数拿不到 grad_fn。
就是这一个细节，把显存从 16.3GB 降到 ~2GB，单样本耗时从 3.8s 降到 0.28s。

Loss：

```python
loss = MSE(a, b) + 0.5 * (1 - cos(a, b)) + 0.3 * L1(std(a), std(b))
```

merger **用 teacher 的权重热启动**（恒等起步），不是随机初始化。

---

## 快速开始

```bash
pip install -r requirements.txt
```

```python
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from scripts.merger_variants import load_mergers

BASE = "hongruijia/Qwen3_VL_8B_Instruct_DPE_v3"
model = Qwen3VLForConditionalGeneration.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True).eval()
processor = AutoProcessor.from_pretrained(BASE)

# 1) 换视觉塔权重（SigLIP-HD -> Qwen3-VL 布局）
from scripts.swap_vision_siglip_hd import swap
swap(model, siglip_hd_path="LiheYoung/SigLIP-HD")

# 2) 加载蒸馏后的 merger
load_mergers(model, "mergers.pt")

# 3) 推理
msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                     {"type": "text", "text": "Read all the text in this image verbatim."}]}]
inputs = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

### 严格 JSON 模式

三层锁：系统提示 + 贪心解码 + 不会乱改引号的解析器。

```python
inputs = processor.apply_chat_template(
    [{"role": "system", "content": [{"type": "text", "text":
        "你是一个只输出纯 JSON 的 API。输出必须以 { 开头、以 } 结尾，"
        "不要任何解释文字，不要 ```json 代码块。"}]},
     {"role": "user", "content": [{"type": "image", "image": img},
        {"type": "text", "text": "提取图中文字、物体和动作，输出 text / objects / action 三个键的 JSON。"}]}],
    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")

out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                     repetition_penalty=1.05,
                     stop_strings=["```", "<|im_end|>"], tokenizer=processor.tokenizer)
```

> **不要**用 `raw.replace("'", '"')` 做兜底修复。图中只要有撇号（`PERU'S KIDS`），
> 就会被改成 `PERU"S`，JSON 要么解析失败、要么内容被悄悄改错。
> 正确做法是先严格解析（`json.JSONDecoder().raw_decode`），只对真正失败的部分做针对性修复。

---

## 训练配置

| | |
|---|---|
| 数据 | **DocVQA** 真实扫描文档：2400 训练 / 200 留出，质量筛后按 `question_types` 分 9 个场景组（layout / form / table-list / free_text / handwritten / figure-diagram / Image-Photo / others / Yes-No），组间轮转采样 |
| 分辨率 | 固定 512×512（原因见[工程笔记](#工程笔记)） |
| Batch | 8 |
| 步数 | 2000（OneCycle，峰值 LR 2e-4） |
| 可训参数 | 4 个 merger，共 160.5M（占全模型 1.8%） |
| 硬件 | 1× RX 7900 XT 20GB，Windows 11，torch 2.9.1 + ROCm 7.2 |
| 耗时 | **2.21 秒/步 ≈ 74 分钟** |
| 显存 | < 3GB |

这张表只描述**特征蒸馏（align2）阶段**：该阶段没有合成 caption、没有人工标注、没有 LLM 前向。
后面的 CE / LoRA 路线确实用了 LLM 前向和合成数据，另见 [CE_MERGER.md](docs/CE_MERGER.md)。

---

## 工程笔记

三个坑，每一个都能让人怀疑显卡坏了。

**1. ROCm 会按张量形状反复编译内核。** 同样的模型、同样的 batch：

```
512×512, bs8   首次 1.70s → 稳态 1.14s
512×512, bs16  首次 58.37s → 稳态 2.32s
随机长宽比, bs4 单次前向 78.19s
```

随机尺寸意味着每一步都是新形状，每一步都在付 JIT 编译的钱，现象和“算力不够”一模一样。
解法：所有图统一缩放到固定正方形，评估也用同一形状。

**2. `no_grad` 的边界。** 冻结的塔要放在 `no_grad` 里，可训练的 merger 不能——否则
`loss.backward()` 直接报 `element 0 of tensors does not require grad`。

**3. teacher 必须是 post-merger 的 4096 维。** 拿 SigLIP2 的 1152 维输出做目标是维度不匹配；
就算强行投影，LLM 也从未见过 SigLIP 空间。要对齐就对齐 LLM 真正消费的那个空间。

---

## CE 训练与外挂栈（2026-12-03）

上面的特征蒸馏线**不是终点**。在同一套 17 题评测上又测了两条后续路线，完整数字都在
**[docs/CE_MERGER.md](docs/CE_MERGER.md)**：

1. **CE 训 GatedResidualMerger**——用答案 token 的交叉熵替代特征模仿，加零初始化 SwiGLU 残差分支，
   使 merger 初始输出与原生逐元素相等。ViT-block 缓存绕开 Windows ROCm 上坏掉的卷积反向
   （50 步 123 秒，2.5 秒/步）。结果 **0.326**：链路验证通过、不遗忘 VQA，但没超过 v5 LoRA（0.554）。
   150 步过拟合（0.279）；CE-50 叠加在 v5 上互相干扰（0.365）。
2. **推荐：原生 DPE v3 + v5 外挂层**——社区快照逐字节不动，只叠加 LoRA adapter + 36 层 residual 增益。
   **0.755 vs 原生 0.735**，是唯一实测到的零退化提升。刻意**不**加载 r400 MLP：它把 24 个 merger key 全改了，
   是替换而非外挂。

## 负结果（同样值得记录）

- **端到端 LoRA**（冻结塔 + merger + LoRA r16，CE loss，600 张合成图，200 步）：能恢复 OCR，
  但把合成词表背了下来。方案有效，只是贵——3.8 秒/样本，是纯蒸馏的 13 倍。
- **只做特征对齐会封顶**在 cos ≈ 0.608、端到端只有 0.093——模仿 teacher 特征 ≠ 教会 LLM 读懂它们。
- **Liger Kernel**：8.69 → 8.69 tok/s，**零收益**。瓶颈在逐层调度
  （有效带宽 ≈142 GB/s，约为该卡峰值的 1/6），不在 elementwise 算子粒度。
- **AITER / Composable Kernel / FlashAttention-CK / vLLM** 在 Windows ROCm 上全部不可用。
  如果换到 Linux，这些应该是第一个试的。
- **纯 merger 回归配合成数据**：cos 停在 0.53，特征方差被压扁。
  真正带来变化的是“真实多样文档 + 方差项”。

---

## 目录结构

```
scripts/
  swap_vision_siglip_hd.py   # 视觉塔权重移植（conv3d ÷2、pos 插值、qkv concat）
  merger_variants.py         # PixelShuffle / GatedResidual merger 与 load_mergers()
  train_align2.py            # 特征蒸馏训练（最初的路线）
  train_merger_ce.py         # CE 训 merger，非缓存路径
  train_merger_ce_cached.py  # CE 训 merger，ViT-block 缓存路径（跑通的那条）
  probe_vit_cache.py         # 缓存 -> merger -> LLM 链路验证（4 项）
  build_docvqa.py            # DocVQA -> 按场景分组的图文对
  apply_and_eval.py          # 把 merger 烤进 checkpoint + 前后 OCR 对比
  infer_json.py              # 严格 JSON 推理通道
docs/
  ALIGNMENT.md               # 失败路线与数字
  ENGINEERING.md             # Windows / ROCm 细节
  CE_MERGER.md               # CE / LoRA 后续路线 + 0.755 推荐栈
```

### 权重

`mergers.pt`（约 306MB，bf16）将放在 [Releases](../../releases)。
完整合并 checkpoint **不**分发——请本地对基座模型跑一遍替换脚本，再加载 merger。

---

## 限制

- 这不是官方对齐的 SigLIP-HD-Qwen3-VL，而是在社区微调版（`DPE_v3`）之上做的投影层重对齐，
  训练数据以文档为主。
- 通用基准（MMMU / MathVision / CharXiv / MMStar）**没有**评测。两张 OCR 图是冒烟测试，不是 benchmark。
- 512×512 训练会压扁长宽比，密集小字和宽表格需要额外的高分辨率阶段。
- DocVQA 以英文为主，中文票据/截图不在训练分布内。
- Windows + ROCm 没有 AITER/CK/vLLM，大约只能跑到峰值带宽的 15%；这里的加速来自“少算”，不是“算得快”。

---

## 致谢

- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) 与 [hongruijia](https://huggingface.co/hongruijia/Qwen3_VL_8B_Instruct_DPE_v3) 的 `DPE_v3` 微调
- [SigLIP-HD](https://huggingface.co/LiheYoung/SigLIP-HD)（LiheYoung），基于 [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-512)
- [DocVQA](https://www.docvqa.org/) 提供真实文档图像
- [Liger Kernel](https://github.com/linkedin/Liger-Kernel)（测过，此处无收益）

## 许可证

代码：Apache-2.0（见 [LICENSE](LICENSE)）。
模型权重及任何衍生 checkpoint 继承基座的 **Qwen Research License**，商用前请先确认条款。

## 引用

```bibtex
@misc{qwen3vl_dpev3_siglip_hd_merger_distilled,
  title  = {Qwen3-VL-8B-DPEv3 SigLIP-HD Merger Distilled},
  author = {yanfei0725},
  year   = {2026},
  url    = {https://github.com/yanfei0725/-Qwen3-VL-8B-DPEv3-SigLIP-HD-Merger-Distilled}
}
```
