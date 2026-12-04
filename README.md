# Qwen3-VL-8B-DPEv3 · SigLIP-HD · Merger-Distilled

**Swapping Qwen3-VL's vision tower for SigLIP-HD, re-aligning the projector, and exploring CE/LoRA follow-ups — plus the recommended inference stack that beats the native model.**

> **Recommended stack (2026-12-03):** the best measured result is **not** the tower swap. It is the untouched community DPE v3 snapshot + a LoRA adapter and 36-layer residual add-on — **0.755 vs 0.735 native**, zero regression. See [CE_MERGER.md](docs/CE_MERGER.md). The SigLIP-HD swap below is kept as a reproducible research line.

<p>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Base" src="https://img.shields.io/badge/base-Qwen3--VL--8B--DPE__v3-orange">
  <img alt="Encoder" src="https://img.shields.io/badge/encoder-SigLIP--HD-green">
  <img alt="Status" src="https://img.shields.io/badge/status-experimental-red">
  <img alt="Hardware" src="https://img.shields.io/badge/tested%20on-RX%207900%20XT%20%2F%20ROCm%207.2-lightgrey">
</p>

---

## Based on DPE v3

This model is a derivative of **[`hongruijia/Qwen3_VL_8B_Instruct_DPE_v3`](https://huggingface.co/hongruijia/Qwen3_VL_8B_Instruct_DPE_v3)**
(*DPE v3*, commit `f1cd2c34`). We keep its 8B LLM, tokenizer and the 4 merger modules — and change exactly two things:

| | |
|---|---|
| Base checkpoint | `hongruijia/Qwen3_VL_8B_Instruct_DPE_v3` |
| Encoder replaced | SigLIP2-so400m → **SigLIP-HD** (327 tensors) |
| Projector | the 4 mergers are **re-distilled** (160.5 M trainable) |
| LLM | untouched in the **feature-distillation** stage; later CE / LoRA SFT lines are documented separately in [CE_MERGER.md](docs/CE_MERGER.md) |

Everything in this repo is a delta on top of DPE v3, not a new base model. If DPE v3 is updated upstream,
re-run `scripts/swap_vision_siglip_hd.py` + `scripts/apply_and_eval.py` against the new snapshot.

---

## TL;DR

Qwen3-VL-8B's vision tower is a SigLIP2-so400m stack. We replaced its weights with
[SigLIP-HD](https://huggingface.co/LiheYoung/SigLIP-HD) — same architecture, different feature space —
and then trained **only the 4 merger/projector modules (160.5M)** to translate SigLIP-HD features back into
the space the frozen 8B LLM expects.

| Stage | Result |
|---|---|
| Weight swap (327 tensors) | loads strict **750/750**, no missing / unexpected keys |
| Naive swap, no alignment | feature cos **0.16**, reads `1,284.50` as **`SGD 2`** |
| Pure merger regression, synthetic data, 500 steps | cos 0.53, features squashed (std ratio 0.67) — **failed** |
| End-to-end (merger + LoRA, 200 steps) | reads order no. and amount, but overfits synthetic vocabulary |
| Feature distillation, real docs | cos ≈ 0.608 plateau; align-only checkpoint scores **0.093** on the 17-question suite |
| CE-trained gated merger (50 steps) | **0.326** — chain validated, does not forget VQA, but below v5 LoRA |
| LoRA SFT on the swapped tower (v5) | **0.554** — best of the swapped-tower branch |
| **Native DPE v3 + v5 add-on layers** | **0.755** — recommended, zero regression over native 0.735 |

The interesting part is not the swap. It is that **the LLM does not need to be in the alignment loop at all**,
and that on Windows/ROCm most of the “slow training” is kernel recompilation, not compute.
The decisive finding came later: on this 17-question suite, **not swapping the tower and only adding a
LoRA + residual add-on beats both the official and community baselines**. Details in
[CE_MERGER.md](docs/CE_MERGER.md).

---

## Why

[SigLIP-HD](https://huggingface.co/LiheYoung/SigLIP-HD) is a fine-to-coarse self-distilled SigLIP2 that keeps
high-frequency detail — better for dense text, charts and small objects. Its ViT is **structurally identical** to
Qwen3-VL's tower (27 layers / 1152 width / 16 heads / patch 16), so the weights drop in cleanly.

But identical architecture ≠ identical representation. After self-distillation the feature space is effectively
rotated, so the frozen projector + LLM see noise:

| Vision tower | cos vs original | OCR output on the same image |
|---|---|---|
| original Qwen3-VL ViT | 1.000 | `... Invoice Total: 1,284.50 CNY` ✅ |
| SigLIP-HD (interpolated pos) | 0.163 | `SGD 2` ❌ |
| SigLIP-HD (pos scaled by std) | −0.005 | `$1,250.00` ❌ |
| SigLIP-HD (keep Qwen pos) | −0.010 | wrong ❌ |

So the projector has to be re-taught. That is what this repo does.

---

## Results

### Feature alignment (held-out 64 DocVQA pages, 512×512)

| step | cos | std ratio (student/teacher) |
|---|---|---|
| 1 (hot start) | 0.817 | 1.00 |
| 250 | 0.588 | 0.859 |
| 500 | 0.612 | 0.871 |
| 750 | 0.622 | 1.007 |
| 1400 | 0.608 | plateau — did not improve |

`std ratio` is the metric that killed our first attempt: a plain MSE + cosine objective happily shrinks the
student's feature scale (ratio 0.67), which lowers MSE while destroying information. Adding an explicit
variance term fixed it (ratio → 1.00). Cosine then plateaued near 0.608; **feature alignment alone never
taught the frozen LLM to read the new visual tokens** (align-only checkpoint: 0.093). That is why the
downstream CE and LoRA lines exist — see [CE_MERGER.md](docs/CE_MERGER.md).

### OCR / JSON output

Measured on a 17-question / 10-category suite (synthetic OCR, white-background acceptance, real scanned
fields and QA, no-text negatives, general VQA, multi-image and video frames). The recommended stack —
native DPE v3 + v5 add-on layers — scores **0.755** (white-background acceptance 0.834 → 1.000, all other
categories unchanged). Evaluation scripts: `scripts/apply_and_eval.py` and `scripts/infer_json.py`.

---

## How it works

```
                    ┌──────────── frozen ────────────┐
image ──► SigLIP-HD ViT ──► merger(1152→4096) ──► student feats ─┐
                                                                ├─► MSE + cos + var
image ──► SigLIP2 ViT  ──► merger(1152→4096) ──► teacher feats ─┘
                    └──────────── frozen ────────────┘
                              only the two mergers get gradients
```

**Teacher** is the *original* Qwen3-VL vision tower **after** its merger (4096-d), plus its 3 deepstack outputs.
Not SigLIP2's 1152-d features — the LLM consumes the post-merger space.

**Student** is SigLIP-HD + our merger. Both ViTs run under `torch.no_grad()`; the merger forward is called
*outside* `no_grad` so its parameters get a grad_fn. That single detail cuts VRAM from 16.3 GB to ~2 GB and
per-sample time from 3.8 s to 0.28 s.

Loss:

```python
loss = MSE(a, b) + 0.5 * (1 - cos(a, b)) + 0.3 * L1(std(a), std(b))
```

The merger is **hot-started from the teacher's weights** (identity start), not randomly initialized.

---

## Quickstart

```bash
pip install -r requirements.txt
```

```python
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from scripts.merger_variants import load_mergers   # helper in this repo

BASE = "hongruijia/Qwen3_VL_8B_Instruct_DPE_v3"   # or your local snapshot
model = Qwen3VLForConditionalGeneration.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True).eval()
processor = AutoProcessor.from_pretrained(BASE)

# 1) swap the vision tower weights (SigLIP-HD -> Qwen3-VL layout)
from scripts.swap_vision_siglip_hd import swap
swap(model, siglip_hd_path="LiheYoung/SigLIP-HD")   # offline: pass a local .safetensors

# 2) load the distilled mergers
load_mergers(model, "mergers.pt")                    # released weights, see below

# 3) run
img = ...  # PIL.Image
msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                     {"type": "text", "text": "Read all the text in this image verbatim."}]}]
inputs = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

### Strict JSON mode

A three-layer lock — system prompt, greedy decoding, and a parser that does **not** blindly rewrite quotes:

```python
inputs = processor.apply_chat_template(
    [{"role": "system", "content": [{"type": "text", "text":
        "You are a JSON-only API. Output must start with { and end with }. "
        "No explanations, no ```json fences."}]},
     {"role": "user", "content": [{"type": "image", "image": img},
        {"type": "text", "text": "Extract text, objects and action as JSON with keys text, objects, action."}]}],
    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")

out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                     repetition_penalty=1.05,
                     stop_strings=["```", "<|im_end|>"], tokenizer=processor.tokenizer)
```

> **Don't** do `raw.replace("'", '"')` as a repair step. Any apostrophe inside the image text
> (`PERU'S KIDS`) becomes `PERU"S` and the JSON is silently corrupted. Parse strictly first
> (`json.JSONDecoder().raw_decode`), then repair only what actually failed.

---

## Training recipe

| | |
|---|---|
| Data | **DocVQA** real scanned documents — 2400 train / 200 held-out, quality-filtered, grouped by `question_types` into 9 scene groups (layout / form / table-list / free_text / handwritten / figure-diagram / Image-Photo / others / Yes-No), sampled round-robin |
| Resolution | 512×512 fixed (see [engineering note](#engineering-notes)) |
| Batch | 8 |
| Steps | 2000 (OneCycle, peak LR 2e-4) |
| Trainable | 4 mergers = 160.5 M (1.8% of the model) |
| Hardware | 1× RX 7900 XT 20 GB, Windows 11, torch 2.9.1 + ROCm 7.2 |
| Time | **2.21 s/step ≈ 74 min** |
| VRAM | < 3 GB |

This table describes the **align2 feature-distillation stage only**. No synthetic captions, no human labels,
no LLM forward pass *in that stage*. The later CE/LoRA lines (which do use an LLM forward pass and synthetic
data) are documented in [CE_MERGER.md](docs/CE_MERGER.md).

---

## Engineering notes

Three things cost us days; they are worth writing down.

**1. ROCm recompiles kernels per tensor shape.** Same model, same batch size:

```
512×512, bs8   first call 1.70 s  → steady 1.14 s
512×512, bs16  first call 58.37 s → steady 2.32 s
random aspect ratios, bs4        → 78.19 s for a single forward
```

With random image sizes every step has a new shape, so every step pays JIT compilation. It looks exactly like
“the GPU is too slow”. Fix: resize everything to a fixed square, keep eval on the same shape.

**2. `no_grad` boundary.** Frozen towers must run under `no_grad`, but the trainable merger must not — otherwise
`loss.backward()` raises `element 0 of tensors does not require grad`.

**3. The teacher must be post-merger.** Comparing against SigLIP2's 1152-d output is a dimension mismatch, and
even if you project it, the LLM has never seen SigLIP space. Align to the 4096-d space the LLM actually consumes.

---

## CE training and the add-on stack (2026-12-03)

The feature-distillation line above is **not the end of the story**. Two follow-ups were measured on the
same 17-question suite; both, along with their full numbers, are in **[docs/CE_MERGER.md](docs/CE_MERGER.md)**:

1. **CE-trained GatedResidualMerger** — cross-entropy on answer tokens instead of feature imitation,
   with a zero-initialised SwiGLU residual so the merger starts element-wise identical to native. A
   ViT-block cache bypasses the broken convolution backward on Windows ROCm (50 steps in 123 s,
   2.5 s/step). Result **0.326**: the chain is validated and VQA is not forgotten, but it does not beat
   v5 LoRA (0.554). 150 steps overfit (0.279); CE-50 stacked on v5 interfered (0.365).
2. **Recommended: native DPE v3 + v5 add-on layers** — keep the community snapshot byte-for-byte and
   overlay only a LoRA adapter + 36-layer residual gains. **0.755 vs 0.735 native**, the only measured
   zero-regression gain. The r400 MLP is deliberately *not* loaded: it rewrites all 24 merger keys and is
   a replacement, not an add-on.

## Negative results (also part of the repo)

- **End-to-end LoRA** (frozen towers + merger + LoRA r16, CE loss, 600 synthetic images, 200 steps) recovers OCR
  but memorizes the synthetic vocabulary. It works, it is just expensive: 3.8 s/sample vs 0.28 s/sample here.
- **Feature alignment alone plateaus** at cos ≈ 0.608 and scores 0.093 end-to-end — matching teacher
  features is not the same as teaching the LLM to read them.
- **Liger Kernel** on this stack: 8.69 → 8.69 tok/s. **Zero gain.** Decode is bound by per-layer dispatch
  (≈142 GB/s effective, 1/6 of the card's peak), not by elementwise kernel granularity.
- **AITER / Composable Kernel / FlashAttention-CK / vLLM** are all unavailable on Windows ROCm. On Linux they
  should be the first thing to try.
- **Pure merger regression on synthetic data** plateaus at cos 0.53 and squashes feature variance. Real,
  diverse documents + a variance term is what moved the needle.

---

## Repo layout

```
scripts/
  swap_vision_siglip_hd.py   # weight transplant (conv3d ÷2, pos interp, qkv concat)
  merger_variants.py         # PixelShuffle / GatedResidual mergers, load_mergers()
  train_align2.py            # feature distillation (the original line)
  train_merger_ce.py         # CE-merger training, naive path
  train_merger_ce_cached.py  # CE-merger training, ViT-block-cache path (the working one)
  probe_vit_cache.py         # cache -> merger -> LLM chain verification (4 checks)
  build_docvqa.py            # DocVQA -> scene-grouped image-text pairs
  apply_and_eval.py          # bake mergers into a checkpoint + before/after OCR
  infer_json.py              # strict JSON inference channel
docs/
  ALIGNMENT.md               # the failed attempts, with numbers
  ENGINEERING.md             # ROCm / Windows specifics
  CE_MERGER.md               # CE/LoRA follow-ups + the 0.755 recommended stack
```

### Weights

`mergers.pt` (~306 MB, bf16) will be attached to the [Releases](../../releases) page.
The full merged checkpoint is **not** redistributed — apply the swap script to the base model locally,
then load the mergers.

---

## Limitations

- This is **not** an officially aligned SigLIP-HD-Qwen3-VL. It is a projector-level realignment on top of a
  community fine-tune (`DPE_v3`), trained on documents.
- General benchmarks (MMMU / MathVision / CharXiv / MMStar) are **not** evaluated here. Two OCR images are a
  smoke test, not a benchmark.
- 512×512 training squashes aspect ratio. Dense small-text and wide tables need a follow-up high-resolution stage.
- DocVQA is English-centric; Chinese receipts/screenshots are not covered by the training data.
- Windows + ROCm means no AITER/CK/vLLM. Expect ~15% of peak bandwidth; the wins here come from doing less work.

---

## Acknowledgements

- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and the `DPE_v3` fine-tune by
  [hongruijia](https://huggingface.co/hongruijia/Qwen3_VL_8B_Instruct_DPE_v3)
- [SigLIP-HD](https://huggingface.co/LiheYoung/SigLIP-HD) (LiheYoung) built on
  [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-512)
- [DocVQA](https://www.docvqa.org/) for the real document images
- [Liger Kernel](https://github.com/linkedin/Liger-Kernel) (tested, no gain here)

## License

Code: Apache-2.0 (see [LICENSE](LICENSE)).
Model weights and any derivative checkpoint inherit the **Qwen Research License** from the base model —
check it before commercial use.

## Citation

```bibtex
@misc{qwen3vl_dpev3_siglip_hd_merger_distilled,
  title  = {Qwen3-VL-8B-DPEv3 SigLIP-HD Merger Distilled},
  author = {yanfei0725},
  year   = {2026},
  url    = {https://github.com/yanfei0725/-Qwen3-VL-8B-DPEv3-SigLIP-HD-Merger-Distilled}
}
```
